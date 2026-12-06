//! Global MPI-invariant FIRE (Fast Inertial Relaxation Engine) velocity-steering
//! quasi-static relaxation plugin and allocation-free SoA kernels.
//!
//! # Method
//!
//! Implements the FIRE algorithm of Bitzek, Koskinen, Gähler, Moseler & Gumbsch
//! (*Phys. Rev. Lett.* **97**, 170201, 2006) inside SOIL's explicit
//! velocity-Verlet loop (`ParticleSimScheduleSet::PostFinalIntegration`):
//!
//! 1. Accumulate the rank-local dot products
//!    `P_loc = Σ F_i · v_i`, `|v|_loc² = Σ |v_i|²`, and `|F|_loc² = Σ |F_i|²`
//!    over `i < nlocal`, then sum globally across MPI ranks via
//!    [`CommResource::all_reduce_sum_f64`]. Every rank (including empty ranks
//!    with `nlocal == 0`) participates in the collective reductions so the
//!    global scalars `(P, |v|, |F|)` and adaptive state `(alpha, dt, n_pos)`
//!    remain identical across decompositions up to floating-point reduction
//!    associativity.
//! 2. If `P > 0`:
//!    - Steer all local velocities toward the global force direction:
//!      `v_i <- (1 - alpha) v_i + alpha (|v| / |F|) F_i`.
//!    - Increment `n_pos`. Once `n_pos > n_min`, grow the timestep
//!      `dt <- min(dt * f_inc, dt_max)` (when `adaptive_dt` is enabled) and
//!      decay the mixing parameter `alpha <- alpha * f_alpha`.
//! 3. If `P <= 0`:
//!    - Zero all local velocities (`v_i <- 0`), shrink the timestep
//!      `dt <- max(dt * f_dec, dt_min)` (when `adaptive_dt` is enabled), reset
//!      `alpha <- alpha_start`, and reset `n_pos <- 0`.
//!
//! # Boundary conditions
//!
//! Prescribed or clamped degrees of freedom should have both `force[i]` and
//! `vel[i]` zeroed in `PostForce` / `PostInitialIntegration` (or `FinalIntegration`)
//! before [`FIRE_STEP_LABEL`] runs so that reaction forces on clamped collars
//! do not pollute the global force norm `|F|` or steer clamped velocities.
//!
//! # Layout and future GPU path
//!
//! The hot kernels ([`fire_local_sums`], [`fire_steer_velocities_soa`], and
//! [`fire_zero_velocities_soa`]) operate directly on contiguous SoA slices
//! (`&[[Real; 3]]`, `&mut [[Real; 3]]`) with zero heap allocations and no `f64`
//! atomics: dot products are standard parallel scalar reductions and velocity
//! updates are embarrassingly parallel per-point writes.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{Atom, CommResource, Config, ParticleSimScheduleSet, Real};

/// Schedule label for [`fire_step`].
///
/// Diagnostic or reporting systems that want to observe post-steering
/// velocities, power, or convergence flags in
/// [`ParticleSimScheduleSet::PostFinalIntegration`] can order themselves
/// `.after(FIRE_STEP_LABEL)`.
pub const FIRE_STEP_LABEL: &str = "peri_fire_step";

/// Default TOML section name read by [`FirePlugin::from_toml`].
pub const DEFAULT_FIRE_TOML_SECTION: &str = "peri_fire";

fn default_enabled() -> bool {
    true
}

fn default_n_min() -> usize {
    5
}

fn default_f_inc() -> f64 {
    1.1
}

fn default_f_dec() -> f64 {
    0.5
}

fn default_alpha_start() -> f64 {
    0.1
}

fn default_f_alpha() -> f64 {
    0.99
}

fn default_adaptive_dt() -> bool {
    true
}

fn default_dt_max_factor() -> f64 {
    1.0
}

fn default_dt_min_factor() -> f64 {
    0.02
}

/// Configuration for [`FirePlugin`] (Bitzek et al. 2006, PRL 97, 170201).
#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct FireConfig {
    /// Initial enabled state copied into [`FireState::enabled`]
    /// (defaults to `true`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Minimum number of consecutive positive-power (`P > 0`) steps before
    /// increasing `dt` and decreasing `alpha` (Bitzek et al. default: `5`).
    #[serde(default = "default_n_min")]
    pub n_min: usize,
    /// Timestep growth factor applied when `P > 0` and `n_pos > n_min`
    /// (Bitzek et al. default: `1.1`).
    #[serde(default = "default_f_inc")]
    pub f_inc: f64,
    /// Timestep shrink factor applied when `P <= 0`
    /// (Bitzek et al. default: `0.5`).
    #[serde(default = "default_f_dec")]
    pub f_dec: f64,
    /// Initial and post-reset velocity-steering mixing parameter `alpha`
    /// (Bitzek et al. default: `0.1`).
    #[serde(default = "default_alpha_start")]
    pub alpha_start: f64,
    /// Multiplicative decay factor for `alpha` when `P > 0` and `n_pos > n_min`
    /// (Bitzek et al. default: `0.99`).
    #[serde(default = "default_f_alpha")]
    pub f_alpha: f64,
    /// Whether FIRE adapts [`Atom::dt`] (defaults to `true`). Set to `false`
    /// to keep `Atom::dt` fixed while still performing global velocity
    /// steering, `alpha` adaptation, and `P <= 0` velocity resets.
    #[serde(default = "default_adaptive_dt")]
    pub adaptive_dt: bool,
    /// Optional explicit upper bound on `dt` [s]. When `0.0` (the default),
    /// the upper bound is computed on the first active step as
    /// `dt_max_factor * dt_init`.
    #[serde(default)]
    pub dt_max: f64,
    /// Optional explicit lower bound on `dt` [s]. When `0.0` (the default),
    /// the lower bound is computed on the first active step as
    /// `dt_min_factor * dt_init`.
    #[serde(default)]
    pub dt_min: f64,
    /// Multiplier applied to `dt_init` when `dt_max == 0.0` (defaults to
    /// `1.0` so explicit peridynamic simulations whose `[run] dt` is already
    /// near the CFL limit do not exceed stability unless the caller opts in).
    #[serde(default = "default_dt_max_factor")]
    pub dt_max_factor: f64,
    /// Multiplier applied to `dt_init` when `dt_min == 0.0` (defaults to
    /// `0.02` so repeated `P <= 0` resets cannot underflow `dt` to zero).
    #[serde(default = "default_dt_min_factor")]
    pub dt_min_factor: f64,
    /// Optional global L2 force-norm convergence tolerance `|F|_2` [N]
    /// (defaults to `0.0`, which disables automatic `converged` flagging).
    /// When `> 0.0`, [`FireState::converged`] becomes `true` once
    /// `last_force_norm <= f_tol`.
    #[serde(default)]
    pub f_tol: f64,
}

impl Default for FireConfig {
    fn default() -> Self {
        Self {
            enabled: default_enabled(),
            n_min: default_n_min(),
            f_inc: default_f_inc(),
            f_dec: default_f_dec(),
            alpha_start: default_alpha_start(),
            f_alpha: default_f_alpha(),
            adaptive_dt: default_adaptive_dt(),
            dt_max: 0.0,
            dt_min: 0.0,
            dt_max_factor: default_dt_max_factor(),
            dt_min_factor: default_dt_min_factor(),
            f_tol: 0.0,
        }
    }
}

impl FireConfig {
    /// Builder helper to set [`Self::enabled`].
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Builder helper to set [`Self::n_min`].
    pub fn with_n_min(mut self, n_min: usize) -> Self {
        self.n_min = n_min;
        self
    }

    /// Builder helper to set [`Self::f_inc`].
    pub fn with_f_inc(mut self, f_inc: f64) -> Self {
        self.f_inc = f_inc;
        self
    }

    /// Builder helper to set [`Self::f_dec`].
    pub fn with_f_dec(mut self, f_dec: f64) -> Self {
        self.f_dec = f_dec;
        self
    }

    /// Builder helper to set [`Self::alpha_start`].
    pub fn with_alpha_start(mut self, alpha_start: f64) -> Self {
        self.alpha_start = alpha_start;
        self
    }

    /// Builder helper to set [`Self::f_alpha`].
    pub fn with_f_alpha(mut self, f_alpha: f64) -> Self {
        self.f_alpha = f_alpha;
        self
    }

    /// Builder helper to set [`Self::adaptive_dt`].
    pub fn with_adaptive_dt(mut self, adaptive_dt: bool) -> Self {
        self.adaptive_dt = adaptive_dt;
        self
    }

    /// Builder helper to set an explicit [`Self::dt_max`] [s].
    pub fn with_dt_max(mut self, dt_max: f64) -> Self {
        self.dt_max = dt_max;
        self
    }

    /// Builder helper to set an explicit [`Self::dt_min`] [s].
    pub fn with_dt_min(mut self, dt_min: f64) -> Self {
        self.dt_min = dt_min;
        self
    }

    /// Builder helper to set [`Self::dt_max_factor`].
    pub fn with_dt_max_factor(mut self, dt_max_factor: f64) -> Self {
        self.dt_max_factor = dt_max_factor;
        self
    }

    /// Builder helper to set [`Self::dt_min_factor`].
    pub fn with_dt_min_factor(mut self, dt_min_factor: f64) -> Self {
        self.dt_min_factor = dt_min_factor;
        self
    }

    /// Builder helper to set [`Self::f_tol`] [N].
    pub fn with_f_tol(mut self, f_tol: f64) -> Self {
        self.f_tol = f_tol;
        self
    }

    /// Resolves `(dt_min, dt_max)` given the initial timestep `dt_init`.
    #[inline]
    pub fn resolved_dt_bounds(&self, dt_init: f64) -> (f64, f64) {
        let dt_max = if self.dt_max > 0.0 {
            self.dt_max
        } else {
            self.dt_max_factor * dt_init
        };
        let dt_min = if self.dt_min > 0.0 {
            self.dt_min
        } else {
            self.dt_min_factor * dt_init
        };
        (dt_min.min(dt_max), dt_max)
    }

    /// Validates configuration invariants.
    ///
    /// # Panics
    ///
    /// Panics if any parameter is non-finite or outside its valid mathematical
    /// domain.
    pub fn validate(&self) {
        assert!(
            self.f_inc.is_finite() && self.f_inc >= 1.0,
            "FireConfig: f_inc must be finite and >= 1.0 (got {})",
            self.f_inc
        );
        assert!(
            self.f_dec.is_finite() && self.f_dec > 0.0 && self.f_dec <= 1.0,
            "FireConfig: f_dec must be finite and in (0, 1] (got {})",
            self.f_dec
        );
        assert!(
            self.alpha_start.is_finite() && self.alpha_start >= 0.0 && self.alpha_start <= 1.0,
            "FireConfig: alpha_start must be finite and in [0, 1] (got {})",
            self.alpha_start
        );
        assert!(
            self.f_alpha.is_finite() && self.f_alpha > 0.0 && self.f_alpha <= 1.0,
            "FireConfig: f_alpha must be finite and in (0, 1] (got {})",
            self.f_alpha
        );
        assert!(
            self.dt_max.is_finite() && self.dt_max >= 0.0,
            "FireConfig: dt_max must be finite and >= 0 (got {})",
            self.dt_max
        );
        assert!(
            self.dt_min.is_finite() && self.dt_min >= 0.0,
            "FireConfig: dt_min must be finite and >= 0 (got {})",
            self.dt_min
        );
        if self.dt_max > 0.0 && self.dt_min > 0.0 {
            assert!(
                self.dt_min <= self.dt_max,
                "FireConfig: dt_min ({}) must be <= dt_max ({})",
                self.dt_min,
                self.dt_max
            );
        }
        assert!(
            self.dt_max_factor.is_finite() && self.dt_max_factor >= 1.0,
            "FireConfig: dt_max_factor must be finite and >= 1.0 (got {})",
            self.dt_max_factor
        );
        assert!(
            self.dt_min_factor.is_finite()
                && self.dt_min_factor > 0.0
                && self.dt_min_factor <= self.dt_max_factor,
            "FireConfig: dt_min_factor ({}) must be finite and in (0, dt_max_factor ({})]",
            self.dt_min_factor,
            self.dt_max_factor
        );
        assert!(
            self.f_tol.is_finite() && self.f_tol >= 0.0,
            "FireConfig: f_tol must be finite and >= 0 (got {})",
            self.f_tol
        );
    }
}

/// Runtime state and diagnostics for [`FirePlugin`].
#[derive(Clone, Copy, Debug)]
pub struct FireState {
    /// Whether FIRE relaxation is currently active (defaults to `true`).
    pub enabled: bool,
    /// Total number of active FIRE steps evaluated.
    pub step: usize,
    /// Number of consecutive steps with strictly positive global power `P > 0`.
    pub n_pos: usize,
    /// Current velocity-steering mixing parameter `alpha`.
    pub alpha: f64,
    /// Most recent timestep `dt` [s] held by FIRE.
    pub dt: f64,
    /// Initial timestep [s] captured on the first active step.
    pub dt_init: Option<f64>,
    /// Total number of global `P <= 0` velocity resets performed.
    pub reset_count: usize,
    /// `true` if `P <= 0` triggered a global velocity reset on the most recent step.
    pub last_reset: bool,
    /// Global power `P = Σ F_i · v_i` [W] evaluated on the most recent active step.
    pub last_power: f64,
    /// Global velocity L2 norm `|v|_2 = sqrt(Σ |v_i|²)` [m/s] measured before
    /// steering/reset on the most recent active step.
    pub last_vel_norm: f64,
    /// Global force L2 norm `|F|_2 = sqrt(Σ |F_i|²)` [N] evaluated on the most
    /// recent active step.
    pub last_force_norm: f64,
    /// `true` once `cfg.f_tol > 0.0` and `last_force_norm <= cfg.f_tol`.
    pub converged: bool,
}

impl Default for FireState {
    fn default() -> Self {
        Self::from_config(&FireConfig::default())
    }
}

impl FireState {
    /// Constructs an initialized [`FireState`] matching `cfg`.
    pub fn from_config(cfg: &FireConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            step: 0,
            n_pos: 0,
            alpha: cfg.alpha_start,
            dt: 0.0,
            dt_init: None,
            reset_count: 0,
            last_reset: false,
            last_power: 0.0,
            last_vel_norm: 0.0,
            last_force_norm: 0.0,
            converged: false,
        }
    }

    /// Resets per-stage adaptive state (`n_pos`, `alpha`, `converged`, and
    /// `dt` back to `dt_init` if known) for a new loading stage while
    /// preserving `enabled`, `step`, and `reset_count`.
    pub fn reset_stage(&mut self, cfg: &FireConfig) {
        self.n_pos = 0;
        self.alpha = cfg.alpha_start;
        if let Some(dt0) = self.dt_init {
            self.dt = dt0;
        }
        self.last_reset = false;
        self.last_power = 0.0;
        self.last_vel_norm = 0.0;
        self.last_force_norm = 0.0;
        self.converged = false;
    }
}

/// Computes rank-local scalar inner products `(P, |v|², |F|²)` over contiguous
/// SoA slices for `0..nlocal`:
///
/// - `P = Σ_{i < nlocal} F_i · v_i`
/// - `v2 = Σ_{i < nlocal} |v_i|²`
/// - `f2 = Σ_{i < nlocal} |F_i|²`
///
/// Allocation-free and atomic-free; ghost rows (`i >= nlocal`) are ignored.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal` or `force.len() < nlocal`.
#[inline]
pub fn fire_local_sums(vel: &[[Real; 3]], force: &[[Real; 3]], nlocal: usize) -> (f64, f64, f64) {
    assert!(
        vel.len() >= nlocal && force.len() >= nlocal,
        "fire_local_sums: slice length shorter than nlocal ({nlocal})"
    );
    let mut p = 0.0f64;
    let mut v2 = 0.0f64;
    let mut f2 = 0.0f64;
    for i in 0..nlocal {
        let v = vel[i];
        let f = force[i];
        let vx = v[0] as f64;
        let vy = v[1] as f64;
        let vz = v[2] as f64;
        let fx = f[0] as f64;
        let fy = f[1] as f64;
        let fz = f[2] as f64;
        p += fx * vx + fy * vy + fz * vz;
        v2 += vx * vx + vy * vy + vz * vz;
        f2 += fx * fx + fy * fy + fz * fz;
    }
    (p, v2, f2)
}

/// Applies the FIRE velocity-steering transformation in place over `0..nlocal`:
///
/// ```text
/// v_i <- (1 - alpha) * v_i + (alpha * v_norm / f_norm) * F_i
/// ```
///
/// When `f_norm == 0.0`, scales `v_i` by `(1 - alpha)` without dividing by
/// zero. Allocation-free and atomic-free; ghost rows (`i >= nlocal`) are
/// untouched.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal` or `force.len() < nlocal`.
#[inline]
pub fn fire_steer_velocities_soa(
    vel: &mut [[Real; 3]],
    force: &[[Real; 3]],
    nlocal: usize,
    alpha: f64,
    v_norm: f64,
    f_norm: f64,
) {
    assert!(
        vel.len() >= nlocal && force.len() >= nlocal,
        "fire_steer_velocities_soa: slice length shorter than nlocal ({nlocal})"
    );
    let one_minus_alpha = 1.0 - alpha;
    let f_scale = if f_norm > 0.0 && v_norm > 0.0 {
        alpha * (v_norm / f_norm)
    } else {
        0.0
    };
    for i in 0..nlocal {
        let v = vel[i];
        let f = force[i];
        vel[i] = [
            (one_minus_alpha * (v[0] as f64) + f_scale * (f[0] as f64)) as Real,
            (one_minus_alpha * (v[1] as f64) + f_scale * (f[1] as f64)) as Real,
            (one_minus_alpha * (v[2] as f64) + f_scale * (f[2] as f64)) as Real,
        ];
    }
}

/// Zeroes the velocity vectors of all local points `i < nlocal` in place.
///
/// Allocation-free and atomic-free; ghost rows (`i >= nlocal`) are untouched.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal`.
#[inline]
pub fn fire_zero_velocities_soa(vel: &mut [[Real; 3]], nlocal: usize) {
    assert!(
        vel.len() >= nlocal,
        "fire_zero_velocities_soa: slice length shorter than nlocal ({nlocal})"
    );
    for v in vel.iter_mut().take(nlocal) {
        *v = [0.0; 3];
    }
}

/// Pure FIRE (Bitzek et al. 2006) update kernel operating on pre-reduced
/// global scalars `(global_p, global_v2, global_f2)`.
///
/// Updates `vel[..nlocal]` and `state`, and returns the updated timestep `dt`
/// (which equals `current_dt` when `cfg.adaptive_dt` is `false` or when
/// `state.enabled` is `false`).
///
/// # Panics
///
/// Panics if `vel.len() < nlocal` or `force.len() < nlocal`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn fire_update(
    vel: &mut [[Real; 3]],
    force: &[[Real; 3]],
    nlocal: usize,
    global_p: f64,
    global_v2: f64,
    global_f2: f64,
    current_dt: f64,
    cfg: &FireConfig,
    state: &mut FireState,
) -> f64 {
    assert!(
        vel.len() >= nlocal && force.len() >= nlocal,
        "fire_update: slice length shorter than nlocal ({nlocal})"
    );
    if !state.enabled {
        state.last_reset = false;
        return current_dt;
    }

    let dt_init = *state.dt_init.get_or_insert(current_dt);
    let (dt_min, dt_max) = cfg.resolved_dt_bounds(dt_init);

    let v_norm = global_v2.max(0.0).sqrt();
    let f_norm = global_f2.max(0.0).sqrt();

    state.step += 1;
    state.last_power = global_p;
    state.last_vel_norm = v_norm;
    state.last_force_norm = f_norm;

    let mut next_dt = current_dt;

    if global_p > 0.0 {
        fire_steer_velocities_soa(vel, force, nlocal, state.alpha, v_norm, f_norm);
        state.n_pos += 1;
        state.last_reset = false;
        if state.n_pos > cfg.n_min {
            if cfg.adaptive_dt {
                next_dt = (current_dt * cfg.f_inc).min(dt_max);
            }
            state.alpha *= cfg.f_alpha;
        }
    } else {
        fire_zero_velocities_soa(vel, nlocal);
        state.n_pos = 0;
        state.alpha = cfg.alpha_start;
        state.reset_count += 1;
        state.last_reset = true;
        if cfg.adaptive_dt {
            next_dt = (current_dt * cfg.f_dec).max(dt_min);
        }
    }

    state.dt = next_dt;
    if cfg.f_tol > 0.0 && f_norm <= cfg.f_tol {
        state.converged = true;
    }
    next_dt
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostFinalIntegration`]
/// that applies global MPI-invariant FIRE velocity steering across all ranks.
pub fn fire_step(
    mut atoms: ResMut<Atom>,
    comm: Res<CommResource>,
    cfg: Res<FireConfig>,
    mut state: ResMut<FireState>,
) {
    if !state.enabled {
        state.last_reset = false;
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let (local_p, local_v2, local_f2) = fire_local_sums(&atoms.vel, &atoms.force, nlocal);

    // Every rank (including empty ranks with nlocal == 0) enters the three
    // collective sums so all ranks share identical global scalars.
    let global_p = comm.all_reduce_sum_f64(local_p);
    let global_v2 = comm.all_reduce_sum_f64(local_v2);
    let global_f2 = comm.all_reduce_sum_f64(local_f2);

    let current_dt = atoms.dt;
    let atoms_ref = &mut *atoms;
    let next_dt = fire_update(
        atoms_ref.vel.iter_mut().into_slice(),
        &atoms_ref.force,
        nlocal,
        global_p,
        global_v2,
        global_f2,
        current_dt,
        &cfg,
        &mut state,
    );
    if cfg.adaptive_dt {
        atoms_ref.dt = next_dt;
    }
}

#[derive(Clone, Debug)]
enum FireConfigSource {
    Default,
    Inline(FireConfig),
    Resource,
    TomlSection(String),
}

/// GRASS plugin that registers global MPI-invariant FIRE velocity-steering
/// relaxation ([`fire_step`]) in [`ParticleSimScheduleSet::PostFinalIntegration`].
///
/// Construct with:
/// - [`Self::default`] — inserts a default [`FireConfig`] if one is not already
///   present.
/// - [`Self::new`] — validates and inserts an explicit [`FireConfig`].
/// - [`Self::from_resource`] — uses an existing [`FireConfig`] resource
///   inserted by the caller.
/// - [`Self::from_toml`] — loads [`FireConfig`] from a TOML section via
///   [`Config::load`].
#[derive(Clone, Debug)]
pub struct FirePlugin {
    source: FireConfigSource,
}

impl Default for FirePlugin {
    fn default() -> Self {
        Self {
            source: FireConfigSource::Default,
        }
    }
}

impl FirePlugin {
    /// Creates a plugin that validates and inserts `config` as a resource.
    pub fn new(config: FireConfig) -> Self {
        config.validate();
        Self {
            source: FireConfigSource::Inline(config),
        }
    }

    /// Creates a plugin that reads an existing [`FireConfig`] resource.
    pub fn from_resource() -> Self {
        Self {
            source: FireConfigSource::Resource,
        }
    }

    /// Creates a plugin that loads [`FireConfig`] from the named TOML section
    /// via [`Config::load`].
    pub fn from_toml(section: impl Into<String>) -> Self {
        Self {
            source: FireConfigSource::TomlSection(section.into()),
        }
    }
}

impl Plugin for FirePlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["peri_fire"]
    }

    fn build(&self, app: &mut App) {
        let resolved_cfg = match &self.source {
            FireConfigSource::Default => {
                let existing = app.get_resource_ref::<FireConfig>().map(|cfg| {
                    cfg.validate();
                    *cfg
                });
                if let Some(cfg) = existing {
                    cfg
                } else {
                    let cfg = FireConfig::default();
                    app.add_resource(cfg);
                    cfg
                }
            }
            FireConfigSource::Inline(cfg) => {
                cfg.validate();
                app.add_resource(*cfg);
                *cfg
            }
            FireConfigSource::Resource => {
                let cfg = *app
                    .get_resource_ref::<FireConfig>()
                    .expect("FirePlugin::from_resource requires a FireConfig resource");
                cfg.validate();
                cfg
            }
            FireConfigSource::TomlSection(section) => {
                let cfg = Config::load::<FireConfig>(app, section);
                cfg.validate();
                cfg
            }
        };

        if app.get_resource_ref::<FireState>().is_none() {
            app.add_resource(FireState::from_config(&resolved_cfg));
        }

        app.add_update_system(
            fire_step.label(FIRE_STEP_LABEL),
            ParticleSimScheduleSet::PostFinalIntegration,
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::prelude::*;

    #[test]
    fn fire_local_sums_match_analytic_and_ignore_ghosts() {
        let vel: Vec<[Real; 3]> = vec![
            [1.0, 2.0, -2.0],  // |v|^2 = 9
            [0.0, -3.0, 4.0],  // |v|^2 = 25
            [10.0, 10.0, 0.0], // ghost -> ignored
        ];
        let force: Vec<[Real; 3]> = vec![
            [3.0, 0.0, 1.0],   // F·v = 3 - 2 = 1, |F|^2 = 10
            [0.0, -2.0, 1.0],  // F·v = 6 + 4 = 10, |F|^2 = 5
            [50.0, 50.0, 0.0], // ghost -> ignored
        ];
        let (p, v2, f2) = fire_local_sums(&vel, &force, 2);
        assert!((p - 11.0).abs() < 1e-14, "expected P=11, got {p}");
        assert!((v2 - 34.0).abs() < 1e-14, "expected v2=34, got {v2}");
        assert!((f2 - 15.0).abs() < 1e-14, "expected f2=15, got {f2}");
    }

    #[test]
    fn fire_steer_preserves_parallel_velocity_and_ignores_ghosts() {
        let mut vel: Vec<[Real; 3]> = vec![
            [3.0, 4.0, 0.0],   // |v| = 5
            [9.0, -9.0, 9.0],  // ghost -> untouched
        ];
        let force: Vec<[Real; 3]> = vec![
            [6.0, 8.0, 0.0],   // parallel to v, |F| = 10
            [1.0, 1.0, 1.0],
        ];
        fire_steer_velocities_soa(&mut vel, &force, 1, 0.1, 5.0, 10.0);
        assert!((vel[0][0] - 3.0).abs() < 1e-14);
        assert!((vel[0][1] - 4.0).abs() < 1e-14);
        assert!((vel[0][2] - 0.0).abs() < 1e-14);
        assert_eq!(vel[1], [9.0, -9.0, 9.0], "ghost row must not be touched");
    }

    #[test]
    fn fire_update_steers_grows_dt_and_resets_on_nonpositive_power() {
        let cfg = FireConfig::default()
            .with_n_min(2)
            .with_f_inc(1.2)
            .with_f_dec(0.5)
            .with_alpha_start(0.1)
            .with_f_alpha(0.9)
            .with_dt_max_factor(2.0)
            .with_dt_min_factor(0.1);
        cfg.validate();

        let mut state = FireState::from_config(&cfg);
        let mut dt = 1.0e-6;

        // 3 consecutive P > 0 steps: n_pos = 1, 2 (no dt/alpha change), then 3 (> n_min=2 -> grow dt, decay alpha).
        for step in 1..=3 {
            let mut vel: Vec<[Real; 3]> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
            let force: Vec<[Real; 3]> = vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
            let (p, v2, f2) = fire_local_sums(&vel, &force, 2);
            dt = fire_update(&mut vel, &force, 2, p, v2, f2, dt, &cfg, &mut state);
            assert_eq!(state.step, step);
            assert_eq!(state.n_pos, step);
            assert!(!state.last_reset);
            if step <= 2 {
                assert!((dt - 1.0e-6).abs() < 1e-20);
                assert!((state.alpha - 0.1).abs() < 1e-15);
            } else {
                assert!((dt - 1.2e-6).abs() < 1e-20);
                assert!((state.alpha - 0.09).abs() < 1e-15);
            }
        }

        // Now P <= 0 -> zero velocities, shrink dt, reset alpha and n_pos.
        let mut vel: Vec<[Real; 3]> = vec![[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
        let force: Vec<[Real; 3]> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (p, v2, f2) = fire_local_sums(&vel, &force, 2);
        assert!(p < 0.0);
        dt = fire_update(&mut vel, &force, 2, p, v2, f2, dt, &cfg, &mut state);
        assert_eq!(vel[0], [0.0; 3]);
        assert_eq!(vel[1], [0.0; 3]);
        assert_eq!(state.n_pos, 0);
        assert_eq!(state.reset_count, 1);
        assert!(state.last_reset);
        assert!((state.alpha - 0.1).abs() < 1e-15);
        assert!((dt - 0.6e-6).abs() < 1e-20);
    }

    #[test]
    fn fire_update_respects_dt_bounds_and_fixed_dt_mode() {
        let cfg_fixed = FireConfig::default()
            .with_n_min(0)
            .with_adaptive_dt(false)
            .with_f_tol(1e-6);
        let mut state = FireState::from_config(&cfg_fixed);
        let mut vel: Vec<[Real; 3]> = vec![[1.0, 0.0, 0.0]];
        let force: Vec<[Real; 3]> = vec![[1e-7, 0.0, 0.0]];
        let (p, v2, f2) = fire_local_sums(&vel, &force, 1);
        let dt = fire_update(&mut vel, &force, 1, p, v2, f2, 2.0e-6, &cfg_fixed, &mut state);
        assert_eq!(dt, 2.0e-6, "adaptive_dt = false must keep dt unchanged");
        assert!(state.converged, "force norm 1e-7 <= f_tol 1e-6 must converge");

        // Verify dt_min clamp on repeated resets.
        let cfg_clamped = FireConfig::default()
            .with_f_dec(0.1)
            .with_dt_min_factor(0.25);
        let mut state2 = FireState::from_config(&cfg_clamped);
        let mut vel2: Vec<[Real; 3]> = vec![[-1.0, 0.0, 0.0]];
        let force2: Vec<[Real; 3]> = vec![[1.0, 0.0, 0.0]];
        let dt2 = fire_update(&mut vel2, &force2, 1, -1.0, 1.0, 1.0, 1.0e-6, &cfg_clamped, &mut state2);
        assert!((dt2 - 0.25e-6).abs() < 1e-20);
    }

    #[test]
    fn fire_handles_zero_local_points() {
        let mut vel: Vec<[Real; 3]> = Vec::new();
        let force: Vec<[Real; 3]> = Vec::new();
        assert_eq!(fire_local_sums(&vel, &force, 0), (0.0, 0.0, 0.0));
        let cfg = FireConfig::default();
        let mut state = FireState::from_config(&cfg);
        let dt = fire_update(&mut vel, &force, 0, 0.0, 0.0, 0.0, 1.0e-6, &cfg, &mut state);
        assert_eq!(state.step, 1);
        assert!(state.last_reset);
        assert!((dt - 0.5e-6).abs() < 1e-20);
    }

    #[test]
    fn fire_relaxes_harmonic_oscillator_faster_than_quickmin() {
        // 1-D coupled 2-DOF anisotropic harmonic oscillator:
        //   V(x, y) = 0.5 * (k1 * x^2 + k2 * y^2), k1 = 100, k2 = 1 (stiffness ratio 100).
        // Start at (x0, y0) = (1.0, 1.0), v = 0, m = 1, dt0 = 0.05 (< 2 / sqrt(k1) = 0.2).
        let k1 = 100.0;
        let k2 = 1.0;
        let dt0 = 0.05;
        let nsteps = 400;

        // Run FIRE (with dt_max_factor = 1.5, still well below stability limit 0.2).
        let fire_cfg = FireConfig::default().with_dt_max_factor(1.5);
        let mut fire_state = FireState::from_config(&fire_cfg);
        let mut pos_f: Vec<[Real; 3]> = vec![[1.0, 1.0, 0.0]];
        let mut vel_f: Vec<[Real; 3]> = vec![[0.0, 0.0, 0.0]];
        let mut force_f: Vec<[Real; 3]> = vec![[-k1 * pos_f[0][0], -k2 * pos_f[0][1], 0.0]];
        let mut dt_f = dt0;
        for _ in 0..nsteps {
            // Velocity-Verlet kick-drift-kick
            for d in 0..2 {
                vel_f[0][d] += 0.5 * dt_f * force_f[0][d];
                pos_f[0][d] += dt_f * vel_f[0][d];
            }
            force_f[0] = [-k1 * pos_f[0][0], -k2 * pos_f[0][1], 0.0];
            for d in 0..2 {
                vel_f[0][d] += 0.5 * dt_f * force_f[0][d];
            }
            let (p, v2, f2) = fire_local_sums(&vel_f, &force_f, 1);
            dt_f = fire_update(&mut vel_f, &force_f, 1, p, v2, f2, dt_f, &fire_cfg, &mut fire_state);
        }
        let err_fire = (pos_f[0][0].powi(2) + pos_f[0][1].powi(2)).sqrt();

        // Run QuickMin at the same initial dt0.
        let mut pos_q: Vec<[Real; 3]> = vec![[1.0, 1.0, 0.0]];
        let mut vel_q: Vec<[Real; 3]> = vec![[0.0, 0.0, 0.0]];
        let mut force_q: Vec<[Real; 3]> = vec![[-k1 * pos_q[0][0], -k2 * pos_q[0][1], 0.0]];
        for _ in 0..nsteps {
            for d in 0..2 {
                vel_q[0][d] += 0.5 * dt0 * force_q[0][d];
                pos_q[0][d] += dt0 * vel_q[0][d];
            }
            force_q[0] = [-k1 * pos_q[0][0], -k2 * pos_q[0][1], 0.0];
            for d in 0..2 {
                vel_q[0][d] += 0.5 * dt0 * force_q[0][d];
            }
            crate::quickmin::quickmin_zero_opposing_velocities(&mut vel_q, &force_q, 1);
        }
        let err_quickmin = (pos_q[0][0].powi(2) + pos_q[0][1].powi(2)).sqrt();

        assert!(
            err_fire < 1e-4,
            "FIRE failed to relax anisotropic oscillator: err_fire={err_fire:.3e}"
        );
        assert!(
            err_fire < 0.1 * err_quickmin,
            "FIRE ({err_fire:.3e}) should converge much faster than QuickMin ({err_quickmin:.3e})"
        );
    }

    #[test]
    fn fire_plugin_from_toml_wires_and_runs_in_app() {
        let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.01
x_high = 0.02
y_low = -0.01
y_high = 0.02
z_low = -0.01
z_high = 0.02
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.005
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.003, 0.003, 0.003]
spacing = 0.001

[peri_fire]
n_min = 3
f_inc = 1.15
f_dec = 0.5
alpha_start = 0.12
f_alpha = 0.98
dt_max_factor = 1.25

[run]
steps = 4
dt = 1.0e-7
"#;

        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(BondBasedDefaultPlugins)
            .add_plugins(SyncTimestepPlugin)
            .add_plugins(FirePlugin::from_toml(DEFAULT_FIRE_TOML_SECTION));
        app.validate_capability_contracts();

        let observed = Arc::new(Mutex::new((0usize, 0.0f64)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            (move |state: Res<FireState>| {
                let mut g = sink.lock().unwrap();
                g.0 = state.step;
                g.1 = state.alpha;
            })
            .after(FIRE_STEP_LABEL),
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        let (steps, alpha) = *observed.lock().unwrap();
        assert_eq!(steps, 4);
        assert!(alpha > 0.0 && alpha <= 0.12);
    }
}
