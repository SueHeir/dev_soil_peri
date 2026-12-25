//! Cundall (1976) global kinetic-damping quasi-static relaxation plugin and
//! allocation-free SoA kernels.
//!
//! # Method
//!
//! Global kinetic damping (Cundall, P. A., 1976, "Explicit finite-difference
//! methods in geomechanics", in *Numerical Methods in Geomechanics*, Vol. 1,
//! C. S. Desai (ed.), ASCE, pp. 132–150; see also Underwood, P., 1983,
//! "Dynamic Relaxation", in *Computational Methods for Transient Analysis*,
//! North-Holland, pp. 245–265) obtains a static equilibrium state inside an
//! explicit velocity-Verlet loop without assembling a tangent stiffness matrix
//! or tuning a viscous damping coefficient:
//!
//! 1. At the end of each timestep (`ParticleSimScheduleSet::PostFinalIntegration`),
//!    evaluate the global translational kinetic energy
//!    `E_k^(n) = (1/2) sum_i m_i |v_i^(n)|^2` (summed across MPI ranks via
//!    `CommResource::all_reduce_sum_f64`).
//! 2. When a kinetic-energy peak is detected (`E_k^(n) < E_k^(n-1)` with
//!    `E_k^(n-1) > ke_threshold` and at least `min_steps_between_resets` steps
//!    since the previous reset), zero all local point velocities (`v_i = 0`)
//!    and restart the kinetic-energy trace from `0.0`.
//!
//! Because a conservative system attains a local maximum of kinetic energy as
//! it passes through a potential-energy minimum, resetting velocities at each
//! kinetic-energy peak removes oscillation energy globally without perturbing
//! prescribed boundary positions.
//!
//! # Layout and future GPU path
//!
//! The hot kernels ([`kinetic_energy_soa`] and [`zero_velocities_soa`]) operate
//! directly on contiguous SoA slices (`&[[Real; 3]]`, `&mut [[Real; 3]]`,
//! `&[Real]`) with zero heap allocations and no `f64` atomics: kinetic energy
//! is a standard parallel scalar reduction and velocity zeroing is an
//! embarrassingly parallel per-point write.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{Atom, CommResource, Config, ParticleSimScheduleSet, Real};

/// Schedule label for [`cundall_relax_step`].
///
/// Diagnostic systems that want to observe post-reset kinetic energy or reset
/// counts in [`ParticleSimScheduleSet::PostFinalIntegration`] can order
/// themselves `.after(CUNDALL_RELAX_LABEL)`.
pub const CUNDALL_RELAX_LABEL: &str = "peri_corr_cundall_relax";

/// Default TOML section name read by [`CundallRelaxPlugin::from_toml`].
pub const DEFAULT_CUNDALL_TOML_SECTION: &str = "peri_corr_cundall_relax";

fn default_enabled() -> bool {
    true
}

fn default_min_steps_between_resets() -> usize {
    1
}

/// Configuration for [`CundallRelaxPlugin`].
#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct CundallRelaxConfig {
    /// Initial enabled state copied into [`CundallRelaxState::enabled`]
    /// (defaults to `true`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Minimum previous kinetic energy \[J\] required to trigger a peak reset
    /// (defaults to `0.0`, meaning any strict drop from a positive kinetic
    /// energy triggers a reset).
    #[serde(default)]
    pub ke_threshold: f64,
    /// Minimum number of active steps that must elapse after a reset before
    /// another reset is permitted (defaults to `1`).
    #[serde(default = "default_min_steps_between_resets")]
    pub min_steps_between_resets: usize,
    /// Optional kinetic-energy convergence tolerance \[J\] (defaults to `0.0`,
    /// which disables automatic `converged` flagging). When `> 0.0`,
    /// [`CundallRelaxState::converged`] is set to `true` once a detected peak
    /// satisfies `last_peak_ke <= ke_tol` (or `global_ke <= ke_tol` after at
    /// least `min_steps_between_resets` steps).
    #[serde(default)]
    pub ke_tol: f64,
}

impl Default for CundallRelaxConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ke_threshold: 0.0,
            min_steps_between_resets: 1,
            ke_tol: 0.0,
        }
    }
}

impl CundallRelaxConfig {
    /// Builder helper to set [`Self::enabled`].
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Builder helper to set [`Self::ke_threshold`].
    pub fn with_ke_threshold(mut self, ke_threshold: f64) -> Self {
        self.ke_threshold = ke_threshold;
        self
    }

    /// Builder helper to set [`Self::min_steps_between_resets`].
    pub fn with_min_steps_between_resets(mut self, min_steps: usize) -> Self {
        self.min_steps_between_resets = min_steps;
        self
    }

    /// Builder helper to set [`Self::ke_tol`].
    pub fn with_ke_tol(mut self, ke_tol: f64) -> Self {
        self.ke_tol = ke_tol;
        self
    }

    /// Validates configuration invariants.
    ///
    /// # Panics
    ///
    /// Panics if `ke_threshold` or `ke_tol` is negative or non-finite.
    pub fn validate(&self) {
        assert!(
            self.ke_threshold.is_finite() && self.ke_threshold >= 0.0,
            "CundallRelaxConfig: ke_threshold must be finite and >= 0 (got {})",
            self.ke_threshold
        );
        assert!(
            self.ke_tol.is_finite() && self.ke_tol >= 0.0,
            "CundallRelaxConfig: ke_tol must be finite and >= 0 (got {})",
            self.ke_tol
        );
    }
}

/// Runtime state and diagnostics for [`CundallRelaxPlugin`].
#[derive(Clone, Copy, Debug)]
pub struct CundallRelaxState {
    /// Whether kinetic damping is currently active (defaults to `true`).
    pub enabled: bool,
    /// Total number of active steps evaluated by [`cundall_update`].
    pub step: usize,
    /// Global kinetic energy \[J\] from the previous active step, reset to `0.0`
    /// immediately after a velocity reset.
    pub prev_ke: f64,
    /// Global kinetic energy \[J\] evaluated on the most recent active step
    /// (measured before any velocity reset on that step).
    pub last_ke: f64,
    /// Global kinetic energy \[J\] at the most recent detected peak.
    pub last_peak_ke: f64,
    /// Maximum kinetic-energy peak \[J\] observed since initialization (or since
    /// the last call to [`Self::reset_tracking`]).
    pub max_peak_ke: f64,
    /// Total number of global velocity resets performed.
    pub reset_count: usize,
    /// `true` if a global velocity reset was triggered on the most recent step.
    pub last_reset: bool,
    /// Number of active steps elapsed since the last global velocity reset.
    pub steps_since_reset: usize,
    /// `true` once `cfg.ke_tol > 0.0` and the kinetic energy has fallen below
    /// `cfg.ke_tol`.
    pub converged: bool,
}

impl Default for CundallRelaxState {
    fn default() -> Self {
        Self {
            enabled: true,
            step: 0,
            prev_ke: 0.0,
            last_ke: 0.0,
            last_peak_ke: 0.0,
            max_peak_ke: 0.0,
            reset_count: 0,
            last_reset: false,
            steps_since_reset: 0,
            converged: false,
        }
    }
}

impl CundallRelaxState {
    /// Creates a state initialized with the given `enabled` flag.
    pub fn with_enabled(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Resets peak-tracking and convergence flags for a new loading stage while
    /// preserving `enabled`, `step`, and `reset_count`.
    pub fn reset_tracking(&mut self) {
        self.prev_ke = 0.0;
        self.last_ke = 0.0;
        self.last_peak_ke = 0.0;
        self.max_peak_ke = 0.0;
        self.last_reset = false;
        self.steps_since_reset = 0;
        self.converged = false;
    }
}

/// Computes the rank-local translational kinetic energy
/// `0.5 * sum_{i < nlocal} m_i |v_i|^2` \[J\] over contiguous SoA slices.
///
/// Allocation-free and atomic-free; ghost rows (`i >= nlocal`) are ignored.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal` or `mass.len() < nlocal`.
#[inline]
pub fn kinetic_energy_soa(vel: &[[Real; 3]], mass: &[Real], nlocal: usize) -> f64 {
    assert!(
        vel.len() >= nlocal && mass.len() >= nlocal,
        "kinetic_energy_soa: slice length shorter than nlocal ({nlocal})"
    );
    let mut ke = 0.0f64;
    for i in 0..nlocal {
        let v = vel[i];
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        ke += 0.5 * mass[i] * v2;
    }
    ke
}

/// Zeroes the velocity vectors of all local points `i < nlocal` in place.
///
/// Allocation-free and atomic-free; ghost rows (`i >= nlocal`) are untouched.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal`.
#[inline]
pub fn zero_velocities_soa(vel: &mut [[Real; 3]], nlocal: usize) {
    assert!(
        vel.len() >= nlocal,
        "zero_velocities_soa: slice length shorter than nlocal ({nlocal})"
    );
    for v in vel.iter_mut().take(nlocal) {
        *v = [0.0; 3];
    }
}

/// Pure Cundall (1976) peak-detection and global velocity-reset kernel.
///
/// Given the globally summed kinetic energy `global_ke` for the current step,
/// updates `state` and zeroes `vel[..nlocal]` whenever a kinetic-energy peak is
/// detected (`global_ke < state.prev_ke`, `state.prev_ke > cfg.ke_threshold`,
/// and `state.steps_since_reset >= cfg.min_steps_between_resets`).
///
/// Returns `true` if velocities were reset on this step.
///
/// # Panics
///
/// Panics if `vel.len() < nlocal`.
#[inline]
pub fn cundall_update(
    vel: &mut [[Real; 3]],
    global_ke: f64,
    nlocal: usize,
    cfg: &CundallRelaxConfig,
    state: &mut CundallRelaxState,
) -> bool {
    assert!(
        vel.len() >= nlocal,
        "cundall_update: slice length shorter than nlocal ({nlocal})"
    );
    if !state.enabled {
        state.last_reset = false;
        return false;
    }

    state.step += 1;
    state.last_ke = global_ke;

    let can_reset = state.steps_since_reset >= cfg.min_steps_between_resets
        && state.prev_ke > cfg.ke_threshold
        && global_ke < state.prev_ke;

    if can_reset {
        zero_velocities_soa(vel, nlocal);
        let peak = state.prev_ke;
        state.last_peak_ke = peak;
        if peak > state.max_peak_ke {
            state.max_peak_ke = peak;
        }
        state.prev_ke = 0.0;
        state.reset_count += 1;
        state.last_reset = true;
        state.steps_since_reset = 0;
        // A reset already satisfies the cooldown and global_ke is strictly below the peak.
        if cfg.ke_tol > 0.0 && global_ke <= cfg.ke_tol {
            state.converged = true;
        }
        true
    } else {
        state.prev_ke = global_ke;
        state.last_reset = false;
        state.steps_since_reset += 1;
        if cfg.ke_tol > 0.0
            && state.steps_since_reset >= cfg.min_steps_between_resets
            && global_ke <= cfg.ke_tol
        {
            state.converged = true;
        }
        false
    }
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostFinalIntegration`]
/// that applies Cundall (1976) global kinetic damping across all MPI ranks.
pub fn cundall_relax_step(
    mut atoms: ResMut<Atom>,
    comm: Res<CommResource>,
    cfg: Res<CundallRelaxConfig>,
    mut state: ResMut<CundallRelaxState>,
) {
    if !state.enabled {
        state.last_reset = false;
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let local_ke = kinetic_energy_soa(&atoms.vel, &atoms.mass, nlocal);
    let global_ke = comm.all_reduce_sum_f64(local_ke);
    let atoms_ref = &mut *atoms;
    let _ = cundall_update(
        atoms_ref.vel.iter_mut().into_slice(),
        global_ke,
        nlocal,
        &cfg,
        &mut state,
    );
}

#[derive(Clone, Debug)]
enum CundallConfigSource {
    Default,
    Inline(CundallRelaxConfig),
    Resource,
    TomlSection(String),
}

/// GRASS plugin that registers Cundall (1976) global kinetic-damping
/// quasi-static relaxation ([`cundall_relax_step`]) in
/// [`ParticleSimScheduleSet::PostFinalIntegration`].
///
/// Construct with:
/// - [`Self::default`] — inserts a default [`CundallRelaxConfig`] if one is not
///   already present.
/// - [`Self::new`] — validates and inserts an explicit [`CundallRelaxConfig`].
/// - [`Self::from_resource`] — uses an existing [`CundallRelaxConfig`] resource
///   inserted by the caller.
/// - [`Self::from_toml`] — loads [`CundallRelaxConfig`] from a TOML section via
///   [`Config::load`].
#[derive(Clone, Debug)]
pub struct CundallRelaxPlugin {
    source: CundallConfigSource,
}

impl Default for CundallRelaxPlugin {
    fn default() -> Self {
        Self {
            source: CundallConfigSource::Default,
        }
    }
}

impl CundallRelaxPlugin {
    /// Creates a plugin that validates and inserts `config` as a resource.
    pub fn new(config: CundallRelaxConfig) -> Self {
        config.validate();
        Self {
            source: CundallConfigSource::Inline(config),
        }
    }

    /// Creates a plugin that reads an existing [`CundallRelaxConfig`] resource.
    pub fn from_resource() -> Self {
        Self {
            source: CundallConfigSource::Resource,
        }
    }

    /// Creates a plugin that loads [`CundallRelaxConfig`] from the named TOML
    /// section via [`Config::load`].
    pub fn from_toml(section: impl Into<String>) -> Self {
        Self {
            source: CundallConfigSource::TomlSection(section.into()),
        }
    }
}

impl Plugin for CundallRelaxPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["peri_corr_cundall_relax"]
    }

    fn build(&self, app: &mut App) {
        let initial_enabled = match &self.source {
            CundallConfigSource::Default => {
                let existing = app.get_resource_ref::<CundallRelaxConfig>().map(|cfg| {
                    cfg.validate();
                    cfg.enabled
                });
                if let Some(enabled) = existing {
                    enabled
                } else {
                    let cfg = CundallRelaxConfig::default();
                    let enabled = cfg.enabled;
                    app.add_resource(cfg);
                    enabled
                }
            }
            CundallConfigSource::Inline(cfg) => {
                cfg.validate();
                app.add_resource(*cfg);
                cfg.enabled
            }
            CundallConfigSource::Resource => {
                if let Some(cfg) = app.get_resource_ref::<CundallRelaxConfig>() {
                    cfg.validate();
                    cfg.enabled
                } else {
                    true
                }
            }
            CundallConfigSource::TomlSection(section) => {
                Config::load::<CundallRelaxConfig>(app, section);
                if let Some(cfg) = app.get_resource_ref::<CundallRelaxConfig>() {
                    cfg.validate();
                    cfg.enabled
                } else {
                    true
                }
            }
        };

        if app.get_resource_ref::<CundallRelaxState>().is_none() {
            app.add_resource(CundallRelaxState::with_enabled(initial_enabled));
        }

        app.add_update_system(
            cundall_relax_step.label(CUNDALL_RELAX_LABEL),
            ParticleSimScheduleSet::PostFinalIntegration,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinetic_energy_and_zero_velocities_ignore_ghosts() {
        let mut vel: Vec<[Real; 3]> = vec![
            [3.0, 4.0, 0.0],    // |v|^2 = 25, m = 2 -> KE = 25
            [0.0, 0.0, -2.0],   // |v|^2 = 4,  m = 3 -> KE = 6
            [10.0, 20.0, 30.0], // ghost (index >= nlocal)
        ];
        let mass: Vec<Real> = vec![2.0, 3.0, 100.0];

        let ke = kinetic_energy_soa(&vel, &mass, 2);
        assert!((ke - 31.0).abs() < 1e-14, "expected 31.0, got {ke}");

        zero_velocities_soa(&mut vel, 2);
        assert_eq!(vel[0], [0.0; 3]);
        assert_eq!(vel[1], [0.0; 3]);
        assert_eq!(vel[2], [10.0, 20.0, 30.0], "ghost row must not be touched");
    }

    #[test]
    fn handles_zero_local_points() {
        let mut vel: Vec<[Real; 3]> = Vec::new();
        assert_eq!(kinetic_energy_soa(&vel, &[], 0), 0.0);
        zero_velocities_soa(&mut vel, 0);
        let cfg = CundallRelaxConfig::default();
        let mut state = CundallRelaxState::default();
        assert!(!cundall_update(&mut vel, 0.0, 0, &cfg, &mut state));
        assert_eq!(state.reset_count, 0);
    }

    #[test]
    fn peak_detection_resets_at_strict_drop_and_tracks_peaks() {
        let cfg = CundallRelaxConfig::default();
        let mut state = CundallRelaxState::default();
        let mut vel: Vec<[Real; 3]> = vec![[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]];

        // Rising KE: 1.0 -> 3.0 -> 5.0 (no reset)
        assert!(!cundall_update(&mut vel, 1.0, 2, &cfg, &mut state));
        assert!(!cundall_update(&mut vel, 3.0, 2, &cfg, &mut state));
        assert!(!cundall_update(&mut vel, 5.0, 2, &cfg, &mut state));
        assert_eq!(state.reset_count, 0);
        assert_eq!(vel[0], [1.0, 2.0, 3.0]);

        // Drop from 5.0 to 4.5 -> peak detected, velocities zeroed.
        assert!(cundall_update(&mut vel, 4.5, 2, &cfg, &mut state));
        assert_eq!(state.reset_count, 1);
        assert!(state.last_reset);
        assert!((state.last_peak_ke - 5.0).abs() < 1e-14);
        assert!((state.max_peak_ke - 5.0).abs() < 1e-14);
        assert_eq!(state.prev_ke, 0.0);
        assert_eq!(state.steps_since_reset, 0);
        assert_eq!(vel, vec![[0.0; 3]; 2]);

        // Next step rises from 0.0 -> 0.8 -> 1.2 -> drops to 1.0 -> second reset.
        vel[0] = [0.5, 0.0, 0.0];
        assert!(!cundall_update(&mut vel, 0.8, 2, &cfg, &mut state));
        assert!(!cundall_update(&mut vel, 1.2, 2, &cfg, &mut state));
        assert!(cundall_update(&mut vel, 1.0, 2, &cfg, &mut state));
        assert_eq!(state.reset_count, 2);
        assert!((state.last_peak_ke - 1.2).abs() < 1e-14);
        assert!((state.max_peak_ke - 5.0).abs() < 1e-14);
        assert_eq!(vel[0], [0.0; 3]);
    }

    #[test]
    fn disabled_state_and_cooldown_and_threshold_work() {
        let cfg = CundallRelaxConfig::default()
            .with_ke_threshold(2.0)
            .with_min_steps_between_resets(3)
            .with_ke_tol(0.5);
        let mut state = CundallRelaxState::with_enabled(false);
        let mut vel: Vec<[Real; 3]> = vec![[1.0, 0.0, 0.0]];

        // Disabled -> no-op.
        assert!(!cundall_update(&mut vel, 10.0, 1, &cfg, &mut state));
        assert!(!cundall_update(&mut vel, 5.0, 1, &cfg, &mut state));
        assert_eq!(state.reset_count, 0);
        assert_eq!(vel[0], [1.0, 0.0, 0.0]);

        // Re-enable: drop below ke_threshold=2.0 must NOT trigger reset.
        state.enabled = true;
        assert!(!cundall_update(&mut vel, 1.5, 1, &cfg, &mut state));
        assert!(!cundall_update(&mut vel, 1.0, 1, &cfg, &mut state));
        assert!(!cundall_update(&mut vel, 0.4, 1, &cfg, &mut state));
        assert_eq!(state.reset_count, 0);
        // After 3 steps with global_ke = 0.4 <= ke_tol = 0.5, converged is true.
        assert!(state.converged);

        // Reset tracking for a new stage and verify min_steps_between_resets=3.
        state.reset_tracking();
        assert!(!state.converged);
        assert!(!cundall_update(&mut vel, 10.0, 1, &cfg, &mut state)); // steps_since_reset = 1
        assert!(!cundall_update(&mut vel, 9.0, 1, &cfg, &mut state)); // blocked by cooldown (1 < 3)
        assert!(!cundall_update(&mut vel, 8.0, 1, &cfg, &mut state)); // blocked by cooldown (2 < 3)
        assert!(cundall_update(&mut vel, 7.0, 1, &cfg, &mut state)); // allowed (3 >= 3)
        assert_eq!(state.reset_count, 1);
        assert_eq!(vel[0], [0.0; 3]);
    }

    #[test]
    fn cundall_relaxes_1d_harmonic_oscillator_to_exact_equilibrium() {
        // m * x'' + k * x = f0  =>  x_eq = f0 / k = 2.5
        let m = 1.0f64;
        let k = 4.0f64;
        let f0 = 10.0f64;
        let x_eq = f0 / k;
        let dt = 0.05f64;

        let mut x = 0.0f64;
        let mut vel: Vec<[Real; 3]> = vec![[0.0; 3]];
        let mass: Vec<Real> = vec![m as Real];
        let mut f = f0 - k * x;

        let cfg = CundallRelaxConfig::default().with_ke_tol(1e-14);
        let mut state = CundallRelaxState::default();

        for _ in 0..1000 {
            // Velocity-Verlet initial half-kick + drift.
            let v_half = vel[0][0] as f64 + 0.5 * dt * (f / m);
            x += dt * v_half;
            // Force at updated position.
            f = f0 - k * x;
            // Final half-kick.
            vel[0][0] = (v_half + 0.5 * dt * (f / m)) as Real;
            // Cundall kinetic damping.
            let ke = kinetic_energy_soa(&vel, &mass, 1);
            let _ = cundall_update(&mut vel, ke, 1, &cfg, &mut state);
            if state.converged {
                break;
            }
        }

        assert!(state.reset_count >= 5, "expected multiple kinetic-energy peaks");
        assert!(state.converged, "oscillator should converge within 1000 steps");
        assert!(
            (x - x_eq).abs() < 1e-6,
            "expected equilibrium x_eq={x_eq}, got x={x} (err={})",
            (x - x_eq).abs()
        );
    }

    #[test]
    fn toml_deserialization_works() {
        let cfg: CundallRelaxConfig = toml::from_str(
            r#"
            enabled = true
            ke_threshold = 1.0e-12
            min_steps_between_resets = 2
            ke_tol = 1.0e-9
            "#,
        )
        .expect("parse CundallRelaxConfig");
        cfg.validate();
        assert!(cfg.enabled);
        assert!((cfg.ke_threshold - 1.0e-12).abs() < 1e-24);
        assert_eq!(cfg.min_steps_between_resets, 2);
        assert!((cfg.ke_tol - 1.0e-9).abs() < 1e-20);

        let def: CundallRelaxConfig = toml::from_str("").expect("parse default CundallRelaxConfig");
        assert_eq!(def, CundallRelaxConfig::default());
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::{cundall_update, CundallRelaxConfig, CundallRelaxState, Real};

    fn reset_after_drop(speed: Real) -> CundallRelaxState {
        let cfg = CundallRelaxConfig::default().with_ke_tol(1.0);
        cfg.validate();
        let mut state = CundallRelaxState::default();
        // One 2 kg particle: kinetic energy in joules equals speed squared.
        let mut vel = [[3.0, 0.0, 0.0]];
        assert!(!cundall_update(&mut vel, 9.0, 1, &cfg, &mut state));
        assert_eq!(state.steps_since_reset, 1);
        assert!(!state.converged);

        vel[0][0] = speed;
        #[allow(clippy::useless_conversion, reason = "`Real` may be `f32`")]
        let ke = f64::from(speed).powi(2);
        assert!(cundall_update(&mut vel, ke, 1, &cfg, &mut state));
        assert_eq!(state.last_peak_ke, 9.0);
        assert_eq!(state.last_ke, ke);
        assert_eq!(vel, [[0.0; 3]]);
        state
    }

    #[test]
    fn reset_at_current_energy_tolerance_converges() {
        let state = reset_after_drop(1.0);
        assert!(state.converged, "9 -> 1 J after 1 step, ke_tol = 1 J");
    }

    #[test]
    fn reset_above_tolerance_does_not_converge_from_zeroed_velocity() {
        let state = reset_after_drop(2.0);
        assert!(!state.converged, "9 -> 4 J after 1 step, ke_tol = 1 J");
    }

    #[test]
    fn current_energy_at_cooldown_boundary_is_independent_of_reset_threshold() {
        // For a 2 kg particle the samples are 1, 9, 0.25 J. With a two-step
        // cooldown, the first eligible sample at or below 1 J is step three.
        // A threshold equal to the peak suppresses only the velocity reset.
        for (threshold, expect_reset) in [(9.0, false), (0.0, true)] {
            let cfg = CundallRelaxConfig::default()
                .with_min_steps_between_resets(2)
                .with_ke_threshold(threshold)
                .with_ke_tol(1.0);
            cfg.validate();
            let mut state = CundallRelaxState::default();
            for (speed, expected) in [(1.0, false), (3.0, false), (0.5, true)] {
                let mut vel = [[speed, 0.0, 0.0]];
                #[allow(clippy::useless_conversion, reason = "`Real` may be `f32`")]
                let ke = f64::from(speed).powi(2);
                let reset = cundall_update(&mut vel, ke, 1, &cfg, &mut state);
                assert_eq!(reset, expect_reset && state.step == 3);
                assert_eq!(
                    state.converged, expected,
                    "step {}, KE={ke} J, tol=1 J, threshold={threshold} J",
                    state.step
                );
            }
        }
    }
}
