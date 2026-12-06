//! Mass-proportional viscous damping plugin and allocation-free SoA helper.
//!
//! Applies linear mass-proportional viscous damping
//!
//! ```text
//! F_i <- F_i - gamma * m_i * v_i
//! ```
//!
//! to every local point `i < nlocal` in [`ParticleSimScheduleSet::PostForce`].
//! This is commonly used in explicit dynamic peridynamics to suppress acoustic
//! ringing from sudden thermal or mechanical loading, or to perform damped
//! dynamic relaxation without modifying the integrator.
//!
//! # Layout and future GPU path
//!
//! [`apply_viscous_damping_soa`] operates directly on contiguous SoA slices
//! (`&mut [[Real; 3]]`, `&[[Real; 3]]`, `&[Real]`) with zero heap allocations
//! and no `f64` atomics, so each point update is independent and directly
//! portable to a device kernel.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{Atom, Config, ParticleSimScheduleSet, Real};

/// Schedule label for [`apply_viscous_damping_system`].
///
/// Systems in [`ParticleSimScheduleSet::PostForce`] that want to run before or
/// after viscous damping (for example, clamped grip layers that should zero
/// forces after damping) can order themselves relative to this label.
pub const VISCOUS_DAMPING_APPLY_LABEL: &str = "peri_viscous_damping_apply";

/// Default TOML section name read by [`ViscousDampingPlugin::from_toml`].
pub const DEFAULT_VISCOUS_DAMPING_TOML_SECTION: &str = "viscous_damping";

fn default_enabled() -> bool {
    true
}

/// Configuration for [`ViscousDampingPlugin`].
///
/// Applies `F_i -= gamma * m_i * v_i` to every local point when `enabled` is
/// `true` and `gamma > 0.0`.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct ViscousDampingConfig {
    /// Mass-proportional viscous damping coefficient `gamma` [1/s].
    /// Values equal to `0.0` leave forces untouched.
    #[serde(default)]
    pub gamma: f64,
    /// Whether viscous damping is currently active (defaults to `true`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl Default for ViscousDampingConfig {
    fn default() -> Self {
        Self {
            gamma: 0.0,
            enabled: true,
        }
    }
}

impl ViscousDampingConfig {
    /// Creates an enabled viscous-damping configuration with coefficient
    /// `gamma` [1/s].
    #[inline]
    pub fn new(gamma: f64) -> Self {
        Self {
            gamma,
            enabled: true,
        }
    }

    /// Builder helper to enable or disable viscous damping.
    #[inline]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Validates configuration invariants.
    ///
    /// # Panics
    ///
    /// Panics if `gamma` is negative or non-finite.
    pub fn validate(&self) {
        assert!(
            self.gamma.is_finite() && self.gamma >= 0.0,
            "ViscousDampingConfig: gamma must be finite and >= 0 (got {})",
            self.gamma
        );
    }
}

/// Runtime diagnostic state for [`ViscousDampingPlugin`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ViscousDampingState {
    /// Number of local points damped on the most recent pass.
    pub last_damped: usize,
}

/// Subtracts mass-proportional viscous damping `gamma * mass[i] * vel[i]` from
/// `force[i]` for every local point `i < nlocal`.
///
/// Returns the number of local points updated (`nlocal` when `gamma > 0.0`,
/// `0` when `gamma <= 0.0` or `nlocal == 0`). Ghost rows (`i >= nlocal`) are
/// never modified.
///
/// # Panics
///
/// Panics if `gamma` is negative or non-finite, or if any slice is shorter
/// than `nlocal`.
#[inline]
pub fn apply_viscous_damping_soa(
    force: &mut [[Real; 3]],
    vel: &[[Real; 3]],
    mass: &[Real],
    nlocal: usize,
    gamma: f64,
) -> usize {
    assert!(
        gamma.is_finite() && gamma >= 0.0,
        "apply_viscous_damping_soa: gamma must be finite and >= 0 (got {gamma})"
    );
    assert!(
        force.len() >= nlocal && vel.len() >= nlocal && mass.len() >= nlocal,
        "apply_viscous_damping_soa: slice length shorter than nlocal ({nlocal})"
    );
    if nlocal == 0 || gamma <= 0.0 {
        return 0;
    }
    let g = gamma as Real;
    for i in 0..nlocal {
        let c = g * mass[i];
        let v = vel[i];
        force[i][0] -= c * v[0];
        force[i][1] -= c * v[1];
        force[i][2] -= c * v[2];
    }
    nlocal
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostForce`] that
/// applies mass-proportional viscous damping to all local points when
/// [`ViscousDampingConfig::enabled`] is `true` and `gamma > 0.0`.
pub fn apply_viscous_damping_system(
    mut atoms: ResMut<Atom>,
    cfg: Res<ViscousDampingConfig>,
    mut state: ResMut<ViscousDampingState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !cfg.enabled || cfg.gamma <= 0.0 {
        state.last_damped = 0;
        return;
    }
    let atoms_ref = &mut *atoms;
    state.last_damped = apply_viscous_damping_soa(
        atoms_ref.force.iter_mut().into_slice(),
        &atoms_ref.vel,
        &atoms_ref.mass,
        nlocal,
        cfg.gamma,
    );
}

#[derive(Clone, Copy, Debug)]
enum ConfigSource {
    Inline(ViscousDampingConfig),
    Resource,
    TomlSection(&'static str),
}

/// Plugin that registers mass-proportional viscous damping
/// ([`apply_viscous_damping_system`]) in [`ParticleSimScheduleSet::PostForce`].
///
/// Construct with:
/// - [`ViscousDampingPlugin::new`] to supply a [`ViscousDampingConfig`]
///   directly,
/// - [`ViscousDampingPlugin::from_gamma`] as a shorthand for a positive
///   damping coefficient,
/// - [`ViscousDampingPlugin::from_resource`] if the caller has already
///   inserted [`ViscousDampingConfig`] into the [`App`], or
/// - [`ViscousDampingPlugin::from_toml`] to load `[viscous_damping]` (or a
///   custom section name) from the simulation TOML [`Config`].
#[derive(Clone, Copy, Debug)]
pub struct ViscousDampingPlugin {
    source: ConfigSource,
}

impl ViscousDampingPlugin {
    /// Creates a plugin that validates and inserts `config` as a resource.
    pub fn new(config: ViscousDampingConfig) -> Self {
        config.validate();
        Self {
            source: ConfigSource::Inline(config),
        }
    }

    /// Shorthand for `ViscousDampingPlugin::new(ViscousDampingConfig::new(gamma))`.
    pub fn from_gamma(gamma: f64) -> Self {
        Self::new(ViscousDampingConfig::new(gamma))
    }

    /// Creates a plugin that reads a [`ViscousDampingConfig`] resource inserted
    /// by the caller.
    pub fn from_resource() -> Self {
        Self {
            source: ConfigSource::Resource,
        }
    }

    /// Creates a plugin that loads [`ViscousDampingConfig`] from `section` in
    /// the simulation TOML [`Config`] (falling back to defaults if absent).
    pub fn from_toml(section: &'static str) -> Self {
        Self {
            source: ConfigSource::TomlSection(section),
        }
    }

    /// Creates a plugin that loads [`ViscousDampingConfig`] from
    /// [`DEFAULT_VISCOUS_DAMPING_TOML_SECTION`] (`[viscous_damping]`).
    pub fn from_default_toml() -> Self {
        Self::from_toml(DEFAULT_VISCOUS_DAMPING_TOML_SECTION)
    }
}

impl Plugin for ViscousDampingPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["peri_viscous_damping"]
    }

    fn build(&self, app: &mut App) {
        match self.source {
            ConfigSource::Inline(cfg) => {
                cfg.validate();
                app.add_resource(cfg);
            }
            ConfigSource::Resource => {
                if let Some(cfg) = app.get_resource_ref::<ViscousDampingConfig>() {
                    cfg.validate();
                }
            }
            ConfigSource::TomlSection(section) => {
                let cfg = Config::load::<ViscousDampingConfig>(app, section);
                cfg.validate();
            }
        }
        if app.get_resource_ref::<ViscousDampingState>().is_none() {
            app.add_resource(ViscousDampingState::default());
        }
        app.add_update_system(
            apply_viscous_damping_system.label(VISCOUS_DAMPING_APPLY_LABEL),
            ParticleSimScheduleSet::PostForce,
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::prelude::*;

    #[test]
    fn viscous_damping_soa_subtracts_gamma_m_v_and_ignores_ghosts() {
        let mut force: Vec<[Real; 3]> = vec![
            [10.0, -5.0, 2.0],
            [0.0, 1.0, -3.0],
            [7.0, 8.0, 9.0], // ghost (index >= nlocal) -> untouched
        ];
        let vel: Vec<[Real; 3]> = vec![
            [1.0, -2.0, 0.5],
            [-3.0, 4.0, 2.0],
            [10.0, 10.0, 10.0],
        ];
        let mass: Vec<Real> = vec![2.0, 0.5, 100.0];
        let gamma = 3.0;

        let damped = apply_viscous_damping_soa(&mut force, &vel, &mass, 2, gamma);
        assert_eq!(damped, 2);

        // Point 0: c = 3.0 * 2.0 = 6.0 -> F - 6.0 * [1, -2, 0.5] = [4, 7, -1]
        assert!((force[0][0] as f64 - 4.0).abs() < 1e-12);
        assert!((force[0][1] as f64 - 7.0).abs() < 1e-12);
        assert!((force[0][2] as f64 - (-1.0)).abs() < 1e-12);

        // Point 1: c = 3.0 * 0.5 = 1.5 -> F - 1.5 * [-3, 4, 2] = [4.5, -5, -6]
        assert!((force[1][0] as f64 - 4.5).abs() < 1e-12);
        assert!((force[1][1] as f64 - (-5.0)).abs() < 1e-12);
        assert!((force[1][2] as f64 - (-6.0)).abs() < 1e-12);

        // Ghost row must not be modified.
        assert_eq!(force[2], [7.0, 8.0, 9.0]);
    }

    #[test]
    fn viscous_damping_soa_noop_for_zero_gamma_or_zero_nlocal() {
        let mut force: Vec<[Real; 3]> = vec![[1.0, 2.0, 3.0]];
        let vel: Vec<[Real; 3]> = vec![[4.0, 5.0, 6.0]];
        let mass: Vec<Real> = vec![2.0];

        assert_eq!(apply_viscous_damping_soa(&mut force, &vel, &mass, 1, 0.0), 0);
        assert_eq!(force[0], [1.0, 2.0, 3.0]);

        assert_eq!(apply_viscous_damping_soa(&mut force, &vel, &mass, 0, 5.0), 0);
        assert_eq!(force[0], [1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "gamma must be finite and >= 0")]
    fn viscous_damping_config_rejects_negative_gamma() {
        ViscousDampingConfig::new(-1.0).validate();
    }

    #[test]
    fn viscous_damping_plugin_decays_free_particle_velocity_in_app() {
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
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.002, 0.002, 0.002]
spacing = 0.001

[viscous_damping]
gamma = 2.0e4

[run]
steps = 200
dt = 5.0e-7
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
            .add_plugins(ViscousDampingPlugin::from_default_toml());
        app.validate_capability_contracts();

        // Give the whole block a uniform rigid-body velocity v0 = (1, 0, 0) m/s
        // on step 0 so internal bond forces stay identically zero and only
        // viscous damping decelerates the block: v(t) = v0 * exp(-gamma * t).
        let init_done = Arc::new(Mutex::new(false));
        let init_flag = Arc::clone(&init_done);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>| {
                let mut done = init_flag.lock().unwrap();
                if *done {
                    return;
                }
                *done = true;
                for i in 0..atoms.len() {
                    atoms.vel[i] = [1.0, 0.0, 0.0];
                }
            },
            ParticleSimScheduleSet::Neighbor,
        );

        let observed = Arc::new(Mutex::new((0.0f64, 0usize)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            move |atoms: Res<Atom>, state: Res<ViscousDampingState>| {
                let nlocal = atoms.nlocal() as usize;
                if nlocal > 0 {
                    *sink.lock().unwrap() = (atoms.vel[0][0] as f64, state.last_damped);
                }
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        let (v_final, last_damped) = *observed.lock().unwrap();
        // Analytic exponential decay: exp(-2e4 * 100 * 1e-6) = exp(-2.0) ~= 0.135335.
        let v_analytic = (-2.0f64).exp();
        assert_eq!(last_damped, 8, "2x2x2 lattice should damp all 8 local points");
        assert!(
            (v_final - v_analytic).abs() / v_analytic < 1.0e-2,
            "rigid-body velocity should match exp(-gamma*t): got {v_final}, expected {v_analytic}"
        );
    }

    #[test]
    fn viscous_damping_plugin_disabled_leaves_velocity_unchanged() {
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
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.002, 0.002, 0.002]
spacing = 0.001

[run]
steps = 10
dt = 1.0e-6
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
            .add_plugins(ViscousDampingPlugin::new(
                ViscousDampingConfig::new(5.0e4).with_enabled(false),
            ));
        app.validate_capability_contracts();

        let init_done = Arc::new(Mutex::new(false));
        let init_flag = Arc::clone(&init_done);
        app.add_update_system(
            move |mut atoms: ResMut<Atom>| {
                let mut done = init_flag.lock().unwrap();
                if *done {
                    return;
                }
                *done = true;
                for i in 0..atoms.len() {
                    atoms.vel[i] = [1.0, 0.0, 0.0];
                }
            },
            ParticleSimScheduleSet::Neighbor,
        );

        let observed = Arc::new(Mutex::new((0.0f64, 999usize)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            move |atoms: Res<Atom>, state: Res<ViscousDampingState>| {
                if atoms.nlocal() > 0 {
                    *sink.lock().unwrap() = (atoms.vel[0][0] as f64, state.last_damped);
                }
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        let (v_final, last_damped) = *observed.lock().unwrap();
        assert_eq!(last_damped, 0);
        assert!(
            (v_final - 1.0).abs() < 1.0e-12,
            "disabled damping must preserve rigid-body velocity, got {v_final}"
        );
    }
}
