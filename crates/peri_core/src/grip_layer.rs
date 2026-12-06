//! Clamped nonlocal grip-layer boundary condition plugin and allocation-free
//! SoA helpers.
//!
//! In displacement-controlled peridynamic simulations (for example mode-I
//! fracture of a pre-stretched specimen), finite-thickness grip layers at the
//! low and high ends of a coordinate axis are held stationary at their
//! prescribed positions while the interior evolves freely. Unlike
//! [`AxialCollarPlugin`](crate::axial_collar::AxialCollarPlugin) — which
//! prescribes a single axial component and leaves transverse degrees of
//! freedom free — [`GripLayerPlugin`] clamps all three Cartesian components of
//! force and velocity to zero on every local point inside either grip layer:
//!
//! ```text
//! ref_pos[i][axis] < min + thickness  ||  ref_pos[i][axis] > max - thickness
//!     ==>  force[i] = [0, 0, 0],  vel[i] = [0, 0, 0]
//! ```
//!
//! # Layout and future GPU path
//!
//! [`clamp_grip_layers_soa`] operates directly on contiguous SoA slices
//! (`&mut [[Real; 3]]`, `&[[f64; 3]]`) with zero heap allocations and no `f64`
//! atomics, so each point update is independent and directly portable to a
//! device kernel.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::PeriAtom;
use serde::Deserialize;
use soil_core::{Atom, AtomDataRegistry, ParticleSimScheduleSet, Real};

/// Schedule label for [`hold_grip_layers_system`].
///
/// Systems in [`ParticleSimScheduleSet::PostForce`] that want to run before or
/// after grip clamping can order themselves relative to this label.
pub const GRIP_LAYER_APPLY_LABEL: &str = "peri_grip_layer_apply";

fn default_enabled() -> bool {
    true
}

/// Configuration for clamped low- and high-end grip layers along one axis.
///
/// Any local point whose reference coordinate along `axis` satisfies
/// `r0 < min + thickness` (low grip) or `r0 > max - thickness` (high grip) has
/// its force and velocity zeroed in [`ParticleSimScheduleSet::PostForce`]
/// whenever `enabled` is `true` and `thickness > 0.0`.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct GripLayerConfig {
    /// Coordinate axis normal to the grip layers (`0` = x, `1` = y, `2` = z).
    #[serde(default)]
    pub axis: usize,
    /// Reference-configuration lower coordinate along `axis` [m].
    pub min: f64,
    /// Reference-configuration upper coordinate along `axis` [m].
    pub max: f64,
    /// Grip-layer thickness at each end [m] (must be `>= 0.0`).
    pub thickness: f64,
    /// Whether grip clamping is active (defaults to `true`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl Default for GripLayerConfig {
    fn default() -> Self {
        Self {
            axis: 1,
            min: 0.0,
            max: 1.0,
            thickness: 0.0,
            enabled: true,
        }
    }
}

impl GripLayerConfig {
    /// Creates an enabled grip-layer configuration along `axis` (`0` = x,
    /// `1` = y, `2` = z).
    pub fn new(axis: usize, min: f64, max: f64, thickness: f64) -> Self {
        Self {
            axis,
            min,
            max,
            thickness,
            enabled: true,
        }
    }

    /// Convenience constructor for grip layers along the `x` axis (`axis = 0`).
    pub fn new_x(min: f64, max: f64, thickness: f64) -> Self {
        Self::new(0, min, max, thickness)
    }

    /// Convenience constructor for grip layers along the `y` axis (`axis = 1`).
    pub fn new_y(min: f64, max: f64, thickness: f64) -> Self {
        Self::new(1, min, max, thickness)
    }

    /// Convenience constructor for grip layers along the `z` axis (`axis = 2`).
    pub fn new_z(min: f64, max: f64, thickness: f64) -> Self {
        Self::new(2, min, max, thickness)
    }

    /// Builder helper to select the coordinate axis (`0` = x, `1` = y, `2` = z).
    pub fn with_axis(mut self, axis: usize) -> Self {
        self.axis = axis;
        self
    }

    /// Builder helper to enable or disable clamping (for example, to leave
    /// boundaries unconstrained in a free-expansion verification case).
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Upper bound `min + thickness` of the low-end grip layer.
    #[inline]
    pub fn low_bound(&self) -> f64 {
        self.min + self.thickness
    }

    /// Lower bound `max - thickness` of the high-end grip layer.
    #[inline]
    pub fn high_bound(&self) -> f64 {
        self.max - self.thickness
    }

    /// Returns `true` if `coord` lies strictly inside the low-end grip layer.
    #[inline]
    pub fn is_low_grip(&self, coord: f64) -> bool {
        coord < self.min + self.thickness
    }

    /// Returns `true` if `coord` lies strictly inside the high-end grip layer.
    #[inline]
    pub fn is_high_grip(&self, coord: f64) -> bool {
        coord > self.max - self.thickness
    }

    /// Returns `true` if `coord` lies inside either grip layer.
    #[inline]
    pub fn is_in_grip(&self, coord: f64) -> bool {
        self.is_low_grip(coord) || self.is_high_grip(coord)
    }

    /// Validates configuration invariants.
    ///
    /// # Panics
    ///
    /// Panics if `axis >= 3`, `max <= min`, or `thickness < 0.0` (or non-finite).
    pub fn validate(&self) {
        assert!(
            self.axis < 3,
            "GripLayerConfig: axis must be 0, 1, or 2 (got {})",
            self.axis
        );
        assert!(
            self.min.is_finite() && self.max.is_finite() && self.max > self.min,
            "GripLayerConfig: max ({}) must be finite and exceed min ({})",
            self.max,
            self.min
        );
        assert!(
            self.thickness.is_finite() && self.thickness >= 0.0,
            "GripLayerConfig: thickness must be finite and >= 0 (got {})",
            self.thickness
        );
    }
}

/// Runtime diagnostic state for [`GripLayerPlugin`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GripLayerState {
    /// Number of local points clamped on the most recent pass.
    pub last_clamped: usize,
}

/// Zeroes all three components of `force[i]` and `vel[i]` for every local
/// point `i < nlocal` whose reference coordinate `ref_pos[i][cfg.axis]` falls
/// strictly inside either grip layer (`< min + thickness` or `> max - thickness`).
///
/// Returns the number of local points clamped. When `!cfg.enabled` or
/// `cfg.thickness <= 0.0`, no points are modified and `0` is returned.
///
/// # Panics
///
/// Panics if `cfg.axis >= 3` or any slice is shorter than `nlocal`.
#[inline]
pub fn clamp_grip_layers_soa(
    force: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    cfg: &GripLayerConfig,
) -> usize {
    assert!(cfg.axis < 3, "clamp_grip_layers_soa: axis out of range");
    assert!(
        force.len() >= nlocal && vel.len() >= nlocal && ref_pos.len() >= nlocal,
        "clamp_grip_layers_soa: slice length shorter than nlocal ({nlocal})"
    );
    if !cfg.enabled || cfg.thickness <= 0.0 {
        return 0;
    }
    let a = cfg.axis;
    let low_bound = cfg.low_bound();
    let high_bound = cfg.high_bound();
    let mut clamped = 0usize;
    for i in 0..nlocal {
        let r0 = ref_pos[i][a];
        if r0 < low_bound || r0 > high_bound {
            force[i] = [0.0; 3];
            vel[i] = [0.0; 3];
            clamped += 1;
        }
    }
    clamped
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostForce`] that
/// clamps force and velocity on all local points inside the configured grip
/// layers.
pub fn hold_grip_layers_system(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<GripLayerConfig>,
    mut state: ResMut<GripLayerState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !cfg.enabled {
        state.last_clamped = 0;
        return;
    }
    let pd = registry.expect::<PeriAtom>("hold_grip_layers_system");
    let atoms_ref = &mut *atoms;
    state.last_clamped = clamp_grip_layers_soa(
        atoms_ref.force.iter_mut().into_slice(),
        atoms_ref.vel.iter_mut().into_slice(),
        &pd.ref_pos,
        nlocal,
        &cfg,
    );
}

/// Plugin that registers clamped grip-layer boundary conditions
/// ([`hold_grip_layers_system`]) in [`ParticleSimScheduleSet::PostForce`].
///
/// Construct with [`GripLayerPlugin::new`] to supply a [`GripLayerConfig`]
/// directly, or [`GripLayerPlugin::from_resource`] if the caller has already
/// inserted [`GripLayerConfig`] into the [`App`].
#[derive(Clone, Copy, Debug)]
pub struct GripLayerPlugin {
    config: Option<GripLayerConfig>,
}

impl GripLayerPlugin {
    /// Creates a plugin that validates and inserts `config` as a resource.
    pub fn new(config: GripLayerConfig) -> Self {
        config.validate();
        Self {
            config: Some(config),
        }
    }

    /// Creates a plugin that reads a [`GripLayerConfig`] resource inserted by
    /// the caller.
    pub fn from_resource() -> Self {
        Self { config: None }
    }
}

impl Plugin for GripLayerPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["peri_grip_layer"]
    }

    fn build(&self, app: &mut App) {
        if let Some(cfg) = self.config {
            cfg.validate();
            app.add_resource(cfg);
        } else if let Some(cfg) = app.get_resource_ref::<GripLayerConfig>() {
            cfg.validate();
        }
        if app.get_resource_ref::<GripLayerState>().is_none() {
            app.add_resource(GripLayerState::default());
        }
        app.add_update_system(
            hold_grip_layers_system.label(GRIP_LAYER_APPLY_LABEL),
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
    fn clamp_grip_layers_zeroes_only_grips_and_ignores_ghosts() {
        let cfg = GripLayerConfig::new_y(0.0, 10.0, 2.0);
        // Low grip: y < 2.0; high grip: y > 8.0.
        let ref_pos = vec![
            [0.0, 0.5, 0.0], // low grip -> clamped
            [0.0, 2.0, 0.0], // exact low boundary -> interior (strict <)
            [0.0, 5.0, 0.0], // interior -> untouched
            [0.0, 8.0, 0.0], // exact high boundary -> interior (strict >)
            [0.0, 9.5, 0.0], // high grip -> clamped
            [0.0, 0.1, 0.0], // ghost (index >= nlocal) -> untouched
        ];
        let mut force: Vec<[Real; 3]> = vec![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
            [16.0, 17.0, 18.0],
        ];
        let mut vel: Vec<[Real; 3]> = vec![
            [-1.0, -2.0, -3.0],
            [-4.0, -5.0, -6.0],
            [-7.0, -8.0, -9.0],
            [-10.0, -11.0, -12.0],
            [-13.0, -14.0, -15.0],
            [-16.0, -17.0, -18.0],
        ];

        let clamped = clamp_grip_layers_soa(&mut force, &mut vel, &ref_pos, 5, &cfg);
        assert_eq!(clamped, 2);

        assert_eq!(force[0], [0.0; 3]);
        assert_eq!(vel[0], [0.0; 3]);

        assert_eq!(force[1], [4.0, 5.0, 6.0]);
        assert_eq!(vel[1], [-4.0, -5.0, -6.0]);
        assert_eq!(force[2], [7.0, 8.0, 9.0]);
        assert_eq!(vel[2], [-7.0, -8.0, -9.0]);
        assert_eq!(force[3], [10.0, 11.0, 12.0]);
        assert_eq!(vel[3], [-10.0, -11.0, -12.0]);

        assert_eq!(force[4], [0.0; 3]);
        assert_eq!(vel[4], [0.0; 3]);

        assert_eq!(force[5], [16.0, 17.0, 18.0], "ghost rows must not be touched");
        assert_eq!(vel[5], [-16.0, -17.0, -18.0], "ghost rows must not be touched");
    }

    #[test]
    fn clamp_grip_layers_supports_x_y_and_z_axes() {
        let ref_pos = vec![
            [0.5, 5.0, 5.0], // x low grip
            [5.0, 9.5, 5.0], // y high grip
            [5.0, 5.0, 0.5], // z low grip
        ];
        for (axis, expected_idx) in [(0usize, 0usize), (1, 1), (2, 2)] {
            let cfg = GripLayerConfig::new(axis, 0.0, 10.0, 1.0);
            let mut force: Vec<[Real; 3]> = vec![[1.0; 3]; 3];
            let mut vel: Vec<[Real; 3]> = vec![[2.0; 3]; 3];
            let clamped = clamp_grip_layers_soa(&mut force, &mut vel, &ref_pos, 3, &cfg);
            assert_eq!(clamped, 1, "axis {axis} should clamp exactly one point");
            for i in 0..3 {
                if i == expected_idx {
                    assert_eq!(force[i], [0.0; 3]);
                    assert_eq!(vel[i], [0.0; 3]);
                } else {
                    assert_eq!(force[i], [1.0; 3]);
                    assert_eq!(vel[i], [2.0; 3]);
                }
            }
        }
    }

    #[test]
    fn clamp_grip_layers_respects_enabled_zero_thickness_and_empty_slices() {
        let ref_pos = vec![[0.0, 0.1, 0.0], [0.0, 9.9, 0.0]];
        let mut force: Vec<[Real; 3]> = vec![[3.0; 3]; 2];
        let mut vel: Vec<[Real; 3]> = vec![[4.0; 3]; 2];

        let disabled = GripLayerConfig::new_y(0.0, 10.0, 2.0).with_enabled(false);
        assert_eq!(
            clamp_grip_layers_soa(&mut force, &mut vel, &ref_pos, 2, &disabled),
            0
        );
        assert_eq!(force, vec![[3.0; 3]; 2]);
        assert_eq!(vel, vec![[4.0; 3]; 2]);

        let zero_thick = GripLayerConfig::new_y(0.0, 10.0, 0.0);
        assert_eq!(
            clamp_grip_layers_soa(&mut force, &mut vel, &ref_pos, 2, &zero_thick),
            0
        );
        assert_eq!(force, vec![[3.0; 3]; 2]);

        let enabled = GripLayerConfig::new_y(0.0, 10.0, 2.0);
        assert_eq!(clamp_grip_layers_soa(&mut [], &mut [], &[], 0, &enabled), 0);
    }

    #[test]
    fn grip_layer_plugin_wires_and_clamps_grips_in_app() {
        let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.003
x_high = 0.008
y_low = -0.003
y_high = 0.011
z_low = -0.003
z_high = 0.008
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1500.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.004, 0.008, 0.004]
spacing = 0.001

[run]
steps = 3
dt = 1.0e-7
"#;

        let cfg = GripLayerConfig::new_y(0.0, 0.008, 0.002);
        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(BondBasedDefaultPlugins)
            .add_plugins(SyncTimestepPlugin)
            .add_plugins(GripLayerPlugin::new(cfg));
        app.validate_capability_contracts();

        // Impose an initial non-uniform y-stretch on step 0 so forces are non-zero.
        let stretched = Arc::new(Mutex::new(false));
        let stretched_flag = Arc::clone(&stretched);
        app.add_update_system(
            (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                let mut done = stretched_flag.lock().unwrap();
                if *done {
                    return;
                }
                *done = true;
                let pd = registry.expect::<PeriAtom>("test_stretch");
                for i in 0..atoms.len() {
                    let y0 = pd.ref_pos[i][1];
                    atoms.pos[i][1] = (y0 + 1.0e-3 * y0) as Real;
                    atoms.vel[i] = [0.0; 3];
                }
            })
            .after("peri_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );

        let observed = Arc::new(Mutex::new((0usize, 0.0f64, 0.0f64)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            (move |atoms: Res<Atom>,
                   registry: Res<AtomDataRegistry>,
                   grip_cfg: Res<GripLayerConfig>,
                   grip_state: Res<GripLayerState>| {
                let pd = registry.expect::<PeriAtom>("test_obs");
                let nlocal = atoms.nlocal() as usize;
                let mut max_grip_v = 0.0f64;
                let mut max_grip_f = 0.0f64;
                for i in 0..nlocal {
                    if grip_cfg.is_in_grip(pd.ref_pos[i][1]) {
                        let v = atoms.vel[i];
                        let f = atoms.force[i];
                        max_grip_v = max_grip_v
                            .max(v[0].abs() as f64)
                            .max(v[1].abs() as f64)
                            .max(v[2].abs() as f64);
                        max_grip_f = max_grip_f
                            .max(f[0].abs() as f64)
                            .max(f[1].abs() as f64)
                            .max(f[2].abs() as f64);
                    }
                }
                *sink.lock().unwrap() = (grip_state.last_clamped, max_grip_v, max_grip_f);
            })
            .after(GRIP_LAYER_APPLY_LABEL),
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let (last_clamped, max_grip_v, max_grip_f) = *observed.lock().unwrap();
        assert!(last_clamped > 0, "grip layers should clamp boundary points");
        assert_eq!(max_grip_v, 0.0, "clamped grip velocities must be zero");
        assert_eq!(max_grip_f, 0.0, "clamped grip forces must be zero");
    }
}
