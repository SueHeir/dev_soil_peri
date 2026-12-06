//! Nonlocal axial Dirichlet end-collar boundary condition and reaction readout.
//!
//! In peridynamics, Dirichlet boundary conditions must be imposed on a finite
//! volume layer ("collar") of thickness at least the horizon `δ` rather than on
//! a zero-measure surface. This module provides:
//!
//! - [`AxialCollarConfig`] — geometry, axis (`0` = x, `1` = y, `2` = z),
//!   applied engineering strain `ε`, collar thickness, and optional linear
//!   initial-field flag.
//! - [`AxialCollarState`] — activation flag and end-collar axial reaction
//!   readout (`reaction_low`, `reaction_high`).
//! - Allocation-free SoA helpers ([`apply_axial_collar_bc`],
//!   [`collect_axial_collar_reactions`], [`init_axial_displacement`],
//!   [`free_point_max_force`], [`family_is_ready`]) that operate directly on
//!   contiguous position/velocity/force slices.
//! - [`AxialCollarPlugin`] — schedules collar kinematics in
//!   [`ParticleSimScheduleSet::PostInitialIntegration`] and reaction readout /
//!   axial force zeroing in [`ParticleSimScheduleSet::PostForce`].
//!
//! Only the selected axial component is constrained in the collars; transverse
//! degrees of freedom remain completely free everywhere, including inside the
//! collars, so lateral contraction and off-axis shear evolve unconstrained.
//!
//! # Family-readiness guard
//!
//! Collar displacements must not perturb the reference configuration before the
//! peridynamic family is constructed in `ParticleSimScheduleSet::Neighbor`.
//! [`apply_axial_collars_system`] therefore waits until at least one local
//! point has a populated initial bond count (`PeriAtom::n0 > 0`) before
//! activating the collars and setting [`AxialCollarState::active`] to `true`.

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::PeriAtom;
use serde::Deserialize;
use soil_core::{Atom, AtomDataRegistry, ParticleSimScheduleSet, Real};

/// Schedule label for [`apply_axial_collars_system`].
pub const AXIAL_COLLAR_APPLY_LABEL: &str = "peri_axial_collar_apply";

/// Schedule label for [`axial_collar_reactions_system`].
pub const AXIAL_COLLAR_REACTIONS_LABEL: &str = "peri_axial_collar_reactions";

/// Configuration for nonlocal axial Dirichlet end collars.
///
/// Prescribes `u_a = strain * (x_a - x_c)` (with `x_c = 0.5 * (min + max)`) on
/// points whose reference coordinate along `axis` satisfies
/// `x_a < min + collar` (low collar) or `x_a > max - collar` (high collar).
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct AxialCollarConfig {
    /// Coordinate axis along which the collars act (`0` = x, `1` = y, `2` = z).
    #[serde(default)]
    pub axis: usize,
    /// Reference-configuration lower coordinate along `axis` [m].
    pub min: f64,
    /// Reference-configuration upper coordinate along `axis` [m].
    pub max: f64,
    /// Applied uniform axial engineering strain `ε` (dimensionless).
    pub strain: f64,
    /// Collar thickness at each end [m]. Must be `> 0` (typically `≥ δ`).
    pub collar: f64,
    /// If `true`, initialize every local point's axial displacement linearly
    /// (`u_a = strain * (x_a - x_c)`, `v = 0`) on the first step after the
    /// reference family is built. Defaults to `false`.
    #[serde(default)]
    pub init_linear_field: bool,
}

impl Default for AxialCollarConfig {
    fn default() -> Self {
        Self {
            axis: 0,
            min: 0.0,
            max: 1.0,
            strain: 1.0e-4,
            collar: 0.0,
            init_linear_field: false,
        }
    }
}

impl AxialCollarConfig {
    /// Convenience constructor for collars along the `x` axis (`axis = 0`).
    pub fn new_x(min: f64, max: f64, strain: f64, collar: f64) -> Self {
        Self {
            axis: 0,
            min,
            max,
            strain,
            collar,
            init_linear_field: false,
        }
    }

    /// Builder helper to select the coordinate axis (`0` = x, `1` = y, `2` = z).
    pub fn with_axis(mut self, axis: usize) -> Self {
        self.axis = axis;
        self
    }

    /// Builder helper to enable or disable linear axial initialization on the
    /// first active step.
    pub fn with_init_linear_field(mut self, init_linear_field: bool) -> Self {
        self.init_linear_field = init_linear_field;
        self
    }

    /// Midpoint `x_c = 0.5 * (min + max)` along `axis`.
    #[inline]
    pub fn center(&self) -> f64 {
        0.5 * (self.min + self.max)
    }

    /// Upper bound `min + collar` of the low-end collar.
    #[inline]
    pub fn low_bound(&self) -> f64 {
        self.min + self.collar
    }

    /// Lower bound `max - collar` of the high-end collar.
    #[inline]
    pub fn high_bound(&self) -> f64 {
        self.max - self.collar
    }

    /// Returns `true` if `coord` lies strictly inside the low-end collar.
    #[inline]
    pub fn is_low_collar(&self, coord: f64) -> bool {
        coord < self.min + self.collar
    }

    /// Returns `true` if `coord` lies strictly inside the high-end collar.
    #[inline]
    pub fn is_high_collar(&self, coord: f64) -> bool {
        coord > self.max - self.collar
    }

    /// Returns `true` if `coord` lies inside either end collar.
    #[inline]
    pub fn is_in_collar(&self, coord: f64) -> bool {
        self.is_low_collar(coord) || self.is_high_collar(coord)
    }

    /// Validates configuration invariants.
    ///
    /// # Panics
    ///
    /// Panics if `axis >= 3`, `max <= min`, or `collar <= 0.0`.
    pub fn validate(&self) {
        assert!(
            self.axis < 3,
            "AxialCollarConfig: axis must be 0, 1, or 2 (got {})",
            self.axis
        );
        assert!(
            self.max > self.min,
            "AxialCollarConfig: max ({}) must exceed min ({})",
            self.max,
            self.min
        );
        assert!(
            self.collar > 0.0,
            "AxialCollarConfig: collar thickness must be > 0 (got {})",
            self.collar
        );
    }
}

/// Runtime state and reaction readout for [`AxialCollarPlugin`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AxialCollarState {
    /// `true` once the reference family has been constructed and the collars
    /// have been applied at least once.
    pub active: bool,
    /// Rank-local sum of axial forces carried by the low-end collar on the most
    /// recent force evaluation [N].
    pub reaction_low: f64,
    /// Rank-local sum of axial forces carried by the high-end collar on the
    /// most recent force evaluation [N].
    pub reaction_high: f64,
}

impl AxialCollarState {
    /// Relative axial reaction imbalance `|R_low + R_high| / |R_low|`, or `NaN`
    /// if `reaction_low == 0.0`.
    #[inline]
    pub fn reaction_balance_rel(&self) -> f64 {
        let denom = self.reaction_low.abs();
        if denom > 0.0 {
            (self.reaction_low + self.reaction_high).abs() / denom
        } else {
            f64::NAN
        }
    }

    /// Apparent axial modulus `(E_low, E_high)` inferred from each collar's
    /// reaction force divided by `area * |strain|`.
    #[inline]
    pub fn apparent_moduli(&self, area: f64, strain: f64) -> (f64, f64) {
        let denom = area * strain.abs();
        if denom > 0.0 {
            (
                self.reaction_low.abs() / denom,
                self.reaction_high.abs() / denom,
            )
        } else {
            (f64::NAN, f64::NAN)
        }
    }
}

/// Returns `true` once at least one local point has a non-empty reference
/// peridynamic family (`PeriAtom::n0[i] > 0.0`).
#[inline]
pub fn family_is_ready(n0: &[f64], nlocal: usize) -> bool {
    n0.iter().take(nlocal).any(|&n| n > 0.0)
}

/// Initializes every local point `i < nlocal` with the linear axial
/// displacement `u_a = strain * (x_a - x_c)` and zero velocity.
///
/// # Panics
///
/// Panics if `cfg.axis >= 3` or any slice is shorter than `nlocal`.
#[inline]
pub fn init_axial_displacement(
    pos: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    cfg: &AxialCollarConfig,
) {
    assert!(cfg.axis < 3, "init_axial_displacement: axis out of range");
    assert!(
        pos.len() >= nlocal && vel.len() >= nlocal && ref_pos.len() >= nlocal,
        "init_axial_displacement: slice length shorter than nlocal ({nlocal})"
    );
    let a = cfg.axis;
    let xc = cfg.center();
    for i in 0..nlocal {
        let x0 = ref_pos[i][a];
        pos[i][a] = (x0 + cfg.strain * (x0 - xc)) as Real;
        vel[i] = [0.0; 3];
    }
}

/// Prescribes the axial displacement `u_a = strain * (x_a - x_c)` and zeroes
/// the axial velocity on all local points inside either end collar.
///
/// Transverse position and velocity components are left untouched everywhere.
/// Returns `(n_low, n_high)` — the number of local points constrained in the
/// low and high collars, respectively.
///
/// # Panics
///
/// Panics if `cfg.axis >= 3` or any slice is shorter than `nlocal`.
#[inline]
pub fn apply_axial_collar_bc(
    pos: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    cfg: &AxialCollarConfig,
) -> (usize, usize) {
    assert!(cfg.axis < 3, "apply_axial_collar_bc: axis out of range");
    assert!(
        pos.len() >= nlocal && vel.len() >= nlocal && ref_pos.len() >= nlocal,
        "apply_axial_collar_bc: slice length shorter than nlocal ({nlocal})"
    );
    let a = cfg.axis;
    let xc = cfg.center();
    let low_bound = cfg.low_bound();
    let high_bound = cfg.high_bound();
    let mut n_low = 0usize;
    let mut n_high = 0usize;
    for i in 0..nlocal {
        let x0 = ref_pos[i][a];
        if x0 < low_bound {
            pos[i][a] = (x0 + cfg.strain * (x0 - xc)) as Real;
            vel[i][a] = 0.0;
            n_low += 1;
        } else if x0 > high_bound {
            pos[i][a] = (x0 + cfg.strain * (x0 - xc)) as Real;
            vel[i][a] = 0.0;
            n_high += 1;
        }
    }
    (n_low, n_high)
}

/// Sums the axial force on the low and high end collars, then zeroes the axial
/// force and axial velocity on collar points so the prescribed displacement
/// remains exact through the velocity-Verlet final kick.
///
/// Returns `(reaction_low, reaction_high)` in newtons (rank-local sums).
///
/// # Panics
///
/// Panics if `cfg.axis >= 3` or any slice is shorter than `nlocal`.
#[inline]
pub fn collect_axial_collar_reactions(
    force: &mut [[Real; 3]],
    vel: &mut [[Real; 3]],
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    cfg: &AxialCollarConfig,
) -> (f64, f64) {
    assert!(
        cfg.axis < 3,
        "collect_axial_collar_reactions: axis out of range"
    );
    assert!(
        force.len() >= nlocal && vel.len() >= nlocal && ref_pos.len() >= nlocal,
        "collect_axial_collar_reactions: slice length shorter than nlocal ({nlocal})"
    );
    let a = cfg.axis;
    let low_bound = cfg.low_bound();
    let high_bound = cfg.high_bound();
    let mut low = 0.0f64;
    let mut high = 0.0f64;
    for i in 0..nlocal {
        let x0 = ref_pos[i][a];
        if x0 < low_bound {
            low += force[i][a] as f64;
            force[i][a] = 0.0;
            vel[i][a] = 0.0;
        } else if x0 > high_bound {
            high += force[i][a] as f64;
            force[i][a] = 0.0;
            vel[i][a] = 0.0;
        }
    }
    (low, high)
}

/// Computes the maximum Euclidean force magnitude `max |F_i|` over all free
/// (non-collar) local points `i < nlocal`.
///
/// Useful as a static-equilibrium residual diagnostic alongside quenched
/// dynamics.
///
/// # Panics
///
/// Panics if `cfg.axis >= 3` or any slice is shorter than `nlocal`.
#[inline]
pub fn free_point_max_force(
    force: &[[Real; 3]],
    ref_pos: &[[f64; 3]],
    nlocal: usize,
    cfg: &AxialCollarConfig,
) -> f64 {
    assert!(cfg.axis < 3, "free_point_max_force: axis out of range");
    assert!(
        force.len() >= nlocal && ref_pos.len() >= nlocal,
        "free_point_max_force: slice length shorter than nlocal ({nlocal})"
    );
    let a = cfg.axis;
    let low_bound = cfg.low_bound();
    let high_bound = cfg.high_bound();
    let mut resid = 0.0f64;
    for i in 0..nlocal {
        let x0 = ref_pos[i][a];
        if x0 < low_bound || x0 > high_bound {
            continue;
        }
        let f = force[i];
        let fm = ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64).sqrt();
        resid = resid.max(fm);
    }
    resid
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostInitialIntegration`]
/// that prescribes the axial Dirichlet displacement on both end collars once
/// the peridynamic reference family has been built.
pub fn apply_axial_collars_system(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<AxialCollarConfig>,
    mut state: ResMut<AxialCollarState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_axial_collars_system");
    if !state.active && !family_is_ready(&pd.n0, nlocal) {
        return;
    }

    let atoms_ref = &mut *atoms;
    let pos = atoms_ref.pos.iter_mut().into_slice();
    let vel = atoms_ref.vel.iter_mut().into_slice();
    if !state.active {
        if cfg.init_linear_field {
            init_axial_displacement(pos, vel, &pd.ref_pos, nlocal, &cfg);
        }
        state.active = true;
    }

    let _ = apply_axial_collar_bc(pos, vel, &pd.ref_pos, nlocal, &cfg);
}

/// Update system scheduled in [`ParticleSimScheduleSet::PostForce`] that
/// records the axial reaction forces carried by the low and high collars and
/// zeroes the axial force and velocity on collar points.
pub fn axial_collar_reactions_system(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<AxialCollarConfig>,
    mut state: ResMut<AxialCollarState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !state.active {
        return;
    }
    let pd = registry.expect::<PeriAtom>("axial_collar_reactions_system");
    let atoms_ref = &mut *atoms;
    let (low, high) = collect_axial_collar_reactions(
        atoms_ref.force.iter_mut().into_slice(),
        atoms_ref.vel.iter_mut().into_slice(),
        &pd.ref_pos,
        nlocal,
        &cfg,
    );
    state.reaction_low = low;
    state.reaction_high = high;
}

/// Plugin that registers nonlocal axial Dirichlet end collars and reaction
/// readout.
///
/// Construct with [`AxialCollarPlugin::new`] to supply an [`AxialCollarConfig`]
/// directly, or [`AxialCollarPlugin::from_resource`] if the caller has already
/// inserted [`AxialCollarConfig`] into the [`App`] (for example via
/// `Config::load`).
#[derive(Clone, Copy, Debug)]
pub struct AxialCollarPlugin {
    config: Option<AxialCollarConfig>,
}

impl AxialCollarPlugin {
    /// Creates a plugin that validates and inserts `config` as a resource.
    pub fn new(config: AxialCollarConfig) -> Self {
        config.validate();
        Self {
            config: Some(config),
        }
    }

    /// Creates a plugin that reads an [`AxialCollarConfig`] resource inserted
    /// by the caller.
    pub fn from_resource() -> Self {
        Self { config: None }
    }
}

impl Plugin for AxialCollarPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["peri_axial_collar"]
    }

    fn build(&self, app: &mut App) {
        if let Some(cfg) = self.config {
            cfg.validate();
            app.add_resource(cfg);
        } else if let Some(cfg) = app.get_resource_ref::<AxialCollarConfig>() {
            cfg.validate();
        }
        if app.get_resource_ref::<AxialCollarState>().is_none() {
            app.add_resource(AxialCollarState::default());
        }
        app.add_update_system(
            apply_axial_collars_system.label(AXIAL_COLLAR_APPLY_LABEL),
            ParticleSimScheduleSet::PostInitialIntegration,
        );
        app.add_update_system(
            axial_collar_reactions_system.label(AXIAL_COLLAR_REACTIONS_LABEL),
            ParticleSimScheduleSet::PostForce,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_collar_bc_constrains_only_axial_component_and_collars() {
        let cfg = AxialCollarConfig::new_x(0.0, 10.0, 0.01, 2.0);
        // xc = 5.0; low collar: x < 2.0, high collar: x > 8.0
        let ref_pos = vec![
            [1.0, 2.0, 3.0],  // low collar -> ux = 0.01 * (1 - 5) = -0.04
            [5.0, 2.0, 3.0],  // interior   -> untouched
            [9.0, 2.0, 3.0],  // high collar -> ux = 0.01 * (9 - 5) = +0.04
            [0.5, 1.0, 1.0],  // ghost (index >= nlocal) -> untouched
        ];
        let mut pos: Vec<[Real; 3]> = vec![
            [1.5, 2.5, 3.5],
            [5.5, 2.5, 3.5],
            [9.5, 2.5, 3.5],
            [0.5, 1.0, 1.0],
        ];
        let mut vel: Vec<[Real; 3]> = vec![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [9.0, 9.0, 9.0],
        ];

        let (n_low, n_high) = apply_axial_collar_bc(&mut pos, &mut vel, &ref_pos, 3, &cfg);
        assert_eq!((n_low, n_high), (1, 1));

        // Low collar: x prescribed, y/z and transverse vel preserved, vx zeroed.
        assert!((pos[0][0] as f64 - 0.96).abs() < 1e-14);
        assert_eq!(pos[0][1], 2.5);
        assert_eq!(pos[0][2], 3.5);
        assert_eq!(vel[0], [0.0, 2.0, 3.0]);

        // Interior: completely untouched.
        assert_eq!(pos[1], [5.5, 2.5, 3.5]);
        assert_eq!(vel[1], [4.0, 5.0, 6.0]);

        // High collar: x prescribed, y/z and transverse vel preserved, vx zeroed.
        assert!((pos[2][0] as f64 - 9.04).abs() < 1e-14);
        assert_eq!(pos[2][1], 2.5);
        assert_eq!(pos[2][2], 3.5);
        assert_eq!(vel[2], [0.0, 8.0, 9.0]);

        // Ghost: untouched.
        assert_eq!(pos[3], [0.5, 1.0, 1.0]);
        assert_eq!(vel[3], [9.0, 9.0, 9.0]);
    }

    #[test]
    fn collect_reactions_sums_collars_and_zeroes_axial_force_and_velocity() {
        let cfg = AxialCollarConfig::new_x(0.0, 10.0, 0.01, 2.0);
        let ref_pos = vec![
            [0.5, 0.0, 0.0], // low
            [1.5, 0.0, 0.0], // low
            [5.0, 0.0, 0.0], // free
            [8.5, 0.0, 0.0], // high
            [9.5, 0.0, 0.0], // high
            [0.1, 0.0, 0.0], // ghost -> ignored
        ];
        let mut force: Vec<[Real; 3]> = vec![
            [-10.0, 1.0, 2.0],
            [-15.0, 3.0, 4.0],
            [0.5, -0.5, 0.0],
            [12.0, -1.0, -2.0],
            [13.0, -3.0, -4.0],
            [-999.0, 0.0, 0.0],
        ];
        let mut vel: Vec<[Real; 3]> = vec![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [9.0, 9.0, 9.0],
        ];

        let (r_low, r_high) = collect_axial_collar_reactions(&mut force, &mut vel, &ref_pos, 5, &cfg);
        assert!((r_low - (-25.0)).abs() < 1e-14);
        assert!((r_high - 25.0).abs() < 1e-14);

        // Collar axial forces/velocities zeroed, transverse preserved.
        assert_eq!(force[0], [0.0, 1.0, 2.0]);
        assert_eq!(force[1], [0.0, 3.0, 4.0]);
        assert_eq!(vel[0], [0.0, 2.0, 3.0]);
        assert_eq!(vel[1], [0.0, 5.0, 6.0]);
        assert_eq!(force[3], [0.0, -1.0, -2.0]);
        assert_eq!(force[4], [0.0, -3.0, -4.0]);
        assert_eq!(vel[3], [0.0, 2.0, 3.0]);
        assert_eq!(vel[4], [0.0, 5.0, 6.0]);

        // Free point and ghost untouched.
        assert_eq!(force[2], [0.5, -0.5, 0.0]);
        assert_eq!(vel[2], [7.0, 8.0, 9.0]);
        assert_eq!(force[5], [-999.0, 0.0, 0.0]);
        assert_eq!(vel[5], [9.0, 9.0, 9.0]);

        // Residual on free points only.
        let resid = free_point_max_force(&force, &ref_pos, 5, &cfg);
        let expected = (0.5f64 * 0.5 + 0.5 * 0.5).sqrt();
        assert!((resid - expected).abs() < 1e-14);
    }

    #[test]
    fn non_x_axis_and_linear_init_work() {
        let cfg = AxialCollarConfig::new_x(0.0, 4.0, 0.05, 1.0)
            .with_axis(2)
            .with_init_linear_field(true);
        let ref_pos = vec![[1.0, 2.0, 0.5], [1.0, 2.0, 2.0], [1.0, 2.0, 3.5]];
        let mut pos: Vec<[Real; 3]> = vec![[1.0, 2.0, 0.5], [1.0, 2.0, 2.0], [1.0, 2.0, 3.5]];
        let mut vel: Vec<[Real; 3]> = vec![[1.0, 1.0, 1.0]; 3];

        init_axial_displacement(&mut pos, &mut vel, &ref_pos, 3, &cfg);
        // xc = 2.0 -> z = z0 + 0.05 * (z0 - 2.0)
        assert!((pos[0][2] as f64 - (0.5 - 0.075)).abs() < 1e-14);
        assert!((pos[1][2] as f64 - 2.0).abs() < 1e-14);
        assert!((pos[2][2] as f64 - (3.5 + 0.075)).abs() < 1e-14);
        assert_eq!(vel, vec![[0.0; 3]; 3]);
    }

    #[test]
    fn state_balance_and_apparent_moduli_helpers() {
        let state = AxialCollarState {
            active: true,
            reaction_low: -200.0,
            reaction_high: 199.0,
        };
        assert!((state.reaction_balance_rel() - 0.005).abs() < 1e-14);
        let (e_low, e_high) = state.apparent_moduli(0.01, 1.0e-3);
        assert!((e_low - 2.0e7).abs() < 1e-6);
        assert!((e_high - 1.99e7).abs() < 1e-6);
    }

    #[test]
    fn family_is_ready_checks_local_points_only() {
        assert!(!family_is_ready(&[0.0, 0.0, 5.0], 2));
        assert!(family_is_ready(&[0.0, 1.0, 0.0], 2));
        assert!(!family_is_ready(&[], 0));
    }
}
