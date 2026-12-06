//! GRASS plugin wiring for nonlocal peridynamic poroelasticity.
//!
//! Connects the pure constitutive and diffusion kernels in [`crate::darcy`],
//! [`crate::effective_stress`], and [`crate::permeability`] to SOIL's
//! [`AtomData`] columns and [`peri_state`] ordinary state-based mechanics:
//!
//! - [`PeriPoroAtom`] — per-point pore pressure `p`, specific storage `S`,
//!   micro-mobility `c`, pressure rate `dp/dt`, previous-step dilatation
//!   `prev_theta`, and Dirichlet mask `fixed_pressure`. `pore_pressure` and
//!   `mobility` are `#[forward]` so ghost partners carry them across MPI ranks.
//! - [`PoroConfig`] — `[peri_poro]` TOML configuration section.
//! - [`PeriPoroDataPlugin`] — registers [`PeriPoroAtom`], loads [`PoroConfig`],
//!   and initializes per-point poroelastic fields in [`ScheduleSetupSet::PostSetup`].
//! - [`PeriPoroPlugin`] — adds [`PeriPoroDataPlugin`] and schedules:
//!   1. [`poro_update_mobility`] in `PreForce` (after `peri_state_dilatation`
//!      and before `peri_state_ghost_sync`, so updated mobilities and pore
//!      pressures ride the existing mid-step ghost exchange);
//!   2. [`poro_effective_stress_force`] in `Force` (adds the Biot
//!      effective-stress pore-pressure force to `Atom::force`);
//!   3. [`poro_darcy_update`] in `PostForce` (explicit nonlocal Darcy pressure
//!      update with optional Biot dilatation-rate coupling).

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_derive::AtomData;

use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_state::{
    cell_spacing, tag_index_map, PeriStateAtom, StateConfig, TagIndex, BOND_INTACT,
};
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondStore, Config,
    ParticleSimScheduleSet, ScheduleSetupSet,
};

use crate::darcy::{self, Dim};
use crate::effective_stress;
use crate::permeability::PermeabilityLaw;

// ── Configuration ─────────────────────────────────────────────────────────────

fn default_biot_alpha() -> f64 {
    1.0
}

fn default_storage() -> f64 {
    1.0e-9
}

fn default_viscosity() -> f64 {
    1.0e-3
}

fn default_true() -> bool {
    true
}

/// The `[peri_poro]` configuration section.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct PoroConfig {
    /// Biot effective-stress coefficient `alpha` (dimensionless, typically in `[0, 1]`).
    #[serde(default = "default_biot_alpha")]
    pub biot_alpha: f64,
    /// Default per-point specific storage `S = 1 / M > 0` [1/Pa].
    #[serde(default = "default_storage")]
    pub storage: f64,
    /// Fluid dynamic viscosity `mu > 0` [Pa·s].
    #[serde(default = "default_viscosity")]
    pub viscosity: f64,
    /// Uniform initial pore pressure `p_0` [Pa].
    #[serde(default)]
    pub initial_pressure: f64,
    /// Spatial dimension used for Darcy micro-mobility kernel calibration.
    #[serde(default)]
    pub dim: Dim,
    /// Strain-dependent permeability law evaluated at each point's dilatation.
    #[serde(default)]
    pub permeability: PermeabilityLaw,
    /// Whether to include the `-alpha * d(theta)/dt` Biot dilatation-rate source
    /// in the nonlocal Darcy pressure update.
    #[serde(default = "default_true")]
    pub couple_dilatation_rate: bool,
    /// Whether to add the Biot effective-stress pore-pressure force to `Atom::force`.
    #[serde(default = "default_true")]
    pub apply_effective_stress: bool,
    /// Whether to advance `pore_pressure` via explicit nonlocal Darcy diffusion.
    #[serde(default = "default_true")]
    pub update_pressure: bool,
}

impl Default for PoroConfig {
    fn default() -> Self {
        Self {
            biot_alpha: default_biot_alpha(),
            storage: default_storage(),
            viscosity: default_viscosity(),
            initial_pressure: 0.0,
            dim: Dim::Three,
            permeability: PermeabilityLaw::default(),
            couple_dilatation_rate: true,
            apply_effective_stress: true,
            update_pressure: true,
        }
    }
}

// ── Per-point state ───────────────────────────────────────────────────────────

/// Per-point poroelastic data, registered as a SOIL [`AtomData`] column.
///
/// `pore_pressure` and `mobility` are marked `#[forward]` because both the
/// nonlocal Darcy flux (`p_j - p_i`, harmonic mean `c_ij`) and the Biot
/// effective-stress force (`t_p(p_j)`) read partner `j`'s values across MPI
/// halos.
#[derive(AtomData)]
pub struct PeriPoroAtom {
    /// Current pore pressure `p` [Pa].
    #[forward]
    pub pore_pressure: Vec<f64>,
    /// Per-point specific storage `S = 1 / M > 0` [1/Pa].
    pub storage: Vec<f64>,
    /// Per-point Darcy micro-mobility `c_i` derived from [`PermeabilityLaw`] and
    /// [`darcy::micro_mobility`].
    #[forward]
    pub mobility: Vec<f64>,
    /// Current pore-pressure time derivative `dp/dt` [Pa/s].
    pub pressure_rate: Vec<f64>,
    /// Previous-step dilatation `theta^{n-1}` used to estimate `d(theta)/dt`.
    pub prev_theta: Vec<f64>,
    /// Non-zero (`!= 0.0`, e.g. `1.0`) marks a fixed (Dirichlet) pore-pressure
    /// point whose pressure is not modified by [`step_darcy_pressure`].
    pub fixed_pressure: Vec<f64>,
}

impl Default for PeriPoroAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriPoroAtom {
    /// Creates an empty column set. Rows are appended by SOIL's `ParticleStore`
    /// when points are inserted.
    pub fn new() -> Self {
        Self {
            pore_pressure: Vec::new(),
            storage: Vec::new(),
            mobility: Vec::new(),
            pressure_rate: Vec::new(),
            prev_theta: Vec::new(),
            fixed_pressure: Vec::new(),
        }
    }
}

// ── Kernels ───────────────────────────────────────────────────────────────────

/// Recomputes per-point Darcy micro-mobility `c_i` from each point's current
/// dilatation `theta_i`, [`PoroConfig::permeability`], [`PoroConfig::viscosity`],
/// horizon `delta`, and [`PoroConfig::dim`].
pub fn update_poro_mobility(
    nlocal: usize,
    st: &PeriStateAtom,
    poro: &mut PeriPoroAtom,
    table: &PeriMaterialTable,
    cfg: &PoroConfig,
) {
    let delta = table.horizon;
    if delta <= 0.0 || nlocal == 0 {
        return;
    }
    let count = nlocal
        .min(st.theta.len())
        .min(poro.mobility.len());
    for i in 0..count {
        let perm = cfg.permeability.eval(st.theta[i]);
        poro.mobility[i] = darcy::micro_mobility(perm, cfg.viscosity, delta, cfg.dim);
    }
}

/// Biot effective-stress pore-pressure force `[N]` on local point `i`.
///
/// Evaluates `t_p = -(3 * biot_alpha * p / m) * omega * r0` at both endpoints
/// `i` and `j` via [`effective_stress::pressure_scalar_state`], forms the
/// pairwise force density via [`effective_stress::pair_force_density`], and
/// integrates with `V_i * frac * V_j` to match [`peri_state::state_force_on_point`].
#[allow(clippy::too_many_arguments)]
pub fn poro_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 || poro_cfg.biot_alpha == 0.0 {
        return f;
    }

    let delta = table.horizon;
    let v_i = pd.volume[i];
    let p_i = poro.pore_pressure[i];
    let xi = atoms.pos[i];

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let y_ij = [
            f64::from(atoms.pos[j][0]) - f64::from(xi[0]),
            f64::from(atoms.pos[j][1]) - f64::from(xi[1]),
            f64::from(atoms.pos[j][2]) - f64::from(xi[2]),
        ];
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let omega = state_cfg.influence.omega(r0, delta);
        let t_i = effective_stress::pressure_scalar_state(poro_cfg.biot_alpha, p_i, m_i, omega, r0);
        let t_j = effective_stress::pressure_scalar_state(
            poro_cfg.biot_alpha,
            poro.pore_pressure[j],
            m_j,
            omega,
            r0,
        );
        let df = effective_stress::pair_force_density(t_i, t_j, y_ij, frac * v_j);
        f[0] += v_i * df[0];
        f[1] += v_i * df[1];
        f[2] += v_i * df[2];
    }

    f
}

/// Accumulates the Biot effective-stress pore-pressure force onto `atoms.force`
/// for every local point.
#[allow(clippy::too_many_arguments)]
pub fn compute_poro_forces(
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
) {
    if !poro_cfg.apply_effective_stress || poro_cfg.biot_alpha == 0.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    for i in 0..nlocal {
        let f = poro_force_on_point(
            i, atoms, pd, st, poro, bond_store, table, state_cfg, poro_cfg, map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

/// Evaluates the nonlocal Darcy pore-pressure rate `dp/dt` for every local point
/// and advances `pore_pressure` by explicit forward Euler over `dt`.
///
/// Uses a synchronous two-pass update (compute all rates from the current
/// pressure field, then update all free points) so the result is independent of
/// point ordering and preserves discrete pairwise conservation.
#[allow(clippy::too_many_arguments)]
pub fn step_darcy_pressure(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &mut PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
    dt: f64,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal {
        return;
    }
    let delta = table.horizon;
    let mut family: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);

    for i in 0..nlocal {
        let storage_i = poro.storage[i];
        if storage_i <= 0.0 {
            poro.pressure_rate[i] = 0.0;
            continue;
        }
        let c_i = poro.mobility[i];
        let p_i = poro.pore_pressure[i];
        family.clear();

        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }
            let v_j = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(r0, delta, cell_spacing(v_j));
            if frac <= 0.0 {
                continue;
            }
            let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
            family.push((c_ij, poro.pore_pressure[j], r0, frac * v_j));
        }

        let flux_div = darcy::flux_divergence(p_i, &family);
        let dtheta_dt = if poro_cfg.couple_dilatation_rate && dt > 0.0 {
            (st.theta[i] - poro.prev_theta[i]) / dt
        } else {
            0.0
        };
        poro.pressure_rate[i] =
            darcy::pressure_rate(storage_i, flux_div, poro_cfg.biot_alpha, dtheta_dt);
    }

    for i in 0..nlocal {
        if poro_cfg.update_pressure && dt > 0.0 && poro.fixed_pressure[i] == 0.0 {
            poro.pore_pressure[i] += dt * poro.pressure_rate[i];
        }
        poro.prev_theta[i] = st.theta[i];
    }
}

/// Computes the minimum critical explicit forward-Euler Darcy time step across
/// all local points via [`darcy::stable_dt`].
pub fn compute_stable_dt(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    map: &TagIndex,
) -> f64 {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal {
        return f64::INFINITY;
    }
    let delta = table.horizon;
    let mut family: Vec<(f64, f64, f64)> = Vec::with_capacity(256);
    let mut dt_min = f64::INFINITY;

    for i in 0..nlocal {
        let storage_i = poro.storage[i];
        if storage_i <= 0.0 {
            continue;
        }
        let c_i = poro.mobility[i];
        family.clear();
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }
            let v_j = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(r0, delta, cell_spacing(v_j));
            if frac <= 0.0 {
                continue;
            }
            let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
            family.push((c_ij, r0, frac * v_j));
        }
        dt_min = dt_min.min(darcy::stable_dt(storage_i, &family));
    }

    dt_min
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Setup system: initializes per-point storage, pore pressure, and reference
/// micro-mobility from `[peri_poro]` for points not already initialized.
pub fn init_poro_fields(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<PoroConfig>,
) {
    assert!(cfg.storage > 0.0, "[peri_poro] storage must be positive");
    assert!(cfg.viscosity > 0.0, "[peri_poro] viscosity must be positive");
    assert!(
        cfg.biot_alpha >= 0.0,
        "[peri_poro] biot_alpha must be non-negative"
    );

    let mut poro = registry.expect_mut::<PeriPoroAtom>("init_poro_fields");
    let nlocal = atoms.nlocal() as usize;
    let k0 = cfg.permeability.eval(0.0);
    let c0 = if table.horizon > 0.0 {
        darcy::micro_mobility(k0, cfg.viscosity, table.horizon, cfg.dim)
    } else {
        0.0
    };

    for i in 0..nlocal {
        if poro.storage[i] <= 0.0 {
            poro.storage[i] = cfg.storage;
            poro.pore_pressure[i] = cfg.initial_pressure;
            poro.mobility[i] = c0;
            poro.pressure_rate[i] = 0.0;
            poro.prev_theta[i] = 0.0;
        }
    }
}

/// Update system (`PreForce`): refreshes per-point micro-mobility from the
/// current dilatation `theta` and [`PoroConfig::permeability`].
pub fn poro_update_mobility(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<PoroConfig>,
) {
    let st = registry.expect::<PeriStateAtom>("poro_update_mobility");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("poro_update_mobility");
    update_poro_mobility(atoms.nlocal() as usize, &st, &mut poro, &table, &cfg);
}

/// Update system (`Force`): adds the Biot effective-stress pore-pressure force
/// to `Atom::force`.
pub fn poro_effective_stress_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
) {
    let bond_store = registry.expect::<BondStore>("poro_effective_stress_force");
    let pd = registry.expect::<PeriAtom>("poro_effective_stress_force");
    let st = registry.expect::<PeriStateAtom>("poro_effective_stress_force");
    let poro = registry.expect::<PeriPoroAtom>("poro_effective_stress_force");
    let map = tag_index_map(&atoms);
    compute_poro_forces(
        &mut atoms,
        &pd,
        &st,
        &poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &map,
    );
}

/// Update system (`PostForce`): advances pore pressure by one explicit nonlocal
/// Darcy step over `Atom::dt`.
pub fn poro_darcy_update(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
) {
    let bond_store = registry.expect::<BondStore>("poro_darcy_update");
    let pd = registry.expect::<PeriAtom>("poro_darcy_update");
    let st = registry.expect::<PeriStateAtom>("poro_darcy_update");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("poro_darcy_update");
    let map = tag_index_map(&atoms);
    step_darcy_pressure(
        &atoms,
        &pd,
        &st,
        &mut poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &map,
        atoms.dt,
    );
}

// ── Plugins ───────────────────────────────────────────────────────────────────

/// Registers [`PeriPoroAtom`], loads `[peri_poro]`, and initializes per-point
/// poroelastic fields — without scheduling the force or Darcy update systems.
///
/// Useful when a driver or verification harness invokes [`poro_force_on_point`],
/// [`compute_poro_forces`], or [`step_darcy_pressure`] directly.
pub struct PeriPoroDataPlugin;

impl Plugin for PeriPoroDataPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_state_data"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_poro_data"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Nonlocal peridynamic poroelasticity
[peri_poro]
biot_alpha = 1.0
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
couple_dilatation_rate = true
apply_effective_stress = true
update_pressure = true

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-12"#,
        )
    }

    fn build(&self, app: &mut App) {
        register_atom_data!(app, PeriPoroAtom::new());
        Config::load::<PoroConfig>(app, "peri_poro");
        app.add_setup_system(
            init_poro_fields.label("peri_poro_init"),
            ScheduleSetupSet::PostSetup,
        );
    }
}

/// Full poroelastic peridynamics plugin: per-point pore pressure, storage,
/// strain-dependent micro-mobility, Biot effective-stress force coupled to
/// [`peri_state::PeriStatePlugin`], and explicit nonlocal Darcy diffusion.
pub struct PeriPoroPlugin;

impl Plugin for PeriPoroPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_state_forces"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_poro"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(PeriPoroDataPlugin);
        app.add_update_system(
            poro_update_mobility
                .after("peri_state_dilatation")
                .before("peri_state_ghost_sync")
                .label("peri_poro_mobility"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            poro_effective_stress_force.label("peri_poro_force"),
            ParticleSimScheduleSet::Force,
        );
        app.add_update_system(
            poro_darcy_update.label("peri_poro_darcy"),
            ParticleSimScheduleSet::PostForce,
        );
    }
}
