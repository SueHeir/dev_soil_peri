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
//! - [`PeriPoroDarcyOnlyPlugin`] — rigid-skeleton nonlocal Darcy diffusion plugin:
//!   adds [`PeriPoroDataPlugin`] and schedules [`peri_state::state_ghost_sync`]
//!   (`PreForce`) and [`poro_darcy_update`] (`PostForce`) without requiring
//!   mechanical dilatation or state-based force passes.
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
    cell_spacing, state_ghost_sync, tag_index_map, PeriStateAtom, StateConfig, TagIndex,
    BOND_INTACT,
};
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondStore, CommResource, Config, Domain,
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

/// How per-point Darcy micro-mobility `c_i` is normalized against the horizon
/// moment `J = integral_H |xi| dV`.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum MobilityNormalization {
    /// Normalize by the bulk discrete family moment
    /// `J_bulk = max_i sum_{j in H_i} r0 * frac_j * V_j` over the reference
    /// families on the lattice (reduced globally across MPI ranks).
    ///
    /// Eliminates `O(dx / delta)` bulk diffusivity quadrature error across
    /// horizon ratios `m = delta / dx`, partial-volume schemes (`none` and
    /// `linear`), and bond cutoffs (`r <= delta` and `r <= delta + dx/2`),
    /// while preserving exact zero flux divergence for interior linear
    /// pressure fields and exact pairwise fluid mass conservation.
    #[default]
    Discrete,
    /// Normalize by the closed-form analytic full-ball integral
    /// [`darcy::analytic_moment`].
    Analytic,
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
    /// How Darcy micro-mobility is normalized against the horizon moment
    /// (`"discrete"` default, or `"analytic"`).
    #[serde(default)]
    pub mobility_normalization: MobilityNormalization,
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
            mobility_normalization: MobilityNormalization::Discrete,
            permeability: PermeabilityLaw::default(),
            couple_dilatation_rate: true,
            apply_effective_stress: true,
            update_pressure: true,
        }
    }
}

/// Applies minimum-image wrapping along periodic domain axes.
#[inline]
fn min_image(mut d: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

/// Runtime state resource owned by [`PeriPoroDataPlugin`].
#[derive(Clone, Debug, Default)]
pub struct PeriPoroState {
    /// Whether the bulk discrete mobility normalization moment has been
    /// computed from the reference families.
    pub norm_initialized: bool,
}

/// Coupling-readable GRASS resource exposing per-point pore pressure and its
/// rate of change for all local material points.
///
/// Updated automatically by [`poro_publish_coupling_fields`] after setup and
/// after each Darcy pressure step in `PostForce`, reusing existing buffer
/// capacity (allocation-free in steady-state stepping). An external coupling
/// plugin can read `Res<PorePressureField>` without touching `AtomDataRegistry`
/// or peridynamic internals.
#[derive(Clone, Debug, Default)]
pub struct PorePressureField {
    /// Global particle tags for local points (`0..nlocal`).
    pub tags: Vec<u32>,
    /// Current positions `[m]` for local points.
    pub positions: Vec<[f64; 3]>,
    /// Material point volumes `[m^3]` for local points.
    pub volumes: Vec<f64>,
    /// Current pore pressure `p_i` `[Pa]` for local points.
    pub pressure: Vec<f64>,
    /// Current pore-pressure rate `dp_i/dt` `[Pa/s]` for local points.
    pub pressure_rate: Vec<f64>,
}

impl PorePressureField {
    /// Number of local material points in the snapshot.
    pub fn len(&self) -> usize {
        self.pressure.len()
    }

    /// Returns `true` when the snapshot holds no points.
    pub fn is_empty(&self) -> bool {
        self.pressure.is_empty()
    }

    /// Minimum local pore pressure `[Pa]`, or `None` if empty.
    pub fn min_pressure(&self) -> Option<f64> {
        self.pressure.iter().copied().reduce(f64::min)
    }

    /// Maximum local pore pressure `[Pa]`, or `None` if empty.
    pub fn max_pressure(&self) -> Option<f64> {
        self.pressure.iter().copied().reduce(f64::max)
    }

    /// Volume-weighted mean local pore pressure `[Pa]`, or `0.0` if empty.
    pub fn mean_pressure(&self) -> f64 {
        let mut sum_pv = 0.0;
        let mut sum_v = 0.0;
        for (&p, &v) in self.pressure.iter().zip(&self.volumes) {
            sum_pv += p * v;
            sum_v += v;
        }
        if sum_v > 0.0 {
            sum_pv / sum_v
        } else {
            0.0
        }
    }
}

/// Coupling-readable GRASS resource exposing per-point nonlocal Darcy fluid
/// flux (specific discharge) and flux divergence for all local material points.
///
/// Updated automatically by [`poro_publish_coupling_fields`] after setup and
/// after each Darcy pressure step in `PostForce`, reusing existing buffer
/// capacity (allocation-free in steady-state stepping). An external coupling
/// plugin can read `Res<FluidFluxField>` to exchange boundary or volumetric
/// Darcy fluxes with another solver.
#[derive(Clone, Debug, Default)]
pub struct FluidFluxField {
    /// Global particle tags for local points (`0..nlocal`).
    pub tags: Vec<u32>,
    /// Current positions `[m]` for local points.
    pub positions: Vec<[f64; 3]>,
    /// Material point volumes `[m^3]` for local points.
    pub volumes: Vec<f64>,
    /// Nonlocal Darcy volumetric fluid flux (specific discharge) `q_i` `[m/s]`.
    pub flux: Vec<[f64; 3]>,
    /// Nonlocal Darcy flux divergence `L(p)_i` `[1/s]`.
    pub flux_divergence: Vec<f64>,
}

impl FluidFluxField {
    /// Number of local material points in the snapshot.
    pub fn len(&self) -> usize {
        self.flux.len()
    }

    /// Returns `true` when the snapshot holds no points.
    pub fn is_empty(&self) -> bool {
        self.flux.is_empty()
    }

    /// Maximum Euclidean magnitude `max_i |q_i|` `[m/s]` over local points.
    pub fn max_flux_magnitude(&self) -> f64 {
        self.flux
            .iter()
            .map(|q| (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt())
            .fold(0.0, f64::max)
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
    /// Reference horizon moment `J_i` used to normalize `mobility[i]` under
    /// [`MobilityNormalization::Discrete`]. Populated once reference families
    /// are built (`0.0` before initialization, falling back to the analytic
    /// moment).
    pub reference_moment: Vec<f64>,
    /// Nonlocal Darcy volumetric fluid flux (specific discharge) `q_i` `[m/s]`.
    pub fluid_flux: Vec<[f64; 3]>,
    /// Nonlocal Darcy flux divergence `L(p)_i` `[1/s]`.
    pub flux_divergence: Vec<f64>,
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
            reference_moment: Vec::new(),
            fluid_flux: Vec::new(),
            flux_divergence: Vec::new(),
        }
    }
}

// ── Kernels ───────────────────────────────────────────────────────────────────

/// Evaluates the discrete Darcy horizon moment
/// `J_i = sum_{j in H_i} r0 * frac_j * V_j` on local point `i` using the same
/// intact-bond filter and `state_cfg.partial_volume` quadrature weights as
/// [`step_darcy_pressure`].
pub fn discrete_moment_on_point(
    i: usize,
    pd: &PeriAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    map: &TagIndex,
) -> f64 {
    let delta = table.horizon;
    if delta <= 0.0 || i >= bond_store.bonds.len() {
        return 0.0;
    }
    let mut sum = 0.0;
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
        if frac > 0.0 && v_j > 0.0 {
            sum += r0 * frac * v_j;
        }
    }
    sum
}

/// Computes the local bulk discrete Darcy horizon moment
/// `J_bulk = max_{i in 0..nlocal} sum_{j in H_i} r0 * frac_j * V_j`.
///
/// Under MPI, reduce the local maxima across ranks with
/// `-comm.all_reduce_min_f64(-j_local)` before passing to
/// [`init_poro_mobility_norm`].
pub fn compute_bulk_discrete_moment(
    atoms: &Atom,
    pd: &PeriAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    map: &TagIndex,
) -> f64 {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal {
        return 0.0;
    }
    let mut j_max = 0.0f64;
    for i in 0..nlocal {
        let j_i = discrete_moment_on_point(i, pd, bond_store, table, state_cfg, map);
        if j_i > j_max {
            j_max = j_i;
        }
    }
    j_max
}

/// Stores the bulk discrete horizon moment in [`PeriPoroAtom::reference_moment`]
/// for all local points and refreshes [`PeriPoroAtom::mobility`].
///
/// When `global_bulk_moment` is `None`, computes the local bulk moment via
/// [`compute_bulk_discrete_moment`].
#[allow(clippy::too_many_arguments)]
pub fn init_poro_mobility_norm(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &mut PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
    global_bulk_moment: Option<f64>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let j_bulk = global_bulk_moment.unwrap_or_else(|| {
        compute_bulk_discrete_moment(atoms, pd, bond_store, table, state_cfg, map)
    });
    let count = nlocal.min(poro.reference_moment.len());
    poro.reference_moment[..count].fill(j_bulk);
    update_poro_mobility(nlocal, st, poro, table, poro_cfg);
}

/// Recomputes per-point Darcy micro-mobility `c_i` from each point's current
/// dilatation `theta_i`, [`PoroConfig::permeability`], [`PoroConfig::viscosity`],
/// horizon `delta`, [`PoroConfig::dim`], and [`PoroConfig::mobility_normalization`].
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
    let analytic = darcy::analytic_moment(delta, cfg.dim);
    let count = nlocal
        .min(st.theta.len())
        .min(poro.mobility.len());
    for i in 0..count {
        let perm = cfg.permeability.eval(st.theta[i]);
        let moment = match cfg.mobility_normalization {
            MobilityNormalization::Discrete => {
                let m_ref = poro.reference_moment.get(i).copied().unwrap_or(0.0);
                if m_ref > 0.0 {
                    m_ref
                } else {
                    analytic
                }
            }
            MobilityNormalization::Analytic => analytic,
        };
        poro.mobility[i] = darcy::micro_mobility_from_moment(perm, cfg.viscosity, moment, cfg.dim);
    }
}

/// Biot effective-stress pore-pressure force `[N]` on local point `i`
/// (without periodic minimum-image wrapping; use
/// [`poro_force_on_point_in_domain`] when any axis is periodic).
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
    poro_force_on_point_inner(
        i,
        atoms,
        pd,
        st,
        poro,
        bond_store,
        table,
        state_cfg,
        poro_cfg,
        map,
        [false; 3],
        [0.0; 3],
    )
}

/// Biot effective-stress pore-pressure force `[N]` on local point `i`,
/// applying minimum-image wrapping along periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn poro_force_on_point_in_domain(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    domain: &Domain,
    map: &TagIndex,
) -> [f64; 3] {
    poro_force_on_point_inner(
        i,
        atoms,
        pd,
        st,
        poro,
        bond_store,
        table,
        state_cfg,
        poro_cfg,
        map,
        domain.periodic_flags(),
        domain.size,
    )
}

#[allow(clippy::too_many_arguments)]
fn poro_force_on_point_inner(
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
    pflags: [bool; 3],
    box_size: [f64; 3],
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
        let y_ij = min_image(
            [
                f64::from(atoms.pos[j][0]) - f64::from(xi[0]),
                f64::from(atoms.pos[j][1]) - f64::from(xi[1]),
                f64::from(atoms.pos[j][2]) - f64::from(xi[2]),
            ],
            pflags,
            box_size,
        );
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
/// for every local point (without periodic minimum-image wrapping).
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

/// Accumulates the Biot effective-stress pore-pressure force onto `atoms.force`
/// for every local point, applying minimum-image wrapping along periodic axes
/// of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn compute_poro_forces_in_domain(
    atoms: &mut Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    domain: &Domain,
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
        let f = poro_force_on_point_in_domain(
            i, atoms, pd, st, poro, bond_store, table, state_cfg, poro_cfg, domain, map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

/// Evaluates the nonlocal Darcy fluid flux `q_i` `[m/s]` and flux divergence
/// `L(p)_i` `[1/s]` for all local points, applying minimum-image wrapping along
/// periodic axes of `domain`.
#[allow(clippy::too_many_arguments)]
pub fn compute_fluid_flux_in_domain(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &mut PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    domain: &Domain,
    map: &TagIndex,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal {
        return;
    }
    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let mut div_family: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);
    let mut flux_family: Vec<(f64, f64, [f64; 3], f64, f64)> = Vec::with_capacity(256);

    for i in 0..nlocal {
        let c_i = poro.mobility[i];
        let p_i = poro.pore_pressure[i];
        let x_i = pd.ref_pos[i];
        div_family.clear();
        flux_family.clear();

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
            let xi_ij = min_image(
                [
                    pd.ref_pos[j][0] - x_i[0],
                    pd.ref_pos[j][1] - x_i[1],
                    pd.ref_pos[j][2] - x_i[2],
                ],
                pflags,
                box_size,
            );
            let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
            let wv = frac * v_j;
            let p_j = poro.pore_pressure[j];
            div_family.push((c_ij, p_j, r0, wv));
            flux_family.push((c_ij, p_j, xi_ij, r0, wv));
        }

        poro.flux_divergence[i] = darcy::flux_divergence(p_i, &div_family);
        poro.fluid_flux[i] = darcy::fluid_flux(p_i, &flux_family);
    }
}

/// Copies the current local pore-pressure and fluid-flux columns into the
/// coupling-readable GRASS resources [`PorePressureField`] and
/// [`FluidFluxField`], reusing existing buffer capacity.
pub fn publish_poro_coupling_fields(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &PeriPoroAtom,
    pressure_field: &mut PorePressureField,
    flux_field: &mut FluidFluxField,
) {
    let nlocal = atoms.nlocal() as usize;

    pressure_field.tags.clear();
    pressure_field.positions.clear();
    pressure_field.volumes.clear();
    pressure_field.pressure.clear();
    pressure_field.pressure_rate.clear();

    flux_field.tags.clear();
    flux_field.positions.clear();
    flux_field.volumes.clear();
    flux_field.flux.clear();
    flux_field.flux_divergence.clear();

    pressure_field.tags.reserve(nlocal);
    pressure_field.positions.reserve(nlocal);
    pressure_field.volumes.reserve(nlocal);
    pressure_field.pressure.reserve(nlocal);
    pressure_field.pressure_rate.reserve(nlocal);

    flux_field.tags.reserve(nlocal);
    flux_field.positions.reserve(nlocal);
    flux_field.volumes.reserve(nlocal);
    flux_field.flux.reserve(nlocal);
    flux_field.flux_divergence.reserve(nlocal);

    for i in 0..nlocal {
        let tag = atoms.tag[i];
        let pos = [
            f64::from(atoms.pos[i][0]),
            f64::from(atoms.pos[i][1]),
            f64::from(atoms.pos[i][2]),
        ];
        let vol = pd.volume[i];

        pressure_field.tags.push(tag);
        pressure_field.positions.push(pos);
        pressure_field.volumes.push(vol);
        pressure_field.pressure.push(poro.pore_pressure[i]);
        pressure_field.pressure_rate.push(poro.pressure_rate[i]);

        flux_field.tags.push(tag);
        flux_field.positions.push(pos);
        flux_field.volumes.push(vol);
        flux_field.flux.push(poro.fluid_flux[i]);
        flux_field.flux_divergence.push(poro.flux_divergence[i]);
    }
}

/// Evaluates the nonlocal Darcy pore-pressure rate `dp/dt` for every local point
/// and advances `pore_pressure` by explicit forward Euler over `dt` (without
/// periodic minimum-image wrapping for the diagnostic fluid-flux vector; use
/// [`step_darcy_pressure_in_domain`] when any axis is periodic).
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
    step_darcy_pressure_inner(
        atoms,
        pd,
        st,
        poro,
        bond_store,
        table,
        state_cfg,
        poro_cfg,
        map,
        dt,
        [false; 3],
        [0.0; 3],
    );
}

/// Evaluates the nonlocal Darcy pore-pressure rate `dp/dt`, flux divergence,
/// and fluid flux vector `q_i` for every local point (with minimum-image
/// wrapping along periodic axes of `domain`), and advances `pore_pressure` by
/// explicit forward Euler over `dt`.
///
/// Uses a synchronous two-pass update (compute all rates from the current
/// pressure field, then update all free points) so the result is independent of
/// point ordering and preserves discrete pairwise conservation.
#[allow(clippy::too_many_arguments)]
pub fn step_darcy_pressure_in_domain(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &mut PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    domain: &Domain,
    map: &TagIndex,
    dt: f64,
) {
    step_darcy_pressure_inner(
        atoms,
        pd,
        st,
        poro,
        bond_store,
        table,
        state_cfg,
        poro_cfg,
        map,
        dt,
        domain.periodic_flags(),
        domain.size,
    );
}

#[allow(clippy::too_many_arguments)]
fn step_darcy_pressure_inner(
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
    pflags: [bool; 3],
    box_size: [f64; 3],
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal {
        return;
    }
    let delta = table.horizon;
    let mut family: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);
    let mut flux_family: Vec<(f64, f64, [f64; 3], f64, f64)> = Vec::with_capacity(256);

    for i in 0..nlocal {
        let storage_i = poro.storage[i];
        if storage_i <= 0.0 {
            poro.pressure_rate[i] = 0.0;
            poro.flux_divergence[i] = 0.0;
            poro.fluid_flux[i] = [0.0; 3];
            continue;
        }
        let c_i = poro.mobility[i];
        let p_i = poro.pore_pressure[i];
        let x_i = pd.ref_pos[i];
        family.clear();
        flux_family.clear();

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
            let xi_ij = min_image(
                [
                    pd.ref_pos[j][0] - x_i[0],
                    pd.ref_pos[j][1] - x_i[1],
                    pd.ref_pos[j][2] - x_i[2],
                ],
                pflags,
                box_size,
            );
            let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
            let wv = frac * v_j;
            let p_j = poro.pore_pressure[j];
            family.push((c_ij, p_j, r0, wv));
            flux_family.push((c_ij, p_j, xi_ij, r0, wv));
        }

        let flux_div = darcy::flux_divergence(p_i, &family);
        poro.flux_divergence[i] = flux_div;
        poro.fluid_flux[i] = darcy::fluid_flux(p_i, &flux_family);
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
            poro.reference_moment[i] = 0.0;
            poro.fluid_flux[i] = [0.0; 3];
            poro.flux_divergence[i] = 0.0;
        }
    }
}

/// Neighbor-stage system: once `peri_state` reference families are built,
/// computes the globally reduced bulk discrete Darcy horizon moment and
/// initializes [`PeriPoroAtom::reference_moment`] and [`PeriPoroAtom::mobility`].
///
/// Idempotent: runs once per simulation after families appear in [`BondStore`].
#[allow(clippy::too_many_arguments)]
pub fn build_poro_mobility_norm(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    comm: Res<CommResource>,
    mut poro_state: ResMut<PeriPoroState>,
) {
    if poro_state.norm_initialized {
        return;
    }
    let bond_store = registry.expect::<BondStore>("build_poro_mobility_norm");
    let nlocal = atoms.nlocal() as usize;
    let local_bonds: usize = if bond_store.bonds.len() >= nlocal {
        bond_store
            .bonds
            .iter()
            .take(nlocal)
            .map(Vec::len)
            .sum()
    } else {
        0
    };
    let total_bonds = comm.all_reduce_sum_f64(local_bonds as f64);
    if total_bonds <= 0.0 {
        return;
    }

    let pd = registry.expect::<PeriAtom>("build_poro_mobility_norm");
    let st = registry.expect::<PeriStateAtom>("build_poro_mobility_norm");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("build_poro_mobility_norm");
    let map = tag_index_map(&atoms);
    let j_local = compute_bulk_discrete_moment(&atoms, &pd, &bond_store, &table, &state_cfg, &map);
    let j_bulk = -comm.all_reduce_min_f64(-j_local);

    init_poro_mobility_norm(
        &atoms,
        &pd,
        &st,
        &mut poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &map,
        Some(j_bulk),
    );
    poro_state.norm_initialized = true;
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
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("poro_effective_stress_force");
    let pd = registry.expect::<PeriAtom>("poro_effective_stress_force");
    let st = registry.expect::<PeriStateAtom>("poro_effective_stress_force");
    let poro = registry.expect::<PeriPoroAtom>("poro_effective_stress_force");
    let map = tag_index_map(&atoms);
    compute_poro_forces_in_domain(
        &mut atoms,
        &pd,
        &st,
        &poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &domain,
        &map,
    );
}

/// Update system (`PostForce`): advances pore pressure by one explicit nonlocal
/// Darcy step over `Atom::dt` and evaluates per-point Darcy fluid flux.
pub fn poro_darcy_update(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("poro_darcy_update");
    let pd = registry.expect::<PeriAtom>("poro_darcy_update");
    let st = registry.expect::<PeriStateAtom>("poro_darcy_update");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("poro_darcy_update");
    let map = tag_index_map(&atoms);
    step_darcy_pressure_in_domain(
        &atoms,
        &pd,
        &st,
        &mut poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &domain,
        &map,
        atoms.dt,
    );
}

/// System: publishes the local pore-pressure and fluid-flux columns to the
/// coupling-readable GRASS resources [`PorePressureField`] and
/// [`FluidFluxField`].
pub fn poro_publish_coupling_fields(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    mut pressure_field: ResMut<PorePressureField>,
    mut flux_field: ResMut<FluidFluxField>,
) {
    let pd = registry.expect::<PeriAtom>("poro_publish_coupling_fields");
    let poro = registry.expect::<PeriPoroAtom>("poro_publish_coupling_fields");
    publish_poro_coupling_fields(&atoms, &pd, &poro, &mut pressure_field, &mut flux_field);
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
mobility_normalization = "discrete"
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
        app.add_resource(PeriPoroState::default());
        app.add_resource(PorePressureField::default());
        app.add_resource(FluidFluxField::default());
        app.add_setup_system(
            init_poro_fields.label("peri_poro_init"),
            ScheduleSetupSet::PostSetup,
        );
        app.add_setup_system(
            poro_publish_coupling_fields
                .after("peri_poro_init")
                .label("peri_poro_publish_init"),
            ScheduleSetupSet::PostSetup,
        );
        app.add_update_system(
            build_poro_mobility_norm
                .after("peri_state_build_families")
                .label("peri_poro_build_norm"),
            ParticleSimScheduleSet::Neighbor,
        );
    }
}

/// Rigid-skeleton nonlocal Darcy diffusion plugin: adds [`PeriPoroDataPlugin`],
/// forwards `pore_pressure` and `mobility` to periodic/MPI ghosts in `PreForce`,
/// and advances pore pressure via [`poro_darcy_update`] in `PostForce` —
/// without requiring mechanical dilatation or state-based force evaluation.
///
/// Pairs with [`peri_state::PeriStateDataPlugin`] for rigid-skeleton pore-pressure
/// diffusion simulations where mechanical integration is omitted.
pub struct PeriPoroDarcyOnlyPlugin;

impl Plugin for PeriPoroDarcyOnlyPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points", "pd_state_data"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_poro_darcy"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(PeriPoroDataPlugin);
        app.add_update_system(
            state_ghost_sync.label("peri_state_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            poro_darcy_update.label("peri_poro_darcy"),
            ParticleSimScheduleSet::PostForce,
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
        app.add_update_system(
            poro_publish_coupling_fields
                .after("peri_poro_darcy")
                .label("peri_poro_publish_fields"),
            ParticleSimScheduleSet::PostForce,
        );
    }
}
