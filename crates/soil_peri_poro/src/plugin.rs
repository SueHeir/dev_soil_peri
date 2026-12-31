//! GRASS plugin wiring for nonlocal peridynamic poroelasticity.
//!
//! Connects the pure constitutive and diffusion kernels in [`crate::darcy`],
//! [`crate::effective_stress`], and [`crate::permeability`] to SOIL's
//! [`AtomData`] columns and [`soil_peri_state`] ordinary state-based mechanics:
//!
//! - [`PeriPoroAtom`] — per-point pore pressure `p`, specific storage `S`,
//!   micro-mobility `c`, pressure rate `dp/dt`, previous-step dilatation
//!   `prev_theta`, and Dirichlet mask `fixed_pressure`. `pore_pressure` and
//!   `mobility` are `#[forward]` so ghost partners carry them across MPI ranks.
//! - [`PoroConfig`] — `[peri_poro]` TOML configuration section.
//! - [`PeriPoroDataPlugin`] — registers [`PeriPoroAtom`], loads [`PoroConfig`],
//!   and initializes per-point poroelastic fields in [`ScheduleSetupSet::PostSetup`].
//! - [`PeriPoroDarcyOnlyPlugin`] — rigid-skeleton nonlocal Darcy diffusion plugin:
//!   adds [`PeriPoroDataPlugin`] and schedules [`soil_peri_state::state_ghost_sync`]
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

use soil_peri_atom::{deformed_bond, PeriAtom, PeriMaterialTable, PlaneCondition};
use soil_peri_state::{
    directional_bond_weight, state_ghost_sync, tag_index_map, PeriStateAtom, StateConfig,
    SurfaceCorrection, TagIndex, BOND_INTACT,
};
use soil_core::{
    forward_comm_overlap, register_atom_data, Atom, AtomDataRegistry, BondStore, CommBuffers,
    CommResource, CommTopology, Config, Domain, ParticleSimScheduleSet, ScheduleSetupSet,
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

fn default_implicit_tol() -> f64 {
    1.0e-10
}

fn default_implicit_max_iters() -> usize {
    200
}

/// Hydro-mechanical coupling and pore-pressure time-integration scheme.
///
/// Controls how the nonlocal Biot fluid mass balance
/// `S_eps * dp/dt + alpha * d(theta)/dt = L(p)` is coupled to the solid
/// momentum balance (Kim, Tchelepi & Juanes, *Stability and convergence of
/// sequential methods for coupled flow and geomechanics*, Comput. Methods
/// Appl. Mech. Engrg. 200 (2011) 2094–2116).
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum PoroCouplingScheme {
    /// Explicit drained split (legacy default):
    /// `S_eps * (p^{n+1} - p^n) = dt * L(p^n) - alpha * (theta^n - theta^{n-1})`.
    /// Requires `S_eps > 0` and `beta = alpha^2 / (S_eps * M) < 1`.
    #[default]
    DrainedExplicit,
    /// Fixed-stress split with explicit forward-Euler Darcy flux:
    /// `(S_eps + S_stab) * (p^{n+1} - p^n) = dt * L(p^n) - alpha * (theta^n - theta^{n-1}) + S_stab * (p^n - p^{n-1})`,
    /// where `S_stab = alpha^2 / K_stab` (default `K_stab = K_d`, the drained
    /// bulk modulus). Unconditionally stable for all `beta >= 0`, including
    /// the incompressible-fluid limit `S_eps = 0` (`beta -> inf`), subject to
    /// the explicit Darcy CFL on `S_eff = S_eps + S_stab`.
    FixedStressExplicit,
    /// Fixed-stress split with implicit backward-Euler Darcy solve:
    /// `((S_eps + S_stab) * I - dt * L) * p^{n+1} = (S_eps + S_stab) * p^n - alpha * (theta^n - theta^{n-1}) + S_stab * (p^n - p^{n-1})`.
    /// Solved matrix-free by Jacobi-preconditioned Conjugate Gradient (PCG)
    /// with MPI halo sync and collective reductions. Unconditionally stable
    /// for all `beta >= 0` (including `S_eps = 0`) and all `dt > 0`.
    FixedStressImplicit,
    /// Undrained split with explicit Darcy flux:
    /// Mechanics evaluates Biot effective stress using the undrained pressure
    /// `p_u = p^n - (alpha / S_eps) * (theta - theta^n)` at frozen fluid
    /// content `zeta^n = S_eps * p^n + alpha * theta^n`, and `PostForce`
    /// advances fluid content explicitly via
    /// `p^{n+1} = p_u + (dt / S_eps) * L(p_u)`. Unconditionally stable for all
    /// finite `beta = alpha^2 / (S_eps * M) > 0` (requires `S_eps > 0`).
    UndrainedExplicit,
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
    /// Uniform initial pore pressure `p_0` \[Pa\].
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
    /// Whether to advance `pore_pressure` via nonlocal Darcy diffusion.
    #[serde(default = "default_true")]
    pub update_pressure: bool,
    /// Hydro-mechanical coupling / pressure-integration scheme
    /// (`"drained_explicit"` default, `"fixed_stress_explicit"`,
    /// `"fixed_stress_implicit"`, or `"undrained_explicit"`).
    #[serde(default)]
    pub coupling_scheme: PoroCouplingScheme,
    /// Optional stabilization modulus `K_stab > 0` \[Pa\] for fixed-stress
    /// schemes (`S_stab = biot_alpha^2 / K_stab`). When `None`, defaults to
    /// each point's drained bulk modulus `K_d` from [`PeriMaterialTable`],
    /// which guarantees unconditional stability in 3-D (Kim et al. 2011).
    #[serde(default)]
    pub stabilization_modulus: Option<f64>,
    /// Relative residual tolerance for the implicit backward-Euler PCG solver
    /// ([`PoroCouplingScheme::FixedStressImplicit`]). Default `1e-10`.
    #[serde(default = "default_implicit_tol")]
    pub implicit_tol: f64,
    /// Maximum PCG iterations per step for
    /// [`PoroCouplingScheme::FixedStressImplicit`]. Default `200`.
    #[serde(default = "default_implicit_max_iters")]
    pub implicit_max_iters: usize,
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
            coupling_scheme: PoroCouplingScheme::DrainedExplicit,
            stabilization_modulus: None,
            implicit_tol: default_implicit_tol(),
            implicit_max_iters: default_implicit_max_iters(),
        }
    }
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
    /// Current positions `\[m\]` for local points.
    pub positions: Vec<[f64; 3]>,
    /// Material point volumes `[m^3]` for local points.
    pub volumes: Vec<f64>,
    /// Current pore pressure `p_i` `\[Pa\]` for local points.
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

    /// Minimum local pore pressure `\[Pa\]`, or `None` if empty.
    pub fn min_pressure(&self) -> Option<f64> {
        self.pressure.iter().copied().reduce(f64::min)
    }

    /// Maximum local pore pressure `\[Pa\]`, or `None` if empty.
    pub fn max_pressure(&self) -> Option<f64> {
        self.pressure.iter().copied().reduce(f64::max)
    }

    /// Volume-weighted mean local pore pressure `\[Pa\]`, or `0.0` if empty.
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
    /// Current positions `\[m\]` for local points.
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
    /// Current pore pressure `p` \[Pa\].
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
    /// Previous-step pore pressure `p^{n-1}` \[Pa\], used by fixed-stress
    /// (`FixedStressExplicit`, `FixedStressImplicit`) and undrained-split
    /// (`UndrainedExplicit`) coupling schemes.
    pub prev_pressure: Vec<f64>,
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
            prev_pressure: Vec::new(),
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
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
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

/// Effective specific storage `S_eff = S_eps + S_stab` and fixed-stress
/// stabilization storage `S_stab` on local point `i` for the active
/// [`PoroCouplingScheme`].
///
/// For [`PoroCouplingScheme::FixedStressExplicit`] and
/// [`PoroCouplingScheme::FixedStressImplicit`], `S_stab = alpha^2 / K_stab`
/// (when `couple_dilatation_rate` is enabled), where `K_stab` is
/// [`PoroConfig::stabilization_modulus`] if configured or the point's drained
/// bulk modulus `K_d` from `table` otherwise. For
/// [`PoroCouplingScheme::DrainedExplicit`] and
/// [`PoroCouplingScheme::UndrainedExplicit`], `S_stab = 0.0` and
/// `S_eff = S_eps`.
#[inline]
pub fn effective_storage_on_point(
    i: usize,
    atoms: &Atom,
    poro: &PeriPoroAtom,
    table: &PeriMaterialTable,
    poro_cfg: &PoroConfig,
) -> (f64, f64) {
    let s_eps = poro.storage[i];
    match poro_cfg.coupling_scheme {
        PoroCouplingScheme::FixedStressExplicit | PoroCouplingScheme::FixedStressImplicit => {
            if !poro_cfg.couple_dilatation_rate || poro_cfg.biot_alpha == 0.0 {
                return (s_eps, 0.0);
            }
            let k_stab = poro_cfg.stabilization_modulus.unwrap_or_else(|| {
                let ty = atoms.atom_type.get(i).copied().unwrap_or(0) as usize;
                table
                    .materials
                    .get(ty)
                    .map(|m| m.bulk_modulus)
                    .unwrap_or(0.0)
            });
            let s_stab = if k_stab > 0.0 {
                (poro_cfg.biot_alpha * poro_cfg.biot_alpha) / k_stab
            } else {
                0.0
            };
            (s_eps + s_stab, s_stab)
        }
        PoroCouplingScheme::DrainedExplicit | PoroCouplingScheme::UndrainedExplicit => (s_eps, 0.0),
    }
}

/// Applies the undrained pore-pressure increment at frozen fluid content
/// (`p_u = p^n - (alpha / S_eps) * (theta - theta^n)`) for
/// [`PoroCouplingScheme::UndrainedExplicit`] before ghost sync and Biot
/// effective-stress force evaluation.
///
/// No-op for all other coupling schemes or when `couple_dilatation_rate` is
/// `false`.
pub fn apply_undrained_pressure(
    nlocal: usize,
    st: &PeriStateAtom,
    poro: &mut PeriPoroAtom,
    cfg: &PoroConfig,
) {
    if cfg.coupling_scheme != PoroCouplingScheme::UndrainedExplicit
        || !cfg.couple_dilatation_rate
        || cfg.biot_alpha == 0.0
    {
        return;
    }
    let count = nlocal
        .min(st.theta.len())
        .min(poro.pore_pressure.len())
        .min(poro.prev_pressure.len())
        .min(poro.prev_theta.len())
        .min(poro.storage.len())
        .min(poro.fixed_pressure.len());
    for i in 0..count {
        if poro.fixed_pressure[i] != 0.0 {
            continue;
        }
        let s_i = poro.storage[i];
        if s_i <= 0.0 {
            continue;
        }
        let dtheta = st.theta[i] - poro.prev_theta[i];
        poro.pore_pressure[i] = poro.prev_pressure[i] - (cfg.biot_alpha / s_i) * dtheta;
    }
}

/// Biot effective-stress pore-pressure force `\[N\]` on local point `i`
/// (without periodic minimum-image wrapping; use [`poro_force_on_point_in_domain`]
/// when any axis is periodic).
///
/// Evaluates `t_p = -(3 * biot_alpha * p / m) * omega_eff * r0` at both
/// endpoints `i` and `j` via [`effective_stress::pressure_scalar_state`],
/// where `omega_eff` applies the per-endpoint directional bond weight
/// `directional_bond_weight(surface_directional[k], xi_ref, r0)` under
/// [`SurfaceCorrection::Directional`] (or raw `omega(r0, delta)` otherwise),
/// scales each bond by the pair-averaged dilatational surface-correction factor
/// `g_dil = 0.5 * (surface_dilatation[i] + surface_dilatation[j])` from
/// [`PeriStateAtom`], forms the pairwise force density via
/// [`effective_stress::pair_force_density`], and integrates with
/// `V_i * frac * V_j` to match [`soil_peri_state::state_force_on_point`].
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

/// Biot effective-stress pore-pressure force `\[N\]` on local point `i`,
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
    let g_dil_i = st.surface_dilatation[i];
    let xi = atoms.pos[i];
    let use_dir = state_cfg.surface_correction == SurfaceCorrection::Directional;
    let c_i = if use_dir {
        st.surface_directional[i]
    } else {
        [1.0; 3]
    };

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
        let y_ij = deformed_bond(
            [
                atoms.pos[j][0] - xi[0],
                atoms.pos[j][1] - xi[1],
                atoms.pos[j][2] - xi[2],
            ],
            pd,
            i,
            j,
            pflags,
            box_size,
        );
        let v_j = pd.volume[j];
        let frac = state_cfg
            .partial_volume
            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let omega = state_cfg.influence.omega(r0, delta);
        let (omega_i, omega_j) = if use_dir {
            let xi_ref = pd.reference_bond(i, j, pflags, box_size);
            (
                omega * directional_bond_weight(c_i, xi_ref, r0),
                omega * directional_bond_weight(st.surface_directional[j], xi_ref, r0),
            )
        } else {
            (omega, omega)
        };
        let g_dil = 0.5 * (g_dil_i + st.surface_dilatation[j]);
        let t_i = g_dil
            * effective_stress::pressure_scalar_state_for_dim(
                poro_cfg.biot_alpha,
                p_i,
                m_i,
                omega_i,
                r0,
                state_cfg.dim,
            );
        let t_j = g_dil
            * effective_stress::pressure_scalar_state_for_dim(
                poro_cfg.biot_alpha,
                poro.pore_pressure[j],
                m_j,
                omega_j,
                r0,
                state_cfg.dim,
            );
        let df = effective_stress::pair_force_density(t_i, t_j, y_ij, frac * v_j);
        f[0] += v_i * df[0];
        f[1] += v_i * df[1];
        f[2] += v_i * df[2];
    }

    f
}

/// Accumulates the Biot effective-stress pore-pressure force onto `atoms.force`
/// for every local point (without periodic minimum-image wrapping; use
/// [`compute_poro_forces_in_domain`] when any axis is periodic).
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
                .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let xi_ij = pd.reference_bond(i, j, pflags, box_size);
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
            atoms.pos[i][0],
            atoms.pos[i][1],
            atoms.pos[i][2],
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
    let mut flux_rates: Vec<f64> = Vec::with_capacity(nlocal);

    for i in 0..nlocal {
        let (s_eff, s_stab) = effective_storage_on_point(i, atoms, poro, table, poro_cfg);
        if s_eff <= 0.0 {
            poro.pressure_rate[i] = 0.0;
            poro.flux_divergence[i] = 0.0;
            poro.fluid_flux[i] = [0.0; 3];
            flux_rates.push(0.0);
            continue;
        }
        let c_i = poro.mobility[i];
        let p_i = poro.pore_pressure[i];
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
                .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let xi_ij = pd.reference_bond(i, j, pflags, box_size);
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

        match poro_cfg.coupling_scheme {
            PoroCouplingScheme::DrainedExplicit => {
                let rate = darcy::pressure_rate(s_eff, flux_div, poro_cfg.biot_alpha, dtheta_dt);
                poro.pressure_rate[i] = rate;
                flux_rates.push(rate);
            }
            PoroCouplingScheme::FixedStressExplicit | PoroCouplingScheme::FixedStressImplicit => {
                let dp_prev_dt = if s_stab > 0.0 && dt > 0.0 {
                    (p_i - poro.prev_pressure[i]) / dt
                } else {
                    0.0
                };
                let rate =
                    (flux_div - poro_cfg.biot_alpha * dtheta_dt + s_stab * dp_prev_dt) / s_eff;
                poro.pressure_rate[i] = rate;
                flux_rates.push(rate);
            }
            PoroCouplingScheme::UndrainedExplicit => {
                // `pore_pressure[i]` already incorporates the undrained increment
                // `-(alpha / S_eps) * (theta - prev_theta)` from `apply_undrained_pressure`,
                // so the explicit Darcy step adds only `(dt / S_eps) * flux_div`,
                // while `pressure_rate[i]` reports the total `dp/dt`.
                poro.pressure_rate[i] =
                    darcy::pressure_rate(s_eff, flux_div, poro_cfg.biot_alpha, dtheta_dt);
                flux_rates.push(flux_div / s_eff);
            }
        }
    }

    for (i, &flux_rate) in flux_rates.iter().enumerate().take(nlocal) {
        let p_before = poro.pore_pressure[i];
        if poro_cfg.update_pressure && dt > 0.0 && poro.fixed_pressure[i] == 0.0 {
            poro.pore_pressure[i] = p_before + dt * flux_rate;
        }
        poro.prev_pressure[i] = match poro_cfg.coupling_scheme {
            PoroCouplingScheme::UndrainedExplicit => poro.pore_pressure[i],
            _ => p_before,
        };
        poro.prev_theta[i] = st.theta[i];
    }
}

/// Global PCG iteration count and absolute Euclidean residual norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgReport {
    pub iterations: usize,
    pub residual: f64,
}

/// Failure of the implicit Darcy solve, with the last global residual.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PcgError {
    MaxIterations(PcgReport),
    Breakdown(PcgReport),
    NonFinite(PcgReport),
}

fn stop_darcy(error: PcgError) -> ! {
    panic!("implicit Darcy PCG failed: {error:?}")
}

/// Core Jacobi-preconditioned Conjugate Gradient solver for the symmetric
/// volume-weighted backward-Euler fixed-stress operator:
///
/// ```text
/// V_i * (S_eff_i * x_i - dt * L(x)_i) = rhs_i   (for free local points i)
/// x_i = 0                                        (for fixed/Dirichlet points i)
/// ```
///
/// Returns the increment only on convergence.
#[allow(clippy::too_many_arguments)]
fn solve_implicit_pcg<FSync, FReduce>(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
    dt: f64,
    s_eff_vec: &[f64],
    is_free: &[bool],
    diag: &[f64],
    rhs: Vec<f64>,
    local_b_norm2: f64,
    sync_ghosts: &mut FSync,
    all_reduce_sum: &FReduce,
) -> Result<(Vec<f64>, PcgReport), PcgError>
where
    FSync: FnMut(&mut Atom),
    FReduce: Fn(f64) -> f64,
{
    let nlocal = atoms.nlocal() as usize;
    let delta = table.horizon;
    let b_norm2 = all_reduce_sum(local_b_norm2);
    let mut x = vec![0.0f64; nlocal];
    let mut report = PcgReport {
        iterations: 0,
        residual: b_norm2.sqrt(),
    };
    if !b_norm2.is_finite() {
        return Err(PcgError::NonFinite(report));
    }

    if b_norm2 > 0.0 && dt > 0.0 && poro_cfg.update_pressure {
        let tol = poro_cfg.implicit_tol.max(1.0e-15);
        let tol_sq = tol * tol * b_norm2;
        let max_iters = poro_cfg.implicit_max_iters.max(1);

        let mut r = rhs;
        let mut z = vec![0.0f64; nlocal];
        let mut d = vec![0.0f64; nlocal];
        let mut q = vec![0.0f64; nlocal];
        let mut local_rz = 0.0f64;
        for i in 0..nlocal {
            if is_free[i] && diag[i] > 0.0 {
                z[i] = r[i] / diag[i];
                d[i] = z[i];
                local_rz += r[i] * z[i];
            }
        }
        let mut rz_old = all_reduce_sum(local_rz);

        for iter in 0..max_iters {
            if !rz_old.is_finite() {
                return Err(PcgError::NonFinite(report));
            }
            if rz_old <= 0.0 {
                return Err(PcgError::Breakdown(report));
            }
            report.iterations = iter + 1;

            // Load search direction `d` into `pore_pressure` and sync to ghosts.
            {
                let mut poro = registry.expect_mut::<PeriPoroAtom>("solve_implicit_pcg");
                poro.pore_pressure[..nlocal].copy_from_slice(&d);
            }
            sync_ghosts(atoms);

            // Apply volume-weighted SPD operator q = A * d.
            let mut local_dq = 0.0f64;
            {
                let bond_store = registry.expect::<BondStore>("solve_implicit_pcg");
                let pd = registry.expect::<PeriAtom>("solve_implicit_pcg");
                let poro = registry.expect::<PeriPoroAtom>("solve_implicit_pcg");

                for i in 0..nlocal {
                    if !is_free[i] {
                        q[i] = 0.0;
                        continue;
                    }
                    let c_i = poro.mobility[i];
                    let d_i = d[i];
                    let v_i = pd.volume[i];
                    let mut lap_d = 0.0f64;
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
                            .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
                        if frac <= 0.0 {
                            continue;
                        }
                        let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
                        lap_d += c_ij * (poro.pore_pressure[j] - d_i) / r0 * (frac * v_j);
                    }
                    let q_i = v_i * (s_eff_vec[i] * d_i - dt * lap_d);
                    q[i] = q_i;
                    local_dq += d_i * q_i;
                }
            }

            let dq = all_reduce_sum(local_dq);
            if !dq.is_finite() {
                return Err(PcgError::NonFinite(report));
            }
            if dq <= 0.0 {
                return Err(PcgError::Breakdown(report));
            }
            let alpha_cg = rz_old / dq;
            if !alpha_cg.is_finite() {
                return Err(PcgError::NonFinite(report));
            }
            let mut local_r_norm2 = 0.0f64;
            for i in 0..nlocal {
                if is_free[i] {
                    x[i] += alpha_cg * d[i];
                    r[i] -= alpha_cg * q[i];
                    local_r_norm2 += r[i] * r[i];
                }
            }
            let r_norm2 = all_reduce_sum(local_r_norm2);
            report.residual = r_norm2.sqrt();
            if !r_norm2.is_finite() {
                return Err(PcgError::NonFinite(report));
            }
            if r_norm2 <= tol_sq {
                return Ok((x, report));
            }

            let mut local_rz_new = 0.0f64;
            for i in 0..nlocal {
                if is_free[i] && diag[i] > 0.0 {
                    z[i] = r[i] / diag[i];
                    local_rz_new += r[i] * z[i];
                }
            }
            let rz_new = all_reduce_sum(local_rz_new);
            let beta_cg = rz_new / rz_old;
            if !beta_cg.is_finite() {
                return Err(PcgError::NonFinite(report));
            }
            for i in 0..nlocal {
                if is_free[i] {
                    d[i] = z[i] + beta_cg * d[i];
                }
            }
            rz_old = rz_new;
        }
        return Err(PcgError::MaxIterations(report));
    }

    Ok((x, report))
}

/// Advances `pore_pressure` by one implicit backward-Euler fixed-stress step:
///
/// ```text
/// ((S_eps + S_stab) * I - dt * L) * dp = dt * L(p^n) - alpha * (theta^n - theta^{n-1}) + S_stab * (p^n - p^{n-1})
/// p^{n+1} = p^n + dp
/// ```
///
/// solved matrix-free via Jacobi-preconditioned Conjugate Gradient (PCG) in the
/// volume-weighted symmetric form `V_i * (...)`.
///
/// `sync_ghosts` must forward-communicate `PeriPoroAtom::pore_pressure` to
/// ghost rows (a no-op on single-rank non-periodic domains), and
/// `all_reduce_sum` must sum a scalar across all MPI ranks (identity in serial).
/// Returns the global PCG report or restores the input pressure on failure.
#[allow(clippy::too_many_arguments)]
pub fn step_darcy_pressure_implicit<FSync, FReduce>(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
    dt: f64,
    mut sync_ghosts: FSync,
    all_reduce_sum: FReduce,
) -> Result<PcgReport, PcgError>
where
    FSync: FnMut(&mut Atom),
    FReduce: Fn(f64) -> f64,
{
    let nlocal = atoms.nlocal() as usize;
    let delta = table.horizon;

    let mut p_old = vec![0.0f64; nlocal];
    let mut s_eff_vec = vec![0.0f64; nlocal];
    let mut is_free = vec![false; nlocal];
    let mut diag = vec![0.0f64; nlocal];
    let mut rhs = vec![0.0f64; nlocal];
    let mut local_b_norm2 = 0.0f64;

    {
        let bond_store = registry.expect::<BondStore>("step_darcy_pressure_implicit");
        let pd = registry.expect::<PeriAtom>("step_darcy_pressure_implicit");
        let st = registry.expect::<PeriStateAtom>("step_darcy_pressure_implicit");
        let poro = registry.expect::<PeriPoroAtom>("step_darcy_pressure_implicit");

        if bond_store.bonds.len() >= nlocal && dt > 0.0 && poro_cfg.update_pressure {
            let mut family: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);
            for i in 0..nlocal {
                p_old[i] = poro.pore_pressure[i];
                let (s_eff, s_stab) =
                    effective_storage_on_point(i, atoms, &poro, table, poro_cfg);
                s_eff_vec[i] = s_eff;
                let v_i = pd.volume[i];
                if poro.fixed_pressure[i] != 0.0 || s_eff <= 0.0 || v_i <= 0.0 {
                    continue;
                }
                is_free[i] = true;
                let c_i = poro.mobility[i];
                let p_i = p_old[i];
                family.clear();
                let mut mob_sum = 0.0f64;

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
                        .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
                    if frac <= 0.0 {
                        continue;
                    }
                    let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
                    let wv = frac * v_j;
                    mob_sum += c_ij * wv / r0;
                    family.push((c_ij, poro.pore_pressure[j], r0, wv));
                }

                let flux_div = darcy::flux_divergence(p_i, &family);
                let dtheta = if poro_cfg.couple_dilatation_rate {
                    st.theta[i] - poro.prev_theta[i]
                } else {
                    0.0
                };
                let dp_prev = if s_stab > 0.0 {
                    p_i - poro.prev_pressure[i]
                } else {
                    0.0
                };
                diag[i] = v_i * (s_eff + dt * mob_sum);
                let b_i = v_i * (dt * flux_div - poro_cfg.biot_alpha * dtheta + s_stab * dp_prev);
                rhs[i] = b_i;
                local_b_norm2 += b_i * b_i;
            }
        } else {
            p_old[..nlocal].copy_from_slice(&poro.pore_pressure[..nlocal]);
        }
    }

    let (x, report) = match solve_implicit_pcg(
        atoms,
        registry,
        table,
        state_cfg,
        poro_cfg,
        map,
        dt,
        &s_eff_vec,
        &is_free,
        &diag,
        rhs,
        local_b_norm2,
        &mut sync_ghosts,
        &all_reduce_sum,
    ) {
        Ok(solution) => solution,
        Err(error) => {
            // The search direction temporarily occupies the pressure field.
            registry
                .expect_mut::<PeriPoroAtom>("restore pressure")
                .pore_pressure[..nlocal]
                .copy_from_slice(&p_old);
            sync_ghosts(atoms);
            return Err(error);
        }
    };

    {
        let st = registry.expect::<PeriStateAtom>("step_darcy_pressure_implicit");
        let mut poro = registry.expect_mut::<PeriPoroAtom>("step_darcy_pressure_implicit");
        for i in 0..nlocal {
            let p_before = p_old[i];
            if is_free[i] {
                poro.pore_pressure[i] = p_before + x[i];
                poro.pressure_rate[i] = if dt > 0.0 { x[i] / dt } else { 0.0 };
            } else {
                poro.pore_pressure[i] = p_before;
                poro.pressure_rate[i] = 0.0;
            }
            poro.prev_pressure[i] = p_before;
            poro.prev_theta[i] = st.theta[i];
        }
    }
    sync_ghosts(atoms);

    Ok(report)
}

/// Performs one iterative fixed-stress backward-Euler flow sub-iteration
/// (Kim, Tchelepi & Juanes 2011, Algorithm 1) within a coupled time step
/// `[t^n, t^{n+1}]`:
///
/// ```text
/// ((S_eps + S_stab) * I - dt * L) * dp =
///     dt * L(p^{n+1, k}) - S_eps * (p^{n+1, k} - p^n) - alpha * (theta^{n+1, k} - theta^n)
/// p^{n+1, k+1} = p^{n+1, k} + dp
/// ```
///
/// At convergence (`dp -> 0`), the solution satisfies the exact monolithic
/// backward-Euler Biot fluid mass balance
/// `S_eps * (p^{n+1} - p^n) + alpha * (theta^{n+1} - theta^n) = dt * L(p^{n+1})`
/// for any `S_eps >= 0` (including the exact incompressible-fluid limit
/// `S_eps = 0`) and any `dt > 0`.
///
/// `p_n` and `theta_n` are the committed values at the start of the time step
/// `t^n` (length `>= nlocal`). On entry, `PeriPoroAtom::pore_pressure` holds
/// the current iterate `p^{n+1, k}` (already halo-synced) and
/// `PeriStateAtom::theta` holds the equilibrated dilatation `theta^{n+1, k}`.
/// On exit, `pore_pressure` is updated to `p^{n+1, k+1}` and halo-synced;
/// `prev_pressure` and `prev_theta` are NOT overwritten (the caller commits
/// them once the fixed-stress loop converges).
///
/// Returns `(pcg_iters, max_local_abs_dp)` or panics if PCG fails.
#[allow(clippy::too_many_arguments)]
pub fn fixed_stress_implicit_iteration<FSync, FReduce>(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
    dt: f64,
    p_n: &[f64],
    theta_n: &[f64],
    mut sync_ghosts: FSync,
    all_reduce_sum: FReduce,
) -> (usize, f64)
where
    FSync: FnMut(&mut Atom),
    FReduce: Fn(f64) -> f64,
{
    let nlocal = atoms.nlocal() as usize;
    let delta = table.horizon;

    let mut p_k = vec![0.0f64; nlocal];
    let mut s_eff_vec = vec![0.0f64; nlocal];
    let mut is_free = vec![false; nlocal];
    let mut diag = vec![0.0f64; nlocal];
    let mut rhs = vec![0.0f64; nlocal];
    let mut local_b_norm2 = 0.0f64;

    {
        let bond_store = registry.expect::<BondStore>("fixed_stress_implicit_iteration");
        let pd = registry.expect::<PeriAtom>("fixed_stress_implicit_iteration");
        let st = registry.expect::<PeriStateAtom>("fixed_stress_implicit_iteration");
        let poro = registry.expect::<PeriPoroAtom>("fixed_stress_implicit_iteration");

        if bond_store.bonds.len() >= nlocal && dt > 0.0 && poro_cfg.update_pressure {
            let mut family: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);
            for i in 0..nlocal {
                p_k[i] = poro.pore_pressure[i];
                let (s_eff, _) = effective_storage_on_point(i, atoms, &poro, table, poro_cfg);
                s_eff_vec[i] = s_eff;
                let v_i = pd.volume[i];
                if poro.fixed_pressure[i] != 0.0 || s_eff <= 0.0 || v_i <= 0.0 {
                    continue;
                }
                is_free[i] = true;
                let c_i = poro.mobility[i];
                let p_i = p_k[i];
                family.clear();
                let mut mob_sum = 0.0f64;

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
                        .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
                    if frac <= 0.0 {
                        continue;
                    }
                    let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
                    let wv = frac * v_j;
                    mob_sum += c_ij * wv / r0;
                    family.push((c_ij, poro.pore_pressure[j], r0, wv));
                }

                let flux_div = darcy::flux_divergence(p_i, &family);
                let s_eps = poro.storage[i];
                let dtheta = if poro_cfg.couple_dilatation_rate {
                    st.theta[i] - theta_n[i]
                } else {
                    0.0
                };
                diag[i] = v_i * (s_eff + dt * mob_sum);
                let b_i = v_i
                    * (dt * flux_div
                        - s_eps * (p_i - p_n[i])
                        - poro_cfg.biot_alpha * dtheta);
                rhs[i] = b_i;
                local_b_norm2 += b_i * b_i;
            }
        } else {
            p_k[..nlocal].copy_from_slice(&poro.pore_pressure[..nlocal]);
        }
    }

    let (x, report) = match solve_implicit_pcg(
        atoms,
        registry,
        table,
        state_cfg,
        poro_cfg,
        map,
        dt,
        &s_eff_vec,
        &is_free,
        &diag,
        rhs,
        local_b_norm2,
        &mut sync_ghosts,
        &all_reduce_sum,
    ) {
        Ok(solution) => solution,
        Err(error) => {
            // The search direction temporarily occupies the pressure field.
            registry
                .expect_mut::<PeriPoroAtom>("restore pressure")
                .pore_pressure[..nlocal]
                .copy_from_slice(&p_k);
            sync_ghosts(atoms);
            stop_darcy(error)
        }
    };

    let mut max_dp = 0.0f64;
    {
        let mut poro = registry.expect_mut::<PeriPoroAtom>("fixed_stress_implicit_iteration");
        for i in 0..nlocal {
            if is_free[i] {
                poro.pore_pressure[i] = p_k[i] + x[i];
                poro.pressure_rate[i] = if dt > 0.0 {
                    (poro.pore_pressure[i] - p_n[i]) / dt
                } else {
                    0.0
                };
                max_dp = max_dp.max(x[i].abs());
            } else {
                poro.pore_pressure[i] = p_k[i];
                poro.pressure_rate[i] = 0.0;
            }
        }
    }
    sync_ghosts(atoms);

    (report.iterations, max_dp)
}

/// Computes the minimum critical explicit forward-Euler Darcy time step across
/// all local points using raw per-point `storage` (`S_eps`) via [`darcy::stable_dt`].
///
/// For fixed-stress schemes where `S_eff = S_eps + alpha^2 / K_stab`, use
/// [`compute_stable_dt_for_config`].
pub fn compute_stable_dt(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    map: &TagIndex,
) -> f64 {
    compute_stable_dt_for_config(
        atoms,
        pd,
        poro,
        bond_store,
        table,
        state_cfg,
        &PoroConfig::default(),
        map,
    )
}

/// Computes the minimum critical explicit forward-Euler Darcy time step across
/// all local points using [`effective_storage_on_point`] for `poro_cfg`.
///
/// Returns `f64::INFINITY` for [`PoroCouplingScheme::FixedStressImplicit`]
/// (unconditionally stable backward-Euler Darcy step) or if no local points
/// have positive mobility.
#[allow(clippy::too_many_arguments)]
pub fn compute_stable_dt_for_config(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &PeriPoroAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    map: &TagIndex,
) -> f64 {
    if poro_cfg.coupling_scheme == PoroCouplingScheme::FixedStressImplicit {
        return f64::INFINITY;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal {
        return f64::INFINITY;
    }
    let delta = table.horizon;
    let mut family: Vec<(f64, f64, f64)> = Vec::with_capacity(256);
    let mut dt_min = f64::INFINITY;

    for i in 0..nlocal {
        let (s_eff, _) = effective_storage_on_point(i, atoms, poro, table, poro_cfg);
        if s_eff <= 0.0 {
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
                .fraction_for_volume(r0, delta, v_j, state_cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let c_ij = darcy::harmonic_mobility(c_i, poro.mobility[j]);
            family.push((c_ij, r0, frac * v_j));
        }
        dt_min = dt_min.min(darcy::stable_dt(s_eff, &family));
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
    match cfg.coupling_scheme {
        PoroCouplingScheme::FixedStressExplicit | PoroCouplingScheme::FixedStressImplicit => {
            assert!(
                cfg.storage >= 0.0,
                "[peri_poro] storage must be non-negative for fixed-stress coupling"
            );
            assert!(
                cfg.storage > 0.0 || (cfg.couple_dilatation_rate && cfg.biot_alpha > 0.0),
                "[peri_poro] storage == 0 requires couple_dilatation_rate = true and biot_alpha > 0"
            );
        }
        PoroCouplingScheme::DrainedExplicit | PoroCouplingScheme::UndrainedExplicit => {
            assert!(cfg.storage > 0.0, "[peri_poro] storage must be positive");
        }
    }
    assert!(cfg.viscosity > 0.0, "[peri_poro] viscosity must be positive");
    assert!(
        cfg.biot_alpha >= 0.0,
        "[peri_poro] biot_alpha must be non-negative"
    );
    if let Some(k_stab) = cfg.stabilization_modulus {
        assert!(
            k_stab > 0.0,
            "[peri_poro] stabilization_modulus must be positive"
        );
    }

    let mut poro = registry.expect_mut::<PeriPoroAtom>("init_poro_fields");
    let nlocal = atoms.nlocal() as usize;
    let k0 = cfg.permeability.eval(0.0);
    let c0 = if table.horizon > 0.0 {
        darcy::micro_mobility(k0, cfg.viscosity, table.horizon, cfg.dim)
    } else {
        0.0
    };

    for i in 0..nlocal {
        if poro.storage[i] <= 0.0 && poro.reference_moment[i] <= 0.0 {
            poro.storage[i] = cfg.storage;
            poro.pore_pressure[i] = cfg.initial_pressure;
            poro.prev_pressure[i] = cfg.initial_pressure;
            poro.mobility[i] = c0;
            poro.pressure_rate[i] = 0.0;
            poro.prev_theta[i] = 0.0;
            poro.reference_moment[i] = 0.0;
            poro.fluid_flux[i] = [0.0; 3];
            poro.flux_divergence[i] = 0.0;
        }
    }
}

/// Neighbor-stage system: once `soil_peri_state` reference families are built,
/// computes the globally reduced bulk discrete Darcy horizon moment and
/// initializes [`PeriPoroAtom::reference_moment`] and [`PeriPoroAtom::mobility`].
///
/// Idempotent: runs once per simulation after families appear in [`BondStore`].
/// A resumed checkpoint keeps its moment, which belongs to the undamaged family.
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
    let restored = poro.reference_moment[..nlocal].iter().any(|&j| j > 0.0);
    if comm.all_reduce_sum_f64(f64::from(u8::from(restored))) > 0.0 {
        poro_state.norm_initialized = true;
        return;
    }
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
/// current dilatation `theta` and [`PoroConfig::permeability`], and for
/// [`PoroCouplingScheme::UndrainedExplicit`] updates `pore_pressure` to the
/// undrained pressure at frozen fluid content before `peri_state_ghost_sync`.
pub fn poro_update_mobility(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<PoroConfig>,
) {
    let st = registry.expect::<PeriStateAtom>("poro_update_mobility");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("poro_update_mobility");
    let nlocal = atoms.nlocal() as usize;
    update_poro_mobility(nlocal, &st, &mut poro, &table, &cfg);
    apply_undrained_pressure(nlocal, &st, &mut poro, &cfg);
}

/// Update system (`Force`): adds the Biot effective-stress pore-pressure force
/// to `Atom::force` with periodic minimum-image wrapping.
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

/// Update system (`PostForce`): advances pore pressure over `Atom::dt` using
/// the configured [`PoroCouplingScheme`] (explicit forward Euler or implicit
/// backward-Euler PCG) and evaluates per-point Darcy fluid flux.
#[allow(clippy::too_many_arguments)]
pub fn poro_darcy_update(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    topo: Res<CommTopology>,
    mut buffers: ResMut<CommBuffers>,
) {
    let map = tag_index_map(&atoms);
    let dt = atoms.dt;
    if poro_cfg.coupling_scheme == PoroCouplingScheme::FixedStressImplicit {
        let mut pool = std::mem::take(&mut buffers.forward_scratch);
        step_darcy_pressure_implicit(
            &mut atoms,
            &registry,
            &table,
            &state_cfg,
            &poro_cfg,
            &map,
            dt,
            |atoms_mut| {
                forward_comm_overlap(
                    atoms_mut,
                    &registry,
                    &topo,
                    &**comm,
                    &mut pool,
                    &mut |_| {},
                );
            },
            |val| comm.all_reduce_sum_f64(val),
        )
        .unwrap_or_else(|error| stop_darcy(error));
        forward_comm_overlap(
            &mut atoms,
            &registry,
            &topo,
            &**comm,
            &mut pool,
            &mut |_| {},
        );
        buffers.forward_scratch = pool;
        let bond_store = registry.expect::<BondStore>("poro_darcy_update");
        let pd = registry.expect::<PeriAtom>("poro_darcy_update");
        let mut poro = registry.expect_mut::<PeriPoroAtom>("poro_darcy_update");
        compute_fluid_flux_in_domain(
            &atoms,
            &pd,
            &mut poro,
            &bond_store,
            &table,
            &state_cfg,
            &domain,
            &map,
        );
    } else {
        let bond_store = registry.expect::<BondStore>("poro_darcy_update");
        let pd = registry.expect::<PeriAtom>("poro_darcy_update");
        let st = registry.expect::<PeriStateAtom>("poro_darcy_update");
        let mut poro = registry.expect_mut::<PeriPoroAtom>("poro_darcy_update");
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
            dt,
        );
    }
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
        let cfg = Config::load::<PoroConfig>(app, "peri_poro");
        soil_peri_atom::declare_dimension(app, "peri_poro", cfg.dim.n());
        let planar = app
            .get_resource_ref::<PeriMaterialTable>()
            .and_then(|t| t.planar);
        assert!(
            planar != Some(PlaneCondition::Stress),
            "[peri_poro] supports 2-D runs in plane strain only"
        );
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
/// Pairs with [`soil_peri_state::PeriStateDataPlugin`] for rigid-skeleton pore-pressure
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
/// [`soil_peri_state::PeriStatePlugin`], and explicit nonlocal Darcy diffusion.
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
        let dim = app.get_resource_ref::<PoroConfig>().map_or(3, |c| c.dim.n());
        soil_peri_atom::declare_mechanics(app, "peri_poro", dim);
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

#[cfg(test)]
mod tests {
    use super::*;
    use soil_peri_atom::{PartialVolumeScheme, PeriMaterial};
    use soil_core::BondEntry;

    fn make_1d_center_and_neighbors(
        dx: f64,
        vol: f64,
    ) -> (
        Atom,
        PeriAtom,
        PeriStateAtom,
        PeriPoroAtom,
        BondStore,
        PeriMaterialTable,
    ) {
        let mut atoms = Atom::new();
        let registry = AtomDataRegistry::new();
        let mut pd = PeriAtom::new();
        let mut st = PeriStateAtom::new();
        let mut poro = PeriPoroAtom::new();
        let mut bond_store = BondStore::new();

        // 7 points along x: ix = -3..=3, centre is index 3 (x = 0).
        for (idx, ix) in (-3i32..=3).enumerate() {
            let x = (ix as f64) * dx;
            let tag = (idx + 1) as u32;
            soil_core::ParticleStore::new(&mut atoms, &registry)
                .push_default_local(tag as u64)
                .unwrap();
            atoms.tag[idx] = tag;
            atoms.atom_type[idx] = 0;
            atoms.pos[idx] = [x as soil_core::Real, 0.0, 0.0];
            pd.ref_pos.push([x, 0.0, 0.0]);
            pd.volume.push(vol);
            pd.n0.push(0.0);
            pd.damage.push(0.0);
            st.theta.push(0.0);
            st.weighted_volume.push(1.0);
            st.surface_dilatation.push(1.0);
            st.surface_deviatoric.push(1.0);
            st.surface_directional.push([1.0; 3]);
            poro.pore_pressure.push(x * x);
            poro.storage.push(1.0e-8);
            poro.mobility.push(1.0);
            poro.pressure_rate.push(0.0);
            poro.prev_theta.push(0.0);
            poro.prev_pressure.push(x * x);
            poro.fixed_pressure.push(0.0);
            poro.reference_moment.push(0.0);
            poro.fluid_flux.push([0.0; 3]);
            poro.flux_divergence.push(0.0);
            bond_store.bonds.push(Vec::new());
        }

        // Connect centre (idx = 3) to all other 6 points (r0 = dx, 2*dx, 3*dx).
        for j in 0..7 {
            if j == 3 {
                continue;
            }
            let r0 = (pd.ref_pos[j][0] - pd.ref_pos[3][0]).abs();
            bond_store.bonds[3].push(BondEntry {
                partner_tag: atoms.tag[j],
                bond_type: BOND_INTACT,
                r0,
            });
        }

        let table = PeriMaterialTable {
            horizon: 2.0 * dx,
            materials: vec![PeriMaterial {
                name: "mat".to_string(),
                density: 1000.0,
                youngs_mod: 1.25e9,
                poisson_ratio: 0.25,
                bulk_modulus: 1.0e9,
                shear_modulus: 0.5e9,
                micromodulus: 1.0,
                critical_stretch: f64::INFINITY,
            }],
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        };

        (atoms, pd, st, poro, bond_store, table)
    }

    #[test]
    fn partial_volume_linear_is_dim_aware_in_1d_2d_and_unchanged_in_3d() {
        let dx = 1.0e-3;
        let delta = 2.0 * dx;

        // 1-D: V = dx = 1e-3, dim = 1 => dx_eff = 1e-3.
        // r0 = dx => frac = 1.0, r0 = 2*dx => frac = 0.5, r0 = 3*dx => frac = 0.0.
        let (atoms_1d, pd_1d, st_1d, mut poro_1d, bs_1d, table_1d) =
            make_1d_center_and_neighbors(dx, dx);
        let map_1d = tag_index_map(&atoms_1d);
        let cfg_1d = StateConfig {
            partial_volume: PartialVolumeScheme::Linear,
            dim: 1,
            ..StateConfig::default()
        };
        let j_1d = discrete_moment_on_point(3, &pd_1d, &bs_1d, &table_1d, &cfg_1d, &map_1d);
        // Expected: 2 * (dx * 1.0 + 2*dx * 0.5) * V = 4 * dx * V = 4 * dx^2.
        let expected_j_1d = 4.0 * dx * dx;
        assert!(
            (j_1d - expected_j_1d).abs() < 1e-18,
            "1-D discrete moment mismatch: got {j_1d}, expected {expected_j_1d}"
        );

        // Under wrong 3-D spacing on 1-D volume (V.cbrt() = 0.1 >> delta), r0 = 3*dx gets non-zero weight!
        let cfg_wrong_3d = StateConfig {
            partial_volume: PartialVolumeScheme::Linear,
            dim: 3,
            ..StateConfig::default()
        };
        let j_wrong = discrete_moment_on_point(3, &pd_1d, &bs_1d, &table_1d, &cfg_wrong_3d, &map_1d);
        assert!(
            (j_wrong - expected_j_1d).abs() > 0.25 * expected_j_1d,
            "3-D spacing on 1-D volume should differ strongly from exact 1-D moment"
        );

        // Verify fluid flux divergence and Biot pore-pressure force also use dim = 1.
        let domain = Domain::new();
        compute_fluid_flux_in_domain(
            &atoms_1d,
            &pd_1d,
            &mut poro_1d,
            &bs_1d,
            &table_1d,
            &cfg_1d,
            &domain,
            &map_1d,
        );
        // p(x) = x^2 => (p_j - p_i)/r0 = r0, so L(p)_i = c * J_i = 4 * dx^2.
        assert!(
            (poro_1d.flux_divergence[3] - expected_j_1d).abs() < 1e-18,
            "1-D flux divergence mismatch: got {}, expected {expected_j_1d}",
            poro_1d.flux_divergence[3]
        );

        // Asymmetric pressure gradient to test Biot effective-stress force with dim = 1.
        poro_1d.pore_pressure[5] = 2.0e6; // r0 = 2*dx (frac = 0.5)
        poro_1d.pore_pressure[6] = 9.0e6; // r0 = 3*dx (frac = 0.0; must not contribute!)
        let poro_cfg = PoroConfig {
            dim: Dim::One,
            ..PoroConfig::default()
        };
        let f_with_3dx = poro_force_on_point_in_domain(
            3, &atoms_1d, &pd_1d, &st_1d, &poro_1d, &bs_1d, &table_1d, &cfg_1d, &poro_cfg, &domain,
            &map_1d,
        );
        poro_1d.pore_pressure[6] = 0.0;
        let f_without_3dx = poro_force_on_point_in_domain(
            3, &atoms_1d, &pd_1d, &st_1d, &poro_1d, &bs_1d, &table_1d, &cfg_1d, &poro_cfg, &domain,
            &map_1d,
        );
        assert_eq!(
            f_with_3dx, f_without_3dx,
            "r0 = 3*dx neighbour must carry zero weight under dim=1 Linear partial volume"
        );

        // 2-D: V = dx^2 = 1e-6, dim = 2 => dx_eff = sqrt(V) = 1e-3.
        let (atoms_2d, pd_2d, _, _, bs_2d, table_2d) =
            make_1d_center_and_neighbors(dx, dx * dx);
        let map_2d = tag_index_map(&atoms_2d);
        let cfg_2d = StateConfig {
            partial_volume: PartialVolumeScheme::Linear,
            dim: 2,
            ..StateConfig::default()
        };
        let j_2d = discrete_moment_on_point(3, &pd_2d, &bs_2d, &table_2d, &cfg_2d, &map_2d);
        let expected_j_2d = 4.0 * dx * (dx * dx);
        assert!(
            (j_2d - expected_j_2d).abs() < 1e-21,
            "2-D discrete moment mismatch: got {j_2d}, expected {expected_j_2d}"
        );

        // 3-D: V = dx^3 = 1e-9, dim = 3 (default) => unchanged 3-D behavior.
        let (atoms_3d, pd_3d, _, _, bs_3d, table_3d) =
            make_1d_center_and_neighbors(dx, dx * dx * dx);
        let map_3d = tag_index_map(&atoms_3d);
        let cfg_3d = StateConfig::default();
        assert_eq!(cfg_3d.dim, 3);
        let j_3d = discrete_moment_on_point(3, &pd_3d, &bs_3d, &table_3d, &cfg_3d, &map_3d);
        let expected_j_3d = 4.0 * dx * (dx * dx * dx);
        assert!(
            (j_3d - expected_j_3d).abs() < 1e-24,
            "3-D discrete moment mismatch: got {j_3d}, expected {expected_j_3d}"
        );
        assert!((delta - 2.0 * dx).abs() < 1e-18);
    }
}
