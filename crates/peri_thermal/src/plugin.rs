//! GRASS plugin wiring for bond-based peridynamic heat conduction.
//!
//! [`PeriThermalPlugin`] attaches nonlocal bond-based heat conduction to a
//! SOIL/GRASS peridynamics simulation:
//!
//! - [`PeriThermalAtom`] registers per-point SoA columns (`temperature`,
//!   `conductivity`, `heat_capacity`, `heat_source`, `heat_rate`,
//!   `surface_correction`) as SOIL [`AtomData`].
//! - [`ThermalConfig`] deserializes the `[peri_thermal]` TOML section,
//!   including spatial dimension, default thermal properties, surface
//!   correction toggle, optional timestep override, and
//!   `[[peri_thermal.fixed_layers]]` volumetric boundary conditions.
//! - [`build_thermal_families`] builds (or reuses an existing) reference
//!   peridynamic family in SOIL's [`BondStore`] and computes axis-wise surface
//!   correction factors via [`crate::boundary::correction_factors`].
//! - [`thermal_update_properties`] evaluates any configured temperature-dependent
//!   [`ConductivityLaw`] (via [`update_thermal_conductivity`] /
//!   [`update_conductivity_from_temperature`]) and [`EigenstrainHook`] before
//!   ghost sync.
//! - [`thermal_ghost_sync`] enforces [`FixedLayer`] boundaries on local points
//!   and synchronizes `#[forward]` thermal fields to ghost rows.
//! - [`thermal_heat_rate`] evaluates the nonlocal volumetric heat rate density
//!   using [`crate::kernel::micro_conductivity`],
//!   [`crate::kernel::harmonic_conductivity`], [`crate::kernel::pair_rate`],
//!   and [`crate::boundary::bond_correction`].
//! - [`thermal_integrate`] performs an explicit forward-Euler temperature
//!   update (double-buffered via `heat_rate` to preserve exact pairwise
//!   antisymmetry and discrete energy conservation) and reapplies
//!   [`FixedLayer`] boundaries.
//! - [`plane_crossing_heat_flux`] evaluates the discrete nonlocal heat flow
//!   rate crossing an axis-aligned plane `x_axis = cut`.

use std::collections::HashSet;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriMaterialTable};
use serde::de::{self, Deserializer, Visitor};
use serde::Deserialize;
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondEntry, BondStore, CommBuffers,
    CommResource, CommState, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet,
    RunConfig, ScheduleSetupSet,
};
use soil_derive::AtomData;

use crate::boundary::{
    bond_correction, correction_factors, FixedLayer, FixedLayerTable, FluxLayer,
};
use crate::kernel::{
    harmonic_conductivity, micro_conductivity, pair_rate, stable_dt, ConductivityLaw, Dim,
};
use crate::ortho::{
    ortho_correction_factors, ortho_pair_micro_conductivity, OrthotropicConductivity,
};

pub use crate::thermo_mech::{
    bond_thermal_force_on_point, bond_thermal_force_on_point_in_domain,
    bond_thermal_mechanical_force, compute_inelastic_dilatation,
    compute_inelastic_dilatation_in_domain, state_thermal_force_on_point,
    state_thermal_force_on_point_in_domain, state_thermal_mechanical_force,
    sync_state_thermal_stretch, thermal_inelastic_dilatation, thermal_inelastic_ghost_sync,
    thermo_bond_force_and_breakage_on_point_in_domain, PeriBondThermoMechPlugin,
    PeriThermoMechPlugin,
};

/// `bond_type` value of an intact bond that participates in heat conduction.
/// Matches `peri_bond::BOND_INTACT` and `peri_state::BOND_INTACT`.
pub const BOND_INTACT: u32 = 0;

// ── Configuration ─────────────────────────────────────────────────────────────

fn default_dim() -> Dim {
    Dim::Three
}

fn default_conductivity() -> f64 {
    1.0
}

fn default_initial_temperature() -> f64 {
    300.0
}

fn default_true() -> bool {
    true
}

fn deserialize_dim<'de, D>(deserializer: D) -> Result<Dim, D::Error>
where
    D: Deserializer<'de>,
{
    struct DimVisitor;

    impl<'de> Visitor<'de> for DimVisitor {
        type Value = Dim;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("1, 2, 3, or one of \"one\", \"two\", \"three\", \"1d\", \"2d\", \"3d\"")
        }

        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            match v {
                1 => Ok(Dim::One),
                2 => Ok(Dim::Two),
                3 => Ok(Dim::Three),
                other => Err(E::custom(format!("unsupported thermal dimension {other}; expected 1, 2, or 3"))),
            }
        }

        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            match v {
                1 => Ok(Dim::One),
                2 => Ok(Dim::Two),
                3 => Ok(Dim::Three),
                other => Err(E::custom(format!("unsupported thermal dimension {other}; expected 1, 2, or 3"))),
            }
        }

        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            match v.to_ascii_lowercase().as_str() {
                "1" | "1d" | "one" => Ok(Dim::One),
                "2" | "2d" | "two" => Ok(Dim::Two),
                "3" | "3d" | "three" => Ok(Dim::Three),
                other => Err(E::custom(format!(
                    "unsupported thermal dimension '{other}'; expected 1, 2, 3, \"one\", \"two\", or \"three\""
                ))),
            }
        }
    }

    deserializer.deserialize_any(DimVisitor)
}

/// The `[peri_thermal]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
pub struct ThermalConfig {
    /// Spatial dimension for micro-conductivity scaling (`1`, `2`, or `3`).
    #[serde(default = "default_dim", deserialize_with = "deserialize_dim")]
    pub dim: Dim,
    /// Default uniform thermal conductivity `k` [W/(m*K)].
    #[serde(default = "default_conductivity")]
    pub conductivity: f64,
    /// Optional 3-D orthotropic principal thermal conductivities `[k_x, k_y, k_z]` [W/(m*K)]
    /// (`conductivity_ortho = [kx, ky, kz]` or `[peri_thermal.conductivity_ortho]`).
    /// When `Some`, activates the 3-D directional orthotropic micro-conductivity
    /// kernel and axis-wise orthotropic surface correction in [`crate::ortho`]
    /// (requires `dim = 3`).
    #[serde(default)]
    pub conductivity_ortho: Option<OrthotropicConductivity>,
    /// Optional temperature-dependent conductivity law `k(T)` (`[peri_thermal.conductivity_law]`).
    /// When `Some`, evaluated at every point's local temperature in `PreForce`
    /// before ghost synchronization. When `None`, per-point `conductivity`
    /// initialized from [`Self::conductivity`] (or set by user setup systems) is kept.
    #[serde(default)]
    pub conductivity_law: Option<ConductivityLaw>,
    /// Specific heat capacity `c_p` [J/(kg*K)], multiplied by the point's
    /// material density `rho` from [`PeriMaterialTable`] to obtain volumetric
    /// heat capacity `rho * c_p`. Ignored if `heat_capacity` is set.
    #[serde(default)]
    pub specific_heat: Option<f64>,
    /// Volumetric heat capacity `rho * c` [J/(m^3*K)]. Takes precedence over
    /// `specific_heat` when both are provided.
    #[serde(default)]
    pub heat_capacity: Option<f64>,
    /// Default uniform initial temperature `T_0` \[K\].
    #[serde(default = "default_initial_temperature")]
    pub initial_temperature: f64,
    /// Stress-free reference temperature `T_ref` \[K\] for thermal expansion
    /// `dT = T - T_ref`. Defaults to [`Self::initial_temperature`] when `None`.
    #[serde(default)]
    pub reference_temperature: Option<f64>,
    /// Linear coefficient of thermal expansion `alpha` [1/K] used by
    /// thermo-mechanical coupling plugins.
    #[serde(default)]
    pub thermal_expansion: f64,
    /// Uniform prescribed isotropic eigenstrain (dimensionless; negative for
    /// shrinkage, positive for swelling) applied at initialization. Can be
    /// overridden dynamically via [`EigenstrainHook`] or per-point writes to
    /// [`PeriThermalAtom::eigenstrain`].
    #[serde(default)]
    pub eigenstrain: f64,
    /// Whether [`thermal_integrate`] advances point temperatures each step
    /// (default `true`). Set `false` to hold a prescribed temperature field
    /// fixed during quasi-static thermo-mechanical solves.
    #[serde(default = "default_true")]
    pub update_temperature: bool,
    /// Enable axis-wise surface correction from [`crate::boundary`].
    #[serde(default)]
    pub surface_correction: bool,
    /// Optional explicit thermal timestep override \[s\]. When `None`, the
    /// update uses `Atom::dt` (falling back to `[run].dt` if `Atom::dt <= 0`).
    #[serde(default)]
    pub dt: Option<f64>,
    /// Volumetric fixed-temperature boundary layers (`[[peri_thermal.fixed_layers]]`).
    #[serde(default)]
    pub fixed_layers: Vec<FixedLayer>,
    /// Volumetric inward heat-flux boundary layers (`[[peri_thermal.flux_layers]]`).
    #[serde(default)]
    pub flux_layers: Vec<FluxLayer>,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            dim: default_dim(),
            conductivity: default_conductivity(),
            conductivity_ortho: None,
            conductivity_law: None,
            specific_heat: None,
            heat_capacity: None,
            initial_temperature: default_initial_temperature(),
            reference_temperature: None,
            thermal_expansion: 0.0,
            eigenstrain: 0.0,
            update_temperature: true,
            surface_correction: false,
            dt: None,
            fixed_layers: Vec::new(),
            flux_layers: Vec::new(),
        }
    }
}

impl ThermalConfig {
    /// Evaluates thermal conductivity `k(t)` [W/(m*K)] according to
    /// `self.conductivity_law` when configured, or returns `self.conductivity`.
    #[inline]
    pub fn conductivity_at(&self, t: f64) -> f64 {
        if let Some(law) = &self.conductivity_law {
            law.eval(t)
        } else {
            assert!(
                self.conductivity >= 0.0 && self.conductivity.is_finite(),
                "peri_thermal.conductivity must be non-negative and finite; got {}",
                self.conductivity
            );
            self.conductivity
        }
    }

    /// Resolves the active explicit thermal timestep \[s\], using `self.dt` if
    /// set, otherwise the current `[run]` stage `dt` (falling back to
    /// `atoms.dt`).
    #[inline]
    pub fn active_dt(&self, atoms: &Atom, run_config: &RunConfig) -> f64 {
        self.dt.unwrap_or_else(|| {
            let stage_dt = run_config.current_stage(0).dt;
            if stage_dt > 0.0 {
                stage_dt
            } else {
                atoms.dt
            }
        })
    }

    /// Returns the stress-free reference temperature `T_ref` \[K\].
    #[inline]
    pub fn ref_temperature(&self) -> f64 {
        self.reference_temperature
            .unwrap_or(self.initial_temperature)
    }

    /// Resolves the volumetric heat capacity `rho * c` [J/(m^3*K)] for a point
    /// whose material has mass density `density` [kg/m^3].
    pub fn volumetric_heat_capacity(&self, density: f64) -> f64 {
        let rc = if let Some(hc) = self.heat_capacity {
            hc
        } else if let Some(cp) = self.specific_heat {
            density * cp
        } else {
            density.max(1.0)
        };
        assert!(
            rc > 0.0 && rc.is_finite(),
            "peri_thermal volumetric heat capacity must be positive and finite, got {rc}"
        );
        rc
    }
}

// ── Per-point data ────────────────────────────────────────────────────────────

/// Per-point thermal data registered as a SOIL [`AtomData`] column.
///
/// Columns marked `#[forward]` are synchronized to ghost rows by
/// [`thermal_ghost_sync`] before each heat-rate evaluation so cross-rank bonds
/// see up-to-date partner temperatures, conductivities, and surface correction
/// factors.
#[derive(AtomData)]
pub struct PeriThermalAtom {
    /// Point temperature `T` \[K\].
    #[forward]
    pub temperature: Vec<f64>,
    /// Point thermal conductivity `k` [W/(m*K)].
    #[forward]
    pub conductivity: Vec<f64>,
    /// Per-point principal 3-D orthotropic thermal conductivities `[k_x, k_y, k_z]`
    /// [W/(m*K)], forwarded to ghost rows for cross-rank orthotropic bonds.
    #[forward]
    pub conductivity_ortho: Vec<[f64; 3]>,
    /// Point volumetric heat capacity `rho * c` [J/(m^3*K)].
    pub heat_capacity: Vec<f64>,
    /// Volumetric heat source `q` [W/m^3].
    pub heat_source: Vec<f64>,
    /// Volumetric conductive heat rate density `q_dot` [W/m^3] evaluated at
    /// the current step.
    pub heat_rate: Vec<f64>,
    /// Axis-wise surface correction factors `[f_x, f_y, f_z]`.
    #[forward]
    pub surface_correction: Vec<[f64; 3]>,
    /// Per-point prescribed isotropic eigenstrain (negative for shrinkage,
    /// positive for swelling; dimensionless).
    #[forward]
    pub eigenstrain: Vec<f64>,
    /// Per-point inelastic dilatation `theta_inel` computed for ordinary
    /// state-based thermo-mechanical coupling.
    #[forward]
    pub inelastic_theta: Vec<f64>,
}

impl Default for PeriThermalAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriThermalAtom {
    /// Creates an empty thermal column set; rows are appended by SOIL's
    /// `ParticleStore` as points are inserted.
    pub fn new() -> Self {
        Self {
            temperature: Vec::new(),
            conductivity: Vec::new(),
            conductivity_ortho: Vec::new(),
            heat_capacity: Vec::new(),
            heat_source: Vec::new(),
            heat_rate: Vec::new(),
            surface_correction: Vec::new(),
            eigenstrain: Vec::new(),
            inelastic_theta: Vec::new(),
        }
    }
}

/// Callback signature for dynamic per-point eigenstrain (e.g. prescribed
/// shrinkage or swelling) evaluation.
///
/// Arguments are `(point_index, ref_pos, temperature)` and the return value is
/// the isotropic eigenstrain `eps_eig` at that point (negative for shrinkage).
pub type EigenstrainCallback = Box<dyn Fn(usize, [f64; 3], f64) -> f64 + Send + Sync>;

/// Optional pluggable hook resource for prescribing per-point isotropic
/// eigenstrain dynamically in `PreForce` before ghost synchronization.
///
/// [`PeriThermalPlugin`] inserts a no-op default hook. Simulations or external
/// crates may overwrite it with `app.add_resource(EigenstrainHook::new(...))`
/// to prescribe arbitrary space- or temperature-dependent shrinkage.
#[derive(Default)]
pub struct EigenstrainHook {
    /// Optional per-point callback `(i, ref_pos, temperature) -> eigenstrain`.
    pub callback: Option<EigenstrainCallback>,
}

impl EigenstrainHook {
    /// Creates an active eigenstrain hook from a closure or function pointer.
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(usize, [f64; 3], f64) -> f64 + Send + Sync + 'static,
    {
        Self {
            callback: Some(Box::new(f)),
        }
    }
}

/// Runtime state resource owned by [`PeriThermalPlugin`].
#[derive(Clone, Debug, Default)]
pub struct PeriThermalState {
    /// Whether reference thermal families and surface correction factors have
    /// been initialized.
    pub families_initialized: bool,
    /// Precomputed flat SoA lookup table for allocation-free [`FixedLayer`]
    /// enforcement (both constant and mirror-image Dirichlet collars, including
    /// cross-rank ghost mirror partners).
    pub fixed_layer_table: FixedLayerTable,
    /// Whether [`Self::fixed_layer_table`] has been built for the current local
    /// and ghost point layout.
    pub fixed_layer_table_ready: bool,
    /// Collective flag: `true` if any MPI rank has at least one
    /// [`crate::boundary::FixedLayerMode::Mirror`] collar point whose interior
    /// mirror partner is a cross-rank ghost (`mirror_idx >= nlocal`).
    pub any_rank_has_ghost_mirror: bool,
    /// Number of dynamic [`Self::fixed_layer_table`] rebuilds executed after
    /// SOIL [`soil_core::borders`] full rebuilds.
    pub fixed_layer_rebuilds: u64,
}

// ── Tag lookup ────────────────────────────────────────────────────────────────

/// Direct-address `tag -> row index` table over local and ghost rows.
///
/// Matches the SoA-friendly lookup design used in `peri_state`: peridynamic
/// lattice tags are dense, so one `Vec<i32>` avoids per-bond hashing in hot
/// loops.
#[derive(Default)]
pub struct ThermalTagIndex {
    table: Vec<i32>,
}

impl ThermalTagIndex {
    /// Builds the tag index table from the current atom rows (locals + ghosts).
    pub fn build(atoms: &Atom) -> Self {
        let mut index = Self::default();
        index.rebuild(atoms);
        index
    }

    /// Rebuilds the tag index table in place, reusing the backing buffer so
    /// steady-state steps perform zero heap allocations.
    pub fn rebuild(&mut self, atoms: &Atom) {
        let ntotal = atoms.len();
        let mut max_tag = 0u32;
        for idx in 0..ntotal {
            max_tag = max_tag.max(atoms.tag[idx]);
        }
        let needed = if ntotal == 0 { 0 } else { max_tag as usize + 1 };
        if self.table.len() < needed {
            self.table.resize(needed, -1);
        }
        self.table.fill(-1);
        for idx in 0..ntotal {
            self.table[atoms.tag[idx] as usize] = idx as i32;
        }
    }

    /// Returns the row index of `tag`, or `None` if not present on this rank.
    #[inline]
    pub fn get(&self, tag: u32) -> Option<usize> {
        match self.table.get(tag as usize) {
            Some(&i) if i >= 0 => Some(i as usize),
            _ => None,
        }
    }
}

// ── Pure kernel helpers ───────────────────────────────────────────────────────

/// Converts a SOIL position `[Real; 3]` to `[f64; 3]` regardless of whether
/// `soil_core` is built in single, mixed, or double precision.
#[inline]
#[allow(clippy::unnecessary_cast)]
pub(crate) fn pos_f64(pos: [soil_core::Real; 3]) -> [f64; 3] {
    [pos[0] as f64, pos[1] as f64, pos[2] as f64]
}

/// Computes the minimum-image displacement vector `x_j - x_i` respecting
/// periodic boundary flags in `domain`.
#[inline]
pub(crate) fn bond_displacement(
    xi: [f64; 3],
    xj: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    let mut d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
    for a in 0..3 {
        if pflags[a] && box_size[a] > 0.0 {
            d[a] -= box_size[a] * (d[a] / box_size[a]).round();
        }
    }
    d
}

/// Evaluates the nonlocal conductive heat rate density `q_dot_i` [W/m^3] for
/// every local point `i`, writing the result into `th.heat_rate[i]`.
///
/// Uses [`micro_conductivity`], [`harmonic_conductivity`], [`pair_rate`], and
/// (when `cfg.surface_correction` is enabled) [`bond_correction`]. All bond
/// weights are strictly symmetric in `(i, j)`, so pairwise heat exchanges are
/// antisymmetric (`V_i q_ij = -V_j q_ji`) and discrete thermal energy is
/// conserved to floating-point round-off in an insulated domain.
#[allow(clippy::too_many_arguments)]
pub fn compute_heat_rates(
    atoms: &Atom,
    pd: &PeriAtom,
    th: &mut PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    if cfg.conductivity_ortho.is_some() {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "peri_thermal.conductivity_ortho requires dim = 3"
        );
        for i in 0..nlocal {
            let t_i = th.temperature[i];
            let k_i = th.conductivity_ortho[i];
            let f_i = th.surface_correction[i];
            let pos_i = pd.ref_pos[i];

            let mut q_dot = 0.0f64;
            for bond in &bond_store.bonds[i] {
                if bond.bond_type != BOND_INTACT {
                    continue;
                }
                let r0 = bond.r0;
                if r0 <= 0.0 {
                    continue;
                }
                let Some(j) = map.get(bond.partner_tag) else {
                    continue;
                };
                let pos_j = pd.ref_pos[j];
                let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                let mut kappa_eff =
                    ortho_pair_micro_conductivity(k_i, th.conductivity_ortho[j], delta, xi);
                if cfg.surface_correction {
                    kappa_eff *= bond_correction(f_i, th.surface_correction[j], xi);
                }
                let t_j = th.temperature[j];
                let vol_j = pd.volume[j];
                q_dot += pair_rate(kappa_eff, t_i, t_j, r0) * vol_j;
            }
            th.heat_rate[i] = q_dot;
        }
        return;
    }

    for i in 0..nlocal {
        let t_i = th.temperature[i];
        let kappa_i = micro_conductivity(th.conductivity[i], delta, cfg.dim);
        let f_i = th.surface_correction[i];
        let pos_i = pd.ref_pos[i];

        let mut q_dot = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let kappa_j = micro_conductivity(th.conductivity[j], delta, cfg.dim);
            let mut kappa_eff = harmonic_conductivity(kappa_i, kappa_j);
            if cfg.surface_correction {
                let pos_j = pd.ref_pos[j];
                let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                kappa_eff *= bond_correction(f_i, th.surface_correction[j], xi);
            }
            let t_j = th.temperature[j];
            let vol_j = pd.volume[j];
            q_dot += pair_rate(kappa_eff, t_i, t_j, r0) * vol_j;
        }
        th.heat_rate[i] = q_dot;
    }
}

/// Applies one explicit forward-Euler temperature step over `0..nlocal` and
/// enforces all configured [`FixedLayer`] boundary conditions.
pub fn integrate_temperature(
    th: &mut PeriThermalAtom,
    pd: &PeriAtom,
    nlocal: usize,
    dt: f64,
    fixed_layers: &[FixedLayer],
) {
    integrate_temperature_with_flux(th, pd, nlocal, dt, fixed_layers, &[]);
}

/// Applies one explicit forward-Euler temperature step over `0..nlocal`,
/// adding any volumetric heat sources from [`FluxLayer`] boundaries and
/// enforcing all [`FixedLayer`] boundary conditions.
///
/// For hot loops with [`crate::boundary::FixedLayerMode::Mirror`] collars,
/// prefer [`integrate_temperature_with_table`] with a precomputed
/// [`FixedLayerTable`].
pub fn integrate_temperature_with_flux(
    th: &mut PeriThermalAtom,
    pd: &PeriAtom,
    nlocal: usize,
    dt: f64,
    fixed_layers: &[FixedLayer],
    flux_layers: &[FluxLayer],
) {
    assert!(
        dt >= 0.0 && dt.is_finite(),
        "thermal timestep dt must be non-negative and finite, got {dt}"
    );
    for i in 0..nlocal {
        let rc = th.heat_capacity[i];
        if rc > 0.0 {
            let mut q_flux = 0.0f64;
            for layer in flux_layers {
                if layer.contains(pd.ref_pos[i]) {
                    q_flux += layer.volumetric_source();
                }
            }
            th.temperature[i] += dt * (th.heat_rate[i] + th.heat_source[i] + q_flux) / rc;
        }
    }
    for layer in fixed_layers {
        layer.apply(&pd.ref_pos[..nlocal], &mut th.temperature[..nlocal]);
    }
}

/// Rebuilds [`PeriThermalState::fixed_layer_table`] and refreshes
/// [`PeriThermalState::any_rank_has_ghost_mirror`] from the current local and
/// ghost reference positions (`pd.ref_pos[..total]`, which is `#[forward]` so
/// ghosts carry their exact reference coordinates even under particle motion or
/// deformation).
fn rebuild_fixed_layer_table(
    atoms: &Atom,
    pd: &PeriAtom,
    th: &mut PeriThermalAtom,
    cfg: &ThermalConfig,
    comm: &CommResource,
    state: &mut PeriThermalState,
) {
    let nlocal = atoms.nlocal() as usize;
    if !cfg.fixed_layers.is_empty() {
        let total = atoms.len().min(pd.ref_pos.len());
        state.fixed_layer_table =
            FixedLayerTable::build_with_ghosts(&cfg.fixed_layers, &pd.ref_pos[..total], nlocal);
        let local_ghost_mirror = if state.fixed_layer_table.has_ghost_mirror(nlocal) {
            1.0
        } else {
            0.0
        };
        state.any_rank_has_ghost_mirror = comm.all_reduce_sum_f64(local_ghost_mirror) > 0.0;
        if !state.fixed_layer_table.is_empty() {
            state.fixed_layer_table.apply(&mut th.temperature);
        }
    } else {
        state.fixed_layer_table = FixedLayerTable::new();
        state.any_rank_has_ghost_mirror = false;
    }
    state.fixed_layer_table_ready = true;
}

/// Applies one explicit forward-Euler temperature step over `0..nlocal`,
/// adding any volumetric heat sources from [`FluxLayer`] boundaries and
/// enforcing precomputed [`FixedLayerTable`] boundary conditions in a single
/// allocation-free SoA pass.
pub fn integrate_temperature_with_table(
    th: &mut PeriThermalAtom,
    pd: &PeriAtom,
    nlocal: usize,
    dt: f64,
    fixed_table: &FixedLayerTable,
    flux_layers: &[FluxLayer],
) {
    assert!(
        dt >= 0.0 && dt.is_finite(),
        "thermal timestep dt must be non-negative and finite, got {dt}"
    );
    for i in 0..nlocal {
        let rc = th.heat_capacity[i];
        if rc > 0.0 {
            let mut q_flux = 0.0f64;
            for layer in flux_layers {
                if layer.contains(pd.ref_pos[i]) {
                    q_flux += layer.volumetric_source();
                }
            }
            th.temperature[i] += dt * (th.heat_rate[i] + th.heat_source[i] + q_flux) / rc;
        }
    }
    fixed_table.apply(&mut th.temperature);
}

/// Computes the total thermal energy `sum_{i=0..nlocal} (rho * c)_i * V_i * T_i` \[J\].
pub fn compute_thermal_energy(pd: &PeriAtom, th: &PeriThermalAtom, nlocal: usize) -> f64 {
    let mut energy = 0.0f64;
    for i in 0..nlocal {
        energy += th.heat_capacity[i] * pd.volume[i] * th.temperature[i];
    }
    energy
}

/// Computes the minimum explicit forward-Euler stable timestep bound \[s\] over
/// all local points using [`stable_dt`].
///
/// Returns `f64::INFINITY` if there are no local points or no conducting bonds.
#[allow(clippy::too_many_arguments)]
pub fn compute_min_stable_dt(
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) -> f64 {
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return f64::INFINITY;
    }
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let mut scratch: Vec<(f64, f64, f64)> = Vec::with_capacity(128);
    let mut dt_min = f64::INFINITY;
    let use_ortho = cfg.conductivity_ortho.is_some();
    if use_ortho {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "peri_thermal.conductivity_ortho requires dim = 3"
        );
    }

    for i in 0..nlocal {
        let rc = th.heat_capacity[i];
        if rc <= 0.0 {
            continue;
        }
        let kappa_i = if use_ortho {
            0.0
        } else {
            micro_conductivity(th.conductivity[i], delta, cfg.dim)
        };
        let k_i_ortho = th.conductivity_ortho[i];
        let f_i = th.surface_correction[i];
        let pos_i = pd.ref_pos[i];

        scratch.clear();
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let kappa_eff = if use_ortho {
                let pos_j = pd.ref_pos[j];
                let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                let mut k_eff =
                    ortho_pair_micro_conductivity(k_i_ortho, th.conductivity_ortho[j], delta, xi);
                if cfg.surface_correction {
                    k_eff *= bond_correction(f_i, th.surface_correction[j], xi);
                }
                k_eff
            } else {
                let kappa_j = micro_conductivity(th.conductivity[j], delta, cfg.dim);
                let mut k_eff = harmonic_conductivity(kappa_i, kappa_j);
                if cfg.surface_correction {
                    let pos_j = pd.ref_pos[j];
                    let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                    k_eff *= bond_correction(f_i, th.surface_correction[j], xi);
                }
                k_eff
            };
            scratch.push((kappa_eff, bond.r0, pd.volume[j]));
        }
        let dt_i = stable_dt(rc, &scratch);
        if dt_i < dt_min {
            dt_min = dt_i;
        }
    }
    dt_min
}

/// Updates per-point thermal conductivity `conductivities[0..nlocal]` in place
/// from `temperatures[0..nlocal]` according to `law`.
///
/// Uses a flat, allocation-free SoA loop suitable for future GPU porting.
pub fn update_conductivity_from_temperature(
    temperatures: &[f64],
    conductivities: &mut [f64],
    nlocal: usize,
    law: &ConductivityLaw,
) {
    assert!(
        temperatures.len() >= nlocal && conductivities.len() >= nlocal,
        "slice lengths ({}, {}) must be >= nlocal ({nlocal})",
        temperatures.len(),
        conductivities.len()
    );
    for i in 0..nlocal {
        conductivities[i] = law.eval(temperatures[i]);
    }
}

/// Updates `th.conductivity[0..nlocal]` from `th.temperature[0..nlocal]` when
/// `cfg.conductivity_law` is `Some`; leaves `th.conductivity` untouched when
/// `cfg.conductivity_law` is `None`.
pub fn update_thermal_conductivity(
    th: &mut PeriThermalAtom,
    nlocal: usize,
    cfg: &ThermalConfig,
) {
    if let Some(law) = &cfg.conductivity_law {
        update_conductivity_from_temperature(&th.temperature, &mut th.conductivity, nlocal, law);
    }
}

/// Computes the discrete nonlocal heat flow rate crossing the axis-aligned
/// plane `x[axis] = cut` in the `+axis` direction:
///
/// `Q_pd(cut) = sum_{x_i < cut} sum_{j in H_i, x_j > cut} V_i * V_j * kappa_eff(i, j) * (T_i - T_j) / r0`.
///
/// - For `Dim::One` with unit cross-section (`V_i = dx`), this equals the
///   1D heat flux `q_pd` [W/m^2].
/// - For `Dim::Two` (plate per unit thickness), this is the integrated heat
///   flow rate per unit thickness [W/m] crossing the line `x[axis] = cut`.
/// - For `Dim::Three`, this is the total heat flow rate \[W\] crossing the
///   plane `x[axis] = cut`.
///
/// Uses strictly `x_i < cut` and `x_j > cut`, so `cut` should be placed
/// between lattice planes rather than directly on a point layer. In multi-rank
/// runs, sum the returned rank-local contributions across ranks with
/// `comm.all_reduce_sum_f64`.
///
/// # Panics
///
/// Panics if `axis >= 3` or `!cut.is_finite()`.
#[allow(clippy::too_many_arguments)]
pub fn plane_crossing_heat_flux(
    axis: usize,
    cut: f64,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> f64 {
    plane_crossing_heat_flux_in_domain(
        axis,
        cut,
        atoms,
        pd,
        th,
        bond_store,
        table,
        cfg,
        &Domain::default(),
        map,
    )
}

/// Domain-aware variant of [`plane_crossing_heat_flux`] that applies
/// minimum-image periodic wrapping from `domain` when computing bond
/// displacement vectors `xi` for directional orthotropic micro-conductivity
/// and surface correction.
///
/// # Panics
///
/// Panics if `axis >= 3` or `!cut.is_finite()`.
#[allow(clippy::too_many_arguments)]
pub fn plane_crossing_heat_flux_in_domain(
    axis: usize,
    cut: f64,
    atoms: &Atom,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
    map: &ThermalTagIndex,
) -> f64 {
    assert!(
        axis < 3,
        "plane axis must be 0 (x), 1 (y), or 2 (z); got {axis}"
    );
    assert!(
        cut.is_finite(),
        "plane cut coordinate must be finite; got {cut}"
    );
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return 0.0;
    }
    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let use_ortho = cfg.conductivity_ortho.is_some();
    if use_ortho {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "peri_thermal.conductivity_ortho requires dim = 3"
        );
    }
    let mut flux = 0.0f64;

    for i in 0..nlocal {
        let pos_i = pd.ref_pos[i];
        if pos_i[axis] >= cut {
            continue;
        }
        let t_i = th.temperature[i];
        let vol_i = pd.volume[i];
        let kappa_i = if use_ortho {
            0.0
        } else {
            micro_conductivity(th.conductivity[i], delta, cfg.dim)
        };
        let k_i_ortho = th.conductivity_ortho[i];
        let f_i = th.surface_correction[i];

        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let pos_j = pd.ref_pos[j];
            if pos_j[axis] <= cut {
                continue;
            }
            let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
            let kappa_eff = if use_ortho {
                let mut k_eff =
                    ortho_pair_micro_conductivity(k_i_ortho, th.conductivity_ortho[j], delta, xi);
                if cfg.surface_correction {
                    k_eff *= bond_correction(f_i, th.surface_correction[j], xi);
                }
                k_eff
            } else {
                let kappa_j = micro_conductivity(th.conductivity[j], delta, cfg.dim);
                let mut k_eff = harmonic_conductivity(kappa_i, kappa_j);
                if cfg.surface_correction {
                    k_eff *= bond_correction(f_i, th.surface_correction[j], xi);
                }
                k_eff
            };
            let t_j = th.temperature[j];
            let vol_j = pd.volume[j];
            flux += vol_i * vol_j * kappa_eff * (t_i - t_j) / bond.r0;
        }
    }

    flux
}

// ── Setup & Update Systems ────────────────────────────────────────────────────

/// Setup system: initializes per-point thermal columns from `[peri_thermal]`
/// and [`PeriMaterialTable`] after lattice points have been inserted.
pub fn init_thermal_fields(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    mut state: ResMut<PeriThermalState>,
) {
    assert!(
        cfg.conductivity >= 0.0 && cfg.conductivity.is_finite(),
        "peri_thermal.conductivity must be non-negative and finite"
    );
    if let Some(k_ortho) = cfg.conductivity_ortho {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "peri_thermal.conductivity_ortho requires dim = 3"
        );
        k_ortho.validate();
    }
    let pd = registry.expect::<PeriAtom>("init_thermal_fields");
    let mut th = registry.expect_mut::<PeriThermalAtom>("init_thermal_fields");
    let nlocal = atoms.nlocal() as usize;

    for i in 0..nlocal {
        let mat_idx = atoms.atom_type[i] as usize;
        let density = table
            .materials
            .get(mat_idx)
            .map(|m| m.density)
            .unwrap_or(1.0);
        th.temperature[i] = cfg.initial_temperature;
        if let Some(k_ortho) = cfg.conductivity_ortho {
            th.conductivity[i] = k_ortho.mean();
            th.conductivity_ortho[i] = k_ortho.as_array();
        } else {
            let k0 = cfg.conductivity_at(cfg.initial_temperature);
            th.conductivity[i] = k0;
            th.conductivity_ortho[i] = [k0, k0, k0];
        }
        th.heat_capacity[i] = cfg.volumetric_heat_capacity(density);
        th.heat_source[i] = 0.0;
        th.heat_rate[i] = 0.0;
        th.surface_correction[i] = [1.0, 1.0, 1.0];
        th.eigenstrain[i] = cfg.eigenstrain;
        th.inelastic_theta[i] = 0.0;
    }

    if !cfg.fixed_layers.is_empty() {
        state.fixed_layer_table =
            FixedLayerTable::build_with_ghosts(&cfg.fixed_layers, &pd.ref_pos[..nlocal], nlocal);
        state.any_rank_has_ghost_mirror = false;
        state.fixed_layer_table_ready = true;
        state.fixed_layer_table.apply(&mut th.temperature[..nlocal]);
    } else {
        state.fixed_layer_table = FixedLayerTable::new();
        state.any_rank_has_ghost_mirror = false;
        state.fixed_layer_table_ready = true;
    }
    update_thermal_conductivity(&mut th, nlocal, &cfg);
}

/// Update system (`PreForce`, before [`thermal_ghost_sync`]): evaluates any
/// configured temperature-dependent [`ConductivityLaw`] and invokes any
/// registered [`EigenstrainHook`] callback on local points.
pub fn thermal_update_properties(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<ThermalConfig>,
    hook: Res<EigenstrainHook>,
) {
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("thermal_update_properties");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_update_properties");

    update_thermal_conductivity(&mut th, nlocal, &cfg);
    if let Some(cb) = &hook.callback {
        for i in 0..nlocal {
            th.eigenstrain[i] = cb(i, pd.ref_pos[i], th.temperature[i]);
        }
    }
}

/// Update system (runs once in `Neighbor`): builds the reference peridynamic
/// family if not already built by another PD plugin, and computes axis-wise
/// thermal surface correction factors from [`correction_factors`].
#[allow(clippy::too_many_arguments)]
pub fn build_thermal_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    bond_cfg: Option<Res<peri_bond::BondConfig>>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
    mut state: ResMut<PeriThermalState>,
) {
    if state.families_initialized {
        return;
    }
    let nlocal = atoms.nlocal() as usize;

    // Collective guards: every rank must take the same branch before entering
    // the MPI reduction for family-count reporting, even when some ranks own
    // zero local atoms.
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }
    let local_ready = if nlocal == 0
        || (!neighbor.bin_start.is_empty() && !neighbor.bin_sorted_atoms.is_empty())
    {
        1.0
    } else {
        0.0
    };
    if comm.all_reduce_min_f64(local_ready) < 0.5 {
        return;
    }

    let mut bond_store = registry.expect_mut::<BondStore>("build_thermal_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_thermal_families");
    let mut th = registry.expect_mut::<PeriThermalAtom>("build_thermal_families");

    let total = atoms.len();
    while bond_store.bonds.len() < total {
        bond_store.bonds.push(Vec::new());
    }

    let delta = table.horizon;
    let partial_volume = bond_cfg
        .as_deref()
        .map_or(peri_bond::PartialVolumeScheme::None, |c| c.partial_volume);
    let family_preexisting = pd.n0.iter().take(nlocal).any(|&n| n > 0.0);
    let existing_map = if family_preexisting {
        Some(ThermalTagIndex::build(&atoms))
    } else {
        None
    };

    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let kappa_unit = micro_conductivity(1.0, delta, cfg.dim);
    let mut family_geom: Vec<([f64; 3], f64)> = Vec::with_capacity(256);
    let mut total_bonds = 0u64;

    for i in 0..nlocal {
        family_geom.clear();
        if family_preexisting {
            let map = existing_map
                .as_ref()
                .expect("preexisting family requires tag map");
            let pos_i = pos_f64(atoms.pos[i]);
            for bond in &bond_store.bonds[i] {
                if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                    continue;
                }
                let Some(j) = map.get(bond.partner_tag) else {
                    continue;
                };
                let pos_j = pos_f64(atoms.pos[j]);
                let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                family_geom.push((xi, pd.volume[j]));
            }
        } else {
            bond_store.bonds[i].clear();
            scan_thermal_family(
                i,
                &atoms,
                &neighbor,
                &domain,
                &pd,
                delta,
                partial_volume,
                cfg.dim.n(),
                &mut bond_store.bonds[i],
                &mut family_geom,
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
        }
        total_bonds += family_geom.len() as u64;

        if cfg.surface_correction {
            if cfg.conductivity_ortho.is_some() {
                assert_eq!(
                    cfg.dim,
                    Dim::Three,
                    "peri_thermal.conductivity_ortho requires dim = 3"
                );
                th.surface_correction[i] =
                    ortho_correction_factors(th.conductivity_ortho[i], delta, &family_geom);
            } else {
                th.surface_correction[i] = correction_factors(1.0, kappa_unit, &family_geom);
            }
        } else {
            th.surface_correction[i] = [1.0, 1.0, 1.0];
        }
    }

    if state.fixed_layer_rebuilds == 0 {
        rebuild_fixed_layer_table(&atoms, &pd, &mut th, &cfg, &comm, &mut state);
    }
    state.families_initialized = true;
    let global_bonds = comm.all_reduce_sum_f64(total_bonds as f64) as u64;
    if comm.rank() == 0 {
        let reused = if family_preexisting { " (reused)" } else { "" };
        println!(
            "PeriThermal: {global_bonds} family entries{reused}; dim={:?} surface_correction={} fixed_layers={}",
            cfg.dim,
            cfg.surface_correction,
            cfg.fixed_layers.len()
        );
    }
}

/// Scans SOIL's binned neighbour/halo data for point `i`'s reference family
/// within horizon `delta`.
#[allow(clippy::too_many_arguments)]
fn scan_thermal_family(
    i: usize,
    atoms: &Atom,
    neighbor: &Neighbor,
    domain: &Domain,
    pd: &PeriAtom,
    delta: f64,
    partial_volume: peri_bond::PartialVolumeScheme,
    dim: usize,
    bonds: &mut Vec<BondEntry>,
    family_geom: &mut Vec<([f64; 3], f64)>,
) {
    let Some(&my_cell) = neighbor.bin_atom_cell.get(i) else {
        return;
    };
    let my_cell = my_cell as usize;
    let mut seen: HashSet<u32> = HashSet::new();
    let search = partial_volume.search_radius_for_volume(delta, pd.volume[i], dim);
    let search_sq = search * search;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let pos_i = pos_f64(atoms.pos[i]);
    let my_tag = atoms.tag[i];

    for pass in 0..=(2 * neighbor.bin_stencil.len()) {
        let cell = if pass == 0 {
            my_cell
        } else {
            let idx = (pass - 1) / 2;
            let raw_offset = neighbor.bin_stencil[idx];
            if raw_offset == 0 {
                continue;
            }
            // SOIL builds a 13-cell half-stencil when newton=on; visit both
            // +offset and -offset so the peridynamic family is always symmetric
            // (j in H_i <=> i in H_j). `seen` deduplicates if newton=off.
            let offset = if (pass - 1) % 2 == 0 {
                raw_offset
            } else {
                -raw_offset
            };
            let Some(c) = (my_cell as i32).checked_add(offset) else {
                continue;
            };
            if c < 0 {
                continue;
            }
            c as usize
        };
        if cell + 1 >= neighbor.bin_start.len() {
            continue;
        }
        let Some(&start) = neighbor.bin_start.get(cell) else {
            continue;
        };
        let Some(&end) = neighbor.bin_start.get(cell + 1) else {
            continue;
        };
        for m in start as usize..end as usize {
            let Some(&j_u32) = neighbor.bin_sorted_atoms.get(m) else {
                continue;
            };
            let j = j_u32 as usize;
            if j == i || j >= atoms.len() {
                continue;
            }
            let tag = atoms.tag[j];
            if tag == my_tag || !seen.insert(tag) {
                continue;
            }
            let pos_j = pos_f64(atoms.pos[j]);
            let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
            let r2 = xi[0].mul_add(xi[0], xi[1].mul_add(xi[1], xi[2] * xi[2]));
            if r2 <= 0.0 || r2 > search_sq {
                continue;
            }
            let r0 = r2.sqrt();
            if partial_volume != peri_bond::PartialVolumeScheme::None {
                let frac = partial_volume.fraction_for_volume(r0, delta, pd.volume[j], dim);
                if frac <= 0.0 {
                    continue;
                }
            }
            bonds.push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            family_geom.push((xi, pd.volume[j]));
        }
    }
}

/// Update system (`PreNeighbor`, after [`soil_core::borders`], gated by
/// `in_state(CommState::FullRebuild)`): dynamically rebuilds
/// [`PeriThermalState::fixed_layer_table`] and refreshes
/// [`PeriThermalState::any_rank_has_ghost_mirror`] whenever SOIL performs a
/// full exchange/sort/borders rebuild (step 0 and any subsequent cross-rank
/// migration or atom permutation).
///
/// Does not run on [`CommState::CommunicateOnly`] steps, keeping the
/// steady-state hot path allocation-free.
pub fn thermal_rebuild_fixed_layers(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<ThermalConfig>,
    comm: Res<CommResource>,
    mut state: ResMut<PeriThermalState>,
) {
    if cfg.fixed_layers.is_empty() {
        state.fixed_layer_table = FixedLayerTable::new();
        state.any_rank_has_ghost_mirror = false;
        state.fixed_layer_table_ready = true;
        return;
    }
    let pd = registry.expect::<PeriAtom>("thermal_rebuild_fixed_layers");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_rebuild_fixed_layers");
    rebuild_fixed_layer_table(&atoms, &pd, &mut th, &cfg, &comm, &mut state);
    state.fixed_layer_rebuilds += 1;
}

/// Update system (`PreForce`): enforces configured [`FixedLayer`] boundaries on
/// local points via the precomputed SoA [`FixedLayerTable`] and forwards
/// `temperature`, `conductivity`, and `surface_correction` to ghost rows.
#[allow(clippy::too_many_arguments)]
pub fn thermal_ghost_sync(
    comm: Res<CommResource>,
    config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
    thermal_cfg: Res<ThermalConfig>,
    mut state: ResMut<PeriThermalState>,
) {
    if !thermal_cfg.fixed_layers.is_empty() {
        if !state.fixed_layer_table_ready {
            let pd = registry.expect::<PeriAtom>("thermal_ghost_sync");
            let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_ghost_sync");
            rebuild_fixed_layer_table(&atoms, &pd, &mut th, &thermal_cfg, &comm, &mut state);
        } else {
            let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_ghost_sync");
            state.fixed_layer_table.apply(&mut th.temperature);
        }
    }
    soil_core::forward_comm_borders(comm, config, topo, atoms, registry, buffers);
}

/// Update system (`Force`): computes the nonlocal conductive heat rate density
/// `th.heat_rate[i]` for every local point.
pub fn thermal_heat_rate(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("thermal_heat_rate");
    let pd = registry.expect::<PeriAtom>("thermal_heat_rate");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_heat_rate");
    let map = ThermalTagIndex::build(&atoms);
    compute_heat_rates(
        &atoms,
        &pd,
        &mut th,
        &bond_store,
        &table,
        &cfg,
        &domain,
        &map,
    );
}

/// Update system (`FinalIntegration`): advances per-point temperatures with an
/// explicit forward-Euler step, adds [`FluxLayer`] volumetric sources, and
/// reapplies [`FixedLayer`] boundary conditions via the precomputed SoA
/// [`FixedLayerTable`]. When any rank has cross-rank ghost mirror partners,
/// forwards newly integrated temperatures to ghost rows so
/// [`thermal_apply_fixed_layers_post_integrate`] can update local collars from
/// fresh ghost interior temperatures. No-op when `cfg.update_temperature == false`.
#[allow(clippy::too_many_arguments)]
pub fn thermal_integrate(
    comm: Res<CommResource>,
    comm_config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
    cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    mut state: ResMut<PeriThermalState>,
) {
    if !cfg.update_temperature {
        return;
    }
    let dt = cfg.active_dt(&atoms, &run_config);
    let nlocal = atoms.nlocal() as usize;
    if !cfg.fixed_layers.is_empty() && !state.fixed_layer_table_ready {
        let pd = registry.expect::<PeriAtom>("thermal_integrate");
        let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_integrate");
        rebuild_fixed_layer_table(&atoms, &pd, &mut th, &cfg, &comm, &mut state);
    }
    if state.any_rank_has_ghost_mirror {
        assert!(
            dt >= 0.0 && dt.is_finite(),
            "thermal timestep dt must be non-negative and finite, got {dt}"
        );
        {
            let pd = registry.expect::<PeriAtom>("thermal_integrate");
            let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_integrate");
            for i in 0..nlocal {
                let rc = th.heat_capacity[i];
                if rc > 0.0 {
                    let mut q_flux = 0.0f64;
                    for layer in &cfg.flux_layers {
                        if layer.contains(pd.ref_pos[i]) {
                            q_flux += layer.volumetric_source();
                        }
                    }
                    th.temperature[i] +=
                        dt * (th.heat_rate[i] + th.heat_source[i] + q_flux) / rc;
                }
            }
        }
        soil_core::forward_comm_borders(comm, comm_config, topo, atoms, registry, buffers);
    } else {
        let pd = registry.expect::<PeriAtom>("thermal_integrate");
        let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_integrate");
        integrate_temperature_with_table(
            &mut th,
            &pd,
            nlocal,
            dt,
            &state.fixed_layer_table,
            &cfg.flux_layers,
        );
    }
}

/// Update system (`FinalIntegration`, after [`thermal_integrate`]): applies
/// [`PeriThermalState::fixed_layer_table`] after cross-rank ghost mirror
/// partners have been synchronized by [`thermal_integrate`]. No-op when no
/// rank has cross-rank ghost mirror partners.
pub fn thermal_apply_fixed_layers_post_integrate(
    registry: Res<AtomDataRegistry>,
    cfg: Res<ThermalConfig>,
    state: Res<PeriThermalState>,
) {
    if !cfg.update_temperature
        || !state.any_rank_has_ghost_mirror
        || state.fixed_layer_table.is_empty()
    {
        return;
    }
    let mut th =
        registry.expect_mut::<PeriThermalAtom>("thermal_apply_fixed_layers_post_integrate");
    state.fixed_layer_table.apply(&mut th.temperature);
}

// ── Plugin ────────────────────────────────────────────────────────────────────

/// Bond-based peridynamic heat conduction plugin for GRASS/SOIL.
///
/// Registers [`PeriThermalAtom`], loads `[peri_thermal]` into
/// [`ThermalConfig`], builds (or reuses) the reference peridynamic family and
/// surface correction factors, and advances point temperatures explicitly each
/// step using the kernels in [`crate::kernel`] and boundaries in
/// [`crate::boundary`].
pub struct PeriThermalPlugin;

impl Plugin for PeriThermalPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermal"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Bond-based peridynamic heat conduction
[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = 300.0
surface_correction = false"#,
        )
    }

    fn build(&self, app: &mut App) {
        let has_bond_store = app
            .get_resource_ref::<AtomDataRegistry>()
            .is_some_and(|reg| reg.get::<BondStore>().is_some());
        if !has_bond_store {
            app.add_plugins(soil_core::BondPlugin);
        }
        register_atom_data!(app, PeriThermalAtom::new());
        Config::load::<ThermalConfig>(app, "peri_thermal");
        app.add_resource(PeriThermalState::default());
        app.add_resource(EigenstrainHook::default());

        app.add_setup_system(
            init_thermal_fields
                .after("peri_atom::peri_lattice_insert")
                .label("peri_thermal_init"),
            ScheduleSetupSet::Setup,
        );
        app.add_update_system(
            thermal_rebuild_fixed_layers
                .after(soil_core::borders)
                .run_if(in_state(CommState::FullRebuild))
                .label("peri_thermal_rebuild_fixed_layers"),
            ParticleSimScheduleSet::PreNeighbor,
        );
        app.add_update_system(
            build_thermal_families.label("peri_thermal_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            thermal_update_properties
                .before("peri_thermal_ghost_sync")
                .label("peri_thermal_update_properties"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            thermal_ghost_sync.label("peri_thermal_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            thermal_heat_rate.label("peri_thermal_heat_rate"),
            ParticleSimScheduleSet::Force,
        );
        app.add_update_system(
            thermal_integrate.label("peri_thermal_integrate"),
            ParticleSimScheduleSet::FinalIntegration,
        );
        app.add_update_system(
            thermal_apply_fixed_layers_post_integrate
                .after("peri_thermal_integrate")
                .label("peri_thermal_apply_fixed_layers"),
            ParticleSimScheduleSet::FinalIntegration,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::Side;

    #[test]
    fn thermal_config_defaults_are_valid() {
        let cfg = ThermalConfig::default();
        assert_eq!(cfg.dim, Dim::Three);
        assert_eq!(cfg.conductivity, 1.0);
        assert_eq!(cfg.initial_temperature, 300.0);
        assert!(!cfg.surface_correction);
        assert!(cfg.fixed_layers.is_empty());
        assert_eq!(cfg.volumetric_heat_capacity(1000.0), 1000.0);
    }

    #[test]
    fn thermal_config_volumetric_heat_capacity_precedence() {
        let mut cfg = ThermalConfig {
            specific_heat: Some(500.0),
            ..Default::default()
        };
        assert!((cfg.volumetric_heat_capacity(2000.0) - 1.0e6).abs() < 1e-12);

        cfg.heat_capacity = Some(3.5e6);
        assert!((cfg.volumetric_heat_capacity(2000.0) - 3.5e6).abs() < 1e-12);
    }

    #[test]
    fn thermal_config_deserializes_from_toml() {
        let raw = r#"
dim = 2
conductivity = 42.5
specific_heat = 880.0
initial_temperature = 310.0
surface_correction = true
dt = 1.0e-5

[[fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.003
value = 300.0

[[fixed_layers]]
axis = 0
side = "high"
face = 0.02
depth = 0.003
value = 400.0
"#;
        let cfg: ThermalConfig = toml::from_str(raw).expect("valid TOML");
        assert_eq!(cfg.dim, Dim::Two);
        assert!((cfg.conductivity - 42.5).abs() < 1e-15);
        assert_eq!(cfg.specific_heat, Some(880.0));
        assert!((cfg.initial_temperature - 310.0).abs() < 1e-15);
        assert!(cfg.surface_correction);
        assert_eq!(cfg.dt, Some(1.0e-5));
        assert_eq!(cfg.fixed_layers.len(), 2);
        assert_eq!(cfg.fixed_layers[0].side, Side::Low);
        assert_eq!(cfg.fixed_layers[1].side, Side::High);
        assert!((cfg.fixed_layers[1].value - 400.0).abs() < 1e-15);

        let raw_str_dim: ThermalConfig = toml::from_str(r#"dim = "one""#).expect("string dim");
        assert_eq!(raw_str_dim.dim, Dim::One);
    }

    #[test]
    fn direct_kernel_step_conserves_energy_with_heterogeneous_k_and_surface_correction() {
        // Construct a small 3D block via Soil's ParticleStore and verify exact
        // discrete energy conservation over 200 explicit steps with spatially
        // varying k, spatially varying rho*c, and surface correction enabled.
        let nx = 4usize;
        let ny = 3usize;
        let nz = 3usize;
        let dx = 0.001;
        let delta = 0.0025;
        let vol = dx * dx * dx;
        let n = nx * ny * nz;

        let mut app = App::new();
        app.add_resource(Config::from_str(
            "[comm]\nprocessors_x = 1\nprocessors_y = 1\nprocessors_z = 1\n\
             [domain]\nx_low = 0.0\nx_high = 0.01\ny_low = 0.0\ny_high = 0.01\nz_low = 0.0\nz_high = 0.01\n\
             boundary_x = \"fixed\"\nboundary_y = \"fixed\"\nboundary_z = \"fixed\"\n\
             [neighbor]\nskin_fraction = 1.1\nbin_size = 0.003\nevery = 1\nsort_every = 0\n\
             [run]\nsteps = 0\ndt = 1.0\n",
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_core::AtomPlugin);
        register_atom_data!(&mut app, PeriAtom::new());
        register_atom_data!(&mut app, PeriThermalAtom::new());
        register_atom_data!(&mut app, BondStore::new());

        let run_test = move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let mut tag = 1u32;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let x = (ix as f64 + 0.5) * dx;
                        let y = (iy as f64 + 0.5) * dx;
                        let z = (iz as f64 + 0.5) * dx;
                        let next_natoms = atoms.natoms() + 1;
                        soil_core::ParticleStore::new(&mut atoms, &registry)
                            .push_default_local(next_natoms)
                            .expect("transactional insert");
                        let i = atoms.len() - 1;
                        atoms.tag[i] = tag;
                        atoms.pos[i] = [x, y, z];
                        atoms.vel[i] = [0.0; 3];
                        atoms.force[i] = [0.0; 3];
                        atoms.mass[i] = 1.0;
                        atoms.inv_mass[i] = 1.0;
                        atoms.atom_type[i] = 0;
                        atoms.cutoff_radius[i] = delta;
                        atoms.origin_index[i] = 0;
                        atoms.image[i] = [0; 3];
                        atoms.is_ghost[i] = false;
                        tag += 1;

                        let mut pd = registry.expect_mut::<PeriAtom>("test");
                        pd.ref_pos[i] = [x, y, z];
                        pd.volume[i] = vol;
                        pd.n0[i] = 0.0;
                        pd.damage[i] = 0.0;
                        drop(pd);

                        // Non-uniform initial temperature, conductivity, and heat capacity.
                        let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                        th.temperature[i] = 300.0
                            + 120.0 * (ix as f64 / nx as f64)
                            - 25.0 * (iy as f64 / ny as f64);
                        th.conductivity[i] = 15.0 + 40.0 * (ix as f64 / nx as f64);
                        th.heat_capacity[i] = 1.5e6 + 0.5e6 * (iz as f64 / nz as f64);
                        th.heat_source[i] = 0.0;
                        th.heat_rate[i] = 0.0;
                        th.surface_correction[i] = [1.0; 3];
                    }
                }
            }

            let kappa_unit = micro_conductivity(1.0, delta, Dim::Three);
            {
                let mut pd = registry.expect_mut::<PeriAtom>("test");
                let mut th = registry.expect_mut::<PeriThermalAtom>("test");
                let mut bond_store = registry.expect_mut::<BondStore>("test");
                for i in 0..n {
                    let mut geom = Vec::new();
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        let xi = [
                            pd.ref_pos[j][0] - pd.ref_pos[i][0],
                            pd.ref_pos[j][1] - pd.ref_pos[i][1],
                            pd.ref_pos[j][2] - pd.ref_pos[i][2],
                        ];
                        let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                        if r <= delta {
                            bond_store.bonds[i].push(BondEntry {
                                partner_tag: atoms.tag[j],
                                bond_type: BOND_INTACT,
                                r0: r,
                            });
                            geom.push((xi, pd.volume[j]));
                        }
                    }
                    pd.n0[i] = bond_store.bonds[i].len() as f64;
                    th.surface_correction[i] = correction_factors(1.0, kappa_unit, &geom);
                }
            }

            let table = PeriMaterialTable {
                horizon: delta,
                materials: Vec::new(),
                ..Default::default()
            };
            let cfg = ThermalConfig {
                dim: Dim::Three,
                conductivity: 1.0,
                heat_capacity: Some(1.5e6),
                initial_temperature: 300.0,
                surface_correction: true,
                ..Default::default()
            };
            let domain = Domain::default();
            let map = ThermalTagIndex::build(&atoms);

            let pd = registry.expect::<PeriAtom>("test");
            let bond_store = registry.expect::<BondStore>("test");
            let mut th = registry.expect_mut::<PeriThermalAtom>("test");

            let dt_max =
                compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &cfg, &domain, &map);
            assert!(dt_max.is_finite() && dt_max > 0.0);
            let dt = 0.25 * dt_max;

            let e0 = compute_thermal_energy(&pd, &th, n);
            let spread0 = th.temperature.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - th.temperature.iter().copied().fold(f64::INFINITY, f64::min);

            for _ in 0..200 {
                compute_heat_rates(&atoms, &pd, &mut th, &bond_store, &table, &cfg, &domain, &map);
                integrate_temperature(&mut th, &pd, n, dt, &cfg.fixed_layers);
            }

            let e_final = compute_thermal_energy(&pd, &th, n);
            let rel_err = (e_final - e0).abs() / e0.abs();
            assert!(
                rel_err < 1e-13,
                "energy drift too large: e0={e0:.17e}, e_final={e_final:.17e}, rel={rel_err:.3e}"
            );

            let spread_final = th.temperature.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - th.temperature.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                spread_final < 0.5 * spread0,
                "temperature spread did not decay as expected: initial={spread0}, final={spread_final}"
            );

            // Check FixedLayer clamping helper.
            let low = FixedLayer::constant(0, Side::Low, dx, dx, 500.0);
            integrate_temperature(&mut th, &pd, n, 0.0, &[low]);
            for i in 0..n {
                if low.contains(pd.ref_pos[i]) {
                    assert!((th.temperature[i] - 500.0).abs() < 1e-15);
                }
            }
        };

        app.add_setup_system(run_test, ScheduleSetupSet::Setup);
        app.start();
    }

    #[test]
    fn conductivity_at_evaluates_law_or_default() {
        let raw_lin = r#"
dim = 1
conductivity = 1.0
initial_temperature = 300.0

[conductivity_law]
law = "linear"
k0 = 1.5
b = 0.005
t_ref = 300.0
"#;
        let cfg_lin: ThermalConfig =
            toml::from_str(raw_lin).expect("valid TOML with linear conductivity_law");
        assert!((cfg_lin.conductivity_at(300.0) - 1.5).abs() < 1e-15);
        assert!((cfg_lin.conductivity_at(500.0) - 3.0).abs() < 1e-14);

        let raw_const = r#"
[conductivity_law]
law = "constant"
k0 = 7.25
"#;
        let cfg_const: ThermalConfig =
            toml::from_str(raw_const).expect("valid TOML with constant conductivity_law");
        assert!((cfg_const.conductivity_at(450.0) - 7.25).abs() < 1e-15);

        let cfg_tab = ThermalConfig {
            conductivity_law: Some(ConductivityLaw::Tabulated {
                temperatures: vec![200.0, 400.0],
                conductivities: vec![1.0, 5.0],
            }),
            ..Default::default()
        };
        assert!((cfg_tab.conductivity_at(300.0) - 3.0).abs() < 1e-14);

        let cfg_default = ThermalConfig::default();
        assert!(cfg_default.conductivity_law.is_none());
        assert!((cfg_default.conductivity_at(450.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn update_conductivity_soa_and_noop_when_unconfigured() {
        let temps = [300.0, 400.0, 500.0, 999.0];
        let mut conds = [0.0, 0.0, 0.0, 42.0];
        let law = ConductivityLaw::Linear {
            k0: 1.0,
            b: 0.01,
            t_ref: 300.0,
        };
        // Only update first 3 (nlocal = 3), leaving ghost/tail entry untouched.
        update_conductivity_from_temperature(&temps, &mut conds, 3, &law);
        assert!((conds[0] - 1.0).abs() < 1e-15);
        assert!((conds[1] - 2.0).abs() < 1e-15);
        assert!((conds[2] - 3.0).abs() < 1e-15);
        assert!((conds[3] - 42.0).abs() < 1e-15);

        // When ThermalConfig::conductivity_law is None, update_thermal_conductivity is a no-op
        // so manually initialized heterogeneous conductivities are preserved.
        let mut th = PeriThermalAtom::new();
        th.temperature = vec![300.0, 400.0];
        th.conductivity = vec![15.0, 35.0];
        let cfg_none = ThermalConfig::default();
        update_thermal_conductivity(&mut th, 2, &cfg_none);
        assert!((th.conductivity[0] - 15.0).abs() < 1e-15);
        assert!((th.conductivity[1] - 35.0).abs() < 1e-15);

        // When configured, update_thermal_conductivity updates in place.
        let cfg_lin = ThermalConfig {
            conductivity_law: Some(law),
            ..Default::default()
        };
        update_thermal_conductivity(&mut th, 2, &cfg_lin);
        assert!((th.conductivity[0] - 1.0).abs() < 1e-15);
        assert!((th.conductivity[1] - 2.0).abs() < 1e-15);
    }

    #[test]
    fn plane_crossing_heat_flux_matches_fourier_on_1d_linear_profile() {
        // Build a 1D chain of N=40 points with dx=0.025, m=3 (delta=0.075),
        // constant conductivity k=2.5, surface correction enabled, and a
        // linear temperature field T(x) = 300 + grad * x.
        // With surface correction, the discrete nonlocal plane-crossing flux
        // across any interior cut plane x_cut must match Fourier's law
        // q = -k * grad exactly (to floating-point round-off).
        let n = 40usize;
        let dx = 0.025;
        let m = 3usize;
        let delta = (m as f64) * dx * (1.0 + 1.0e-6);
        let k = 2.5;
        let grad = 120.0; // K/m

        let mut app = App::new();
        app.add_resource(Config::from_str(
            "[comm]\nprocessors_x = 1\nprocessors_y = 1\nprocessors_z = 1\n\
             [domain]\nx_low = -0.1\nx_high = 1.1\ny_low = -0.1\ny_high = 0.1\nz_low = -0.1\nz_high = 0.1\n\
             boundary_x = \"fixed\"\nboundary_y = \"fixed\"\nboundary_z = \"fixed\"\n\
             [neighbor]\nskin_fraction = 1.1\nbin_size = 0.09\nevery = 1\nsort_every = 0\n\
             [run]\nsteps = 0\ndt = 1.0\n",
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_core::AtomPlugin);
        register_atom_data!(&mut app, PeriAtom::new());
        register_atom_data!(&mut app, PeriThermalAtom::new());
        register_atom_data!(&mut app, BondStore::new());

        let run_test = move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            for ix in 0..n {
                let x = (ix as f64 + 0.5) * dx;
                let next_natoms = atoms.natoms() + 1;
                soil_core::ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(next_natoms)
                    .expect("insert");
                let i = atoms.len() - 1;
                atoms.tag[i] = (ix + 1) as u32;
                atoms.pos[i] = [x, 0.0, 0.0];
                atoms.vel[i] = [0.0; 3];
                atoms.force[i] = [0.0; 3];
                atoms.mass[i] = 1.0;
                atoms.inv_mass[i] = 1.0;
                atoms.atom_type[i] = 0;
                atoms.cutoff_radius[i] = delta;
                atoms.origin_index[i] = 0;
                atoms.image[i] = [0; 3];
                atoms.is_ghost[i] = false;

                let mut pd = registry.expect_mut::<PeriAtom>("flux_test");
                pd.ref_pos[i] = [x, 0.0, 0.0];
                pd.volume[i] = dx;
                pd.n0[i] = 0.0;
                pd.damage[i] = 0.0;
                drop(pd);

                let mut th = registry.expect_mut::<PeriThermalAtom>("flux_test");
                th.temperature[i] = 300.0 + grad * x;
                th.conductivity[i] = k;
                th.heat_capacity[i] = 1.0;
                th.heat_source[i] = 0.0;
                th.heat_rate[i] = 0.0;
                th.surface_correction[i] = [1.0; 3];
            }

            let kappa_unit = micro_conductivity(1.0, delta, Dim::One);
            {
                let mut pd = registry.expect_mut::<PeriAtom>("flux_test");
                let mut th = registry.expect_mut::<PeriThermalAtom>("flux_test");
                let mut bond_store = registry.expect_mut::<BondStore>("flux_test");
                for i in 0..n {
                    let mut geom = Vec::new();
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        let xi = [
                            pd.ref_pos[j][0] - pd.ref_pos[i][0],
                            0.0,
                            0.0,
                        ];
                        let r = xi[0].abs();
                        if r <= delta {
                            bond_store.bonds[i].push(BondEntry {
                                partner_tag: atoms.tag[j],
                                bond_type: BOND_INTACT,
                                r0: r,
                            });
                            geom.push((xi, pd.volume[j]));
                        }
                    }
                    pd.n0[i] = bond_store.bonds[i].len() as f64;
                    th.surface_correction[i] = correction_factors(1.0, kappa_unit, &geom);
                }
            }

            let table = PeriMaterialTable {
                horizon: delta,
                materials: Vec::new(),
                ..Default::default()
            };
            let cfg = ThermalConfig {
                dim: Dim::One,
                conductivity: k,
                heat_capacity: Some(1.0),
                initial_temperature: 300.0,
                surface_correction: true,
                ..Default::default()
            };
            let map = ThermalTagIndex::build(&atoms);
            let pd = registry.expect::<PeriAtom>("flux_test");
            let bond_store = registry.expect::<BondStore>("flux_test");

            // 1. Linear temperature field -> exact Fourier flux q = -k * grad
            let expected_q = -k * grad;
            {
                let th = registry.expect::<PeriThermalAtom>("flux_test");
                for cut in [0.25, 0.50, 0.75] {
                    let q = plane_crossing_heat_flux(
                        0, cut, &atoms, &pd, &th, &bond_store, &table, &cfg, &map,
                    );
                    let rel_err = (q - expected_q).abs() / expected_q.abs();
                    assert!(
                        rel_err < 1e-12,
                        "cut={cut}: q={q:.15e}, expected={expected_q:.15e}, rel_err={rel_err:.3e}"
                    );
                }
            }

            // 2. Reversing the gradient flips the sign of the flux exactly.
            {
                let mut th = registry.expect_mut::<PeriThermalAtom>("flux_test");
                for (temp, ref_pos) in th.temperature[..n].iter_mut().zip(&pd.ref_pos[..n]) {
                    *temp = 300.0 - grad * ref_pos[0];
                }
                let q_rev = plane_crossing_heat_flux(
                    0, 0.50, &atoms, &pd, &th, &bond_store, &table, &cfg, &map,
                );
                assert!((q_rev + expected_q).abs() / expected_q.abs() < 1e-12);
            }

            // 3. Uniform temperature -> zero flux.
            {
                let mut th = registry.expect_mut::<PeriThermalAtom>("flux_test");
                th.temperature[..n].fill(350.0);
                let q_zero = plane_crossing_heat_flux(
                    0, 0.50, &atoms, &pd, &th, &bond_store, &table, &cfg, &map,
                );
                assert!(q_zero.abs() < 1e-15, "uniform T gave nonzero flux {q_zero}");
            }
        };

        app.add_setup_system(run_test, ScheduleSetupSet::Setup);
        app.start();
    }

    #[test]
    fn fixed_layer_table_rebuilds_dynamically_after_borders_with_drifted_positions() {
        // Construct a 1-D chain with a FixedLayerMode::Mirror collar on Side::Low
        // and displace atoms.pos every step so SOIL triggers multiple CommState::FullRebuild
        // cycles (borders + neighbor rebuild). Verify that:
        // 1. PeriThermalState::fixed_layer_rebuilds increments on every full rebuild (> 1),
        // 2. FixedLayerTable still matches each collar point to its exact reference mirror
        //    partner via pd.ref_pos even though atoms.pos has drifted away from pd.ref_pos,
        // 3. Odd-reflection T(x_i) = 2 * T_face - T(x_i*) holds to machine precision.
        let mut app = App::new();
        app.add_resource(Config::from_str(
            "[comm]\nprocessors_x = 1\nprocessors_y = 1\nprocessors_z = 1\n\
             [domain]\nx_low = 0.0\nx_high = 0.030\ny_low = 0.0\ny_high = 0.004\nz_low = 0.0\nz_high = 0.004\n\
             boundary_x = \"fixed\"\nboundary_y = \"periodic\"\nboundary_z = \"periodic\"\n\
             [neighbor]\nskin_fraction = 1.2\nbin_size = 0.0035\nevery = 0\ncheck = true\nsort_every = 2\n\
             [dev_soil_peri]\nhorizon = 0.003001\n\
             [[dev_soil_peri.materials]]\nname = \"generic\"\nyoungs_mod = 2.0e11\ndensity = 7850.0\n\
             [[dev_soil_peri.lattice]]\nmaterial = \"generic\"\nmin = [0.002, 0.0, 0.0]\nmax = [0.014, 0.001, 0.001]\nspacing = 0.001\ndim = 1\n\
             [peri_thermal]\ndim = 1\nconductivity = 25.0\nspecific_heat = 500.0\ninitial_temperature = 300.0\nsurface_correction = true\n\
             [[peri_thermal.fixed_layers]]\naxis = 0\nside = \"low\"\nface = 0.005\ndepth = 0.003\nvalue = 450.0\nmode = \"mirror\"\n\
             [run]\nsteps = 20\ndt = 1.0e-3\n",
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(peri_atom::PeriAtomPlugin)
            .add_plugins(peri_atom::PeriLatticePlugin)
            .add_plugins(PeriThermalPlugin);

        let init_linear = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_linear");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_linear");
            for i in 0..nlocal {
                th.temperature[i] = 320.0 + 4000.0 * (pd.ref_pos[i][0] - 0.005);
            }
        };
        let drift_x = |mut atoms: ResMut<Atom>| {
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                atoms.pos[i][0] += 0.0005 as soil_core::Real;
            }
        };

        let check_final = |atoms: Res<Atom>,
                           registry: Res<AtomDataRegistry>,
                           state: Res<PeriThermalState>,
                           run_state: Res<soil_core::RunState>| {
            if run_state.total_cycle + 1 < 20 {
                return;
            }
            assert!(
                state.fixed_layer_rebuilds > 1,
                "expected multiple dynamic FixedLayerTable rebuilds under drift, got {}",
                state.fixed_layer_rebuilds
            );
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("check_final");
            let th = registry.expect::<PeriThermalAtom>("check_final");

            // Confirm atoms actually drifted significantly away from ref_pos.
            let max_shift = (0..nlocal)
                .map(|i| (pos_f64(atoms.pos[i])[0] - pd.ref_pos[i][0]).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_shift > 0.009,
                "expected > 0.009 m drift, got {max_shift}"
            );

            // Independently verify odd reflection T(x_i) = 2 * 450 - T(2 * 0.005 - x_i).
            let mut n_collar = 0usize;
            for i in 0..nlocal {
                let xi = pd.ref_pos[i][0];
                if (0.002..0.005 - 1e-12).contains(&xi) {
                    n_collar += 1;
                    let xm = 2.0 * 0.005 - xi;
                    let partner = (0..nlocal)
                        .find(|&j| (pd.ref_pos[j][0] - xm).abs() < 1e-9)
                        .expect("mirror partner");
                    let expected = 2.0 * 450.0 - th.temperature[partner];
                    assert!(
                        (th.temperature[i] - expected).abs() < 1e-12,
                        "collar x={xi}: got {}, expected {}",
                        th.temperature[i],
                        expected
                    );
                }
            }
            assert_eq!(n_collar, 3);
        };

        app.add_setup_system(init_linear, ScheduleSetupSet::PostSetup);
        app.add_update_system(drift_x, ParticleSimScheduleSet::InitialIntegration);
        app.add_update_system(check_final, ParticleSimScheduleSet::PostFinalIntegration);
        app.start();
    }
}
