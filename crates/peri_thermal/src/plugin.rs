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

use std::collections::HashSet;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriMaterialTable};
use serde::de::{self, Deserializer, Visitor};
use serde::Deserialize;
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondEntry, BondStore, CommBuffers,
    CommResource, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet, RunConfig,
    ScheduleSetupSet,
};
use soil_derive::AtomData;

use crate::boundary::{bond_correction, correction_factors, FixedLayer};
use crate::kernel::{harmonic_conductivity, micro_conductivity, pair_rate, stable_dt, Dim};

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
    /// Specific heat capacity `c_p` [J/(kg*K)], multiplied by the point's
    /// material density `rho` from [`PeriMaterialTable`] to obtain volumetric
    /// heat capacity `rho * c_p`. Ignored if `heat_capacity` is set.
    #[serde(default)]
    pub specific_heat: Option<f64>,
    /// Volumetric heat capacity `rho * c` [J/(m^3*K)]. Takes precedence over
    /// `specific_heat` when both are provided.
    #[serde(default)]
    pub heat_capacity: Option<f64>,
    /// Default uniform initial temperature `T_0` [K].
    #[serde(default = "default_initial_temperature")]
    pub initial_temperature: f64,
    /// Stress-free reference temperature `T_ref` [K] for thermal expansion
    /// (`dT = T - T_ref`). Defaults to `initial_temperature` when omitted.
    #[serde(default)]
    pub reference_temperature: Option<f64>,
    /// Linear coefficient of thermal expansion `alpha` [1/K] for
    /// thermo-mechanical coupling (`s_th = alpha * (dT_i + dT_j) / 2`).
    /// Defaults to `0.0` (uncoupled / zero thermal strain).
    #[serde(default)]
    pub thermal_expansion: f64,
    /// Enable axis-wise surface correction from [`crate::boundary`].
    #[serde(default)]
    pub surface_correction: bool,
    /// Optional explicit thermal timestep override [s]. When `None`, the
    /// update uses `Atom::dt` (falling back to `[run].dt` if `Atom::dt <= 0`).
    #[serde(default)]
    pub dt: Option<f64>,
    /// Volumetric fixed-temperature boundary layers (`[[peri_thermal.fixed_layers]]`).
    #[serde(default)]
    pub fixed_layers: Vec<FixedLayer>,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            dim: default_dim(),
            conductivity: default_conductivity(),
            specific_heat: None,
            heat_capacity: None,
            initial_temperature: default_initial_temperature(),
            reference_temperature: None,
            thermal_expansion: 0.0,
            surface_correction: false,
            dt: None,
            fixed_layers: Vec::new(),
        }
    }
}

impl ThermalConfig {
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

    /// Resolves the stress-free reference temperature `T_ref` [K] used by
    /// thermo-mechanical coupling (`dT = T - T_ref`).
    #[inline]
    pub fn reference_temperature(&self) -> f64 {
        self.reference_temperature
            .unwrap_or(self.initial_temperature)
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
    /// Point temperature `T` [K].
    #[forward]
    pub temperature: Vec<f64>,
    /// Point thermal conductivity `k` [W/(m*K)].
    #[forward]
    pub conductivity: Vec<f64>,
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
    /// Thermal dilatation `theta_th` used by ordinary state-based
    /// thermo-mechanical coupling (`PeriThermalStateCouplingPlugin`).
    #[forward]
    pub thermal_dilatation: Vec<f64>,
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
            heat_capacity: Vec::new(),
            heat_source: Vec::new(),
            heat_rate: Vec::new(),
            surface_correction: Vec::new(),
            thermal_dilatation: Vec::new(),
        }
    }
}

/// Runtime state resource owned by [`PeriThermalPlugin`].
#[derive(Clone, Debug, Default)]
pub struct PeriThermalState {
    /// Whether reference thermal families and surface correction factors have
    /// been initialized.
    pub families_initialized: bool,
}

// ── Tag lookup ────────────────────────────────────────────────────────────────

/// Direct-address `tag -> row index` table over local and ghost rows.
///
/// Matches the SoA-friendly lookup design used in `peri_state`: peridynamic
/// lattice tags are dense, so one `Vec<i32>` avoids per-bond hashing in hot
/// loops.
pub struct ThermalTagIndex {
    table: Vec<i32>,
}

impl ThermalTagIndex {
    /// Builds the tag index table from the current atom rows (locals + ghosts).
    pub fn build(atoms: &Atom) -> Self {
        let ntotal = atoms.len();
        let mut max_tag = 0u32;
        for idx in 0..ntotal {
            max_tag = max_tag.max(atoms.tag[idx]);
        }
        let mut table = vec![-1i32; max_tag as usize + 1];
        for idx in 0..ntotal {
            table[atoms.tag[idx] as usize] = idx as i32;
        }
        Self { table }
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
fn pos_f64(pos: [soil_core::Real; 3]) -> [f64; 3] {
    [pos[0] as f64, pos[1] as f64, pos[2] as f64]
}

/// Computes the minimum-image displacement vector `x_j - x_i` respecting
/// periodic boundary flags in `domain`.
#[inline]
fn bond_displacement(xi: [f64; 3], xj: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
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

    for i in 0..nlocal {
        let t_i = th.temperature[i];
        let kappa_i = micro_conductivity(th.conductivity[i], delta, cfg.dim);
        let f_i = th.surface_correction[i];
        let pos_i = pos_f64(atoms.pos[i]);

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
                let pos_j = pos_f64(atoms.pos[j]);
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
    assert!(
        dt >= 0.0 && dt.is_finite(),
        "thermal timestep dt must be non-negative and finite, got {dt}"
    );
    for i in 0..nlocal {
        let rc = th.heat_capacity[i];
        if rc > 0.0 {
            th.temperature[i] += dt * (th.heat_rate[i] + th.heat_source[i]) / rc;
        }
    }
    for layer in fixed_layers {
        layer.apply(&pd.ref_pos[..nlocal], &mut th.temperature[..nlocal]);
    }
}

/// Computes the total thermal energy `sum_{i=0..nlocal} (rho * c)_i * V_i * T_i` [J].
pub fn compute_thermal_energy(pd: &PeriAtom, th: &PeriThermalAtom, nlocal: usize) -> f64 {
    let mut energy = 0.0f64;
    for i in 0..nlocal {
        energy += th.heat_capacity[i] * pd.volume[i] * th.temperature[i];
    }
    energy
}

/// Computes the minimum explicit forward-Euler stable timestep bound [s] over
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

    for i in 0..nlocal {
        let rc = th.heat_capacity[i];
        if rc <= 0.0 {
            continue;
        }
        let kappa_i = micro_conductivity(th.conductivity[i], delta, cfg.dim);
        let f_i = th.surface_correction[i];
        let pos_i = pos_f64(atoms.pos[i]);

        scratch.clear();
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let kappa_j = micro_conductivity(th.conductivity[j], delta, cfg.dim);
            let mut kappa_eff = harmonic_conductivity(kappa_i, kappa_j);
            if cfg.surface_correction {
                let pos_j = pos_f64(atoms.pos[j]);
                let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                kappa_eff *= bond_correction(f_i, th.surface_correction[j], xi);
            }
            scratch.push((kappa_eff, bond.r0, pd.volume[j]));
        }
        let dt_i = stable_dt(rc, &scratch);
        if dt_i < dt_min {
            dt_min = dt_i;
        }
    }
    dt_min
}

// ── Setup & Update Systems ────────────────────────────────────────────────────

/// Setup system: initializes per-point thermal columns from `[peri_thermal]`
/// and [`PeriMaterialTable`] after lattice points have been inserted.
pub fn init_thermal_fields(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
) {
    assert!(
        cfg.conductivity >= 0.0 && cfg.conductivity.is_finite(),
        "peri_thermal.conductivity must be non-negative and finite"
    );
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
        th.conductivity[i] = cfg.conductivity;
        th.heat_capacity[i] = cfg.volumetric_heat_capacity(density);
        th.heat_source[i] = 0.0;
        th.heat_rate[i] = 0.0;
        th.surface_correction[i] = [1.0, 1.0, 1.0];
        th.thermal_dilatation[i] = 0.0;
    }

    for layer in &cfg.fixed_layers {
        layer.apply(&pd.ref_pos[..nlocal], &mut th.temperature[..nlocal]);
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
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
    mut state: ResMut<PeriThermalState>,
) {
    if state.families_initialized {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    if neighbor.bin_start.is_empty() || neighbor.bin_sorted_atoms.is_empty() {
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
                &mut bond_store.bonds[i],
                &mut family_geom,
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
        }
        total_bonds += family_geom.len() as u64;

        if cfg.surface_correction {
            th.surface_correction[i] = correction_factors(1.0, kappa_unit, &family_geom);
        } else {
            th.surface_correction[i] = [1.0, 1.0, 1.0];
        }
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
    bonds: &mut Vec<BondEntry>,
    family_geom: &mut Vec<([f64; 3], f64)>,
) {
    let Some(&my_cell) = neighbor.bin_atom_cell.get(i) else {
        return;
    };
    let my_cell = my_cell as usize;
    let mut seen: HashSet<u32> = HashSet::new();
    let delta_sq = delta * delta;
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
            if r2 <= 0.0 || r2 > delta_sq {
                continue;
            }
            let r0 = r2.sqrt();
            bonds.push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            family_geom.push((xi, pd.volume[j]));
        }
    }
}

/// Update system (`PreForce`): enforces configured [`FixedLayer`] boundaries on
/// local points and forwards `temperature`, `conductivity`, and
/// `surface_correction` to ghost rows.
#[allow(clippy::too_many_arguments)]
pub fn thermal_ghost_sync(
    comm: Res<CommResource>,
    config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
    thermal_cfg: Res<ThermalConfig>,
) {
    if !thermal_cfg.fixed_layers.is_empty() {
        let nlocal = atoms.nlocal() as usize;
        let pd = registry.expect::<PeriAtom>("thermal_ghost_sync");
        let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_ghost_sync");
        for layer in &thermal_cfg.fixed_layers {
            layer.apply(&pd.ref_pos[..nlocal], &mut th.temperature[..nlocal]);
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
/// explicit forward-Euler step and reapplies [`FixedLayer`] boundary conditions.
pub fn thermal_integrate(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
) {
    let dt = cfg.dt.unwrap_or_else(|| {
        let stage_dt = run_config.current_stage(0).dt;
        if stage_dt > 0.0 {
            stage_dt
        } else {
            atoms.dt
        }
    });
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("thermal_integrate");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_integrate");
    integrate_temperature(&mut th, &pd, nlocal, dt, &cfg.fixed_layers);
}

// ── Plugin ────────────────────────────────────────────────────────────────────

/// Registers [`PeriThermalAtom`], loads `[peri_thermal]` into
/// [`ThermalConfig`], initializes per-point thermal columns, and synchronizes
/// `#[forward]` thermal fields to ghosts — without scheduling heat conduction
/// or building a separate thermal family.
///
/// Use this alongside a mechanical plugin (`BondBasedPlugin` or
/// `PeriStatePlugin`) and the matching coupling plugin
/// ([`crate::thermo_mech::PeriThermalBondCouplingPlugin`] or
/// [`crate::thermo_mech::PeriThermalStateCouplingPlugin`]) for prescribed-
/// temperature thermoelastic problems, or when the mechanical tier owns
/// reference-family construction (e.g. with partial-volume search radii).
pub struct PeriThermalDataPlugin;

impl Plugin for PeriThermalDataPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermal_data"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Bond-based peridynamic heat conduction and thermal expansion
[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = 300.0
thermal_expansion = 0.0
surface_correction = false"#,
        )
    }

    fn build(&self, app: &mut App) {
        register_atom_data!(app, PeriThermalAtom::new());
        Config::load::<ThermalConfig>(app, "peri_thermal");

        app.add_setup_system(
            init_thermal_fields
                .after("peri_atom::peri_lattice_insert")
                .label("peri_thermal_init"),
            ScheduleSetupSet::Setup,
        );
        app.add_update_system(
            thermal_ghost_sync.label("peri_thermal_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
    }
}

/// Bond-based peridynamic heat conduction plugin for GRASS/SOIL.
///
/// Registers [`PeriThermalAtom`] (via [`PeriThermalDataPlugin`]), loads
/// `[peri_thermal]` into [`ThermalConfig`], builds (or reuses) the reference
/// peridynamic family and surface correction factors, and advances point
/// temperatures explicitly each step using the kernels in [`crate::kernel`] and
/// boundaries in [`crate::boundary`].
pub struct PeriThermalPlugin;

impl Plugin for PeriThermalPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_thermal"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(soil_core::BondPlugin);
        app.add_plugins(PeriThermalDataPlugin);
        app.add_resource(PeriThermalState::default());

        app.add_update_system(
            build_thermal_families.label("peri_thermal_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            thermal_heat_rate.label("peri_thermal_heat_rate"),
            ParticleSimScheduleSet::Force,
        );
        app.add_update_system(
            thermal_integrate.label("peri_thermal_integrate"),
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
                        th.thermal_dilatation[i] = 0.0;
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
            };
            let cfg = ThermalConfig {
                dim: Dim::Three,
                conductivity: 1.0,
                specific_heat: None,
                heat_capacity: Some(1.5e6),
                initial_temperature: 300.0,
                reference_temperature: None,
                thermal_expansion: 0.0,
                surface_correction: true,
                dt: None,
                fixed_layers: Vec::new(),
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
            let low = FixedLayer {
                axis: 0,
                side: Side::Low,
                face: dx,
                depth: dx,
                value: 500.0,
            };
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
}
