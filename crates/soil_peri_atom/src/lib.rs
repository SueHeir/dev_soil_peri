//! # soil_peri_atom — Per-point peridynamics data, materials, and point clouds
//!
//! This crate provides the per-point data structures, material system, and
//! reference-configuration point-cloud generation for peridynamics (PD)
//! simulations in dev_soil_peri:
//!
//! - **[`PeriAtom`]** — Per-point extension data (reference position, point
//!   volume, scalar damage) registered as a SOIL [`AtomData`](soil_core::AtomData) column. The
//!   point `volume` is `#[forward]` so ghost points carry it across MPI ranks
//!   (a bond force on point `i` needs the *partner's* volume `Vⱼ`).
//! - **[`PeriMaterialTable`]** — Named PD materials. Each material stores the
//!   bulk and shear moduli `K`, `μ` at the configured Poisson's ratio, the
//!   constant bond micromodulus `c = 18K_bb/(πδ⁴)`, and the critical bond
//!   stretch `s₀`, plus optional symmetric per-pair critical-stretch overrides
//!   (`[[dev_soil_peri.interfaces]]` or
//!   [`PeriMaterialTable::set_critical_stretch_ij`]). Bond-based PD fixes
//!   Poisson's ratio at ν = ¼, so the bond-based constants always use
//!   `K_bb = 2E/3`; the state-based tier reads `bulk_modulus`/`shear_modulus`,
//!   which follow `poisson_ratio`.
//! - **[`PartialVolumeScheme`]**, **[`cell_spacing`]**, & **[`cell_spacing_for_dim`]** —
//!   Shared horizon partial-volume quadrature rule (`none` or `linear`, Seleson 2014)
//!   used by bond-based, state-based, anisotropic, and thermo-mechanical PD tiers.
//! - **[`PeriLatticePlugin`]** — Generates a regular point cloud from
//!   `[[dev_soil_peri.lattice]]` config blocks: a uniform grid of points, each carrying
//!   a cell volume `Δx^dim` (default `dim = 3`, i.e. `Δx³`; `dim = 1` gives `Δx`
//!   for 1-D lines of unit cross-section and `dim = 2` gives `Δx²` for 2-D plates
//!   of unit thickness), mass `ρ·V`, and a neighbour cutoff equal to the
//!   horizon δ so SOIL's neighbour machinery sees the whole family.
//!
//! ## TOML configuration
//!
//! ```toml
//! [dev_soil_peri]
//! horizon = 0.0015          # PD horizon δ \[m\] (typically ≈ 3·spacing)
//! # plane = "strain"        # 2-D runs only: "strain" (default) or "stress"
//!
//! [[dev_soil_peri.materials]]
//! name = "pmma"
//! youngs_mod = 3.0e9        # Young's modulus E \[Pa\]
//! # poisson_ratio = 0.25    # ν — optional, default ¼ (state-based tier only)
//! density = 1190.0          # [kg/m³]
//! critical_stretch = 0.04   # s₀ (omit to derive from fracture_energy, or both to stay elastic)
//! # fracture_energy = 50.0  # G₀ [J/m²]  → s₀ = sqrt(5 G₀ / (9 K δ))
//!
//! # Optional per-pair critical-stretch override for multi-material interfaces:
//! # [[dev_soil_peri.interfaces]]
//! # material_a = "pmma"
//! # material_b = "steel"
//! # critical_stretch = inf  # or a finite non-negative stretch (e.g. 0.02)
//!
//! [[dev_soil_peri.lattice]]
//! material = "pmma"
//! min = [0.0, 0.0, 0.0]     # reference-box lower corner \[m\]
//! max = [0.05, 0.01, 0.001] # reference-box upper corner \[m\]
//! spacing = 0.0005          # point spacing Δx \[m\]
//! # dim = 3                 # optional spatial dimension (1, 2, or 3; default 3) for V = Δx^dim
//! # velocity = [0.0, 0.0, 0.0]  # optional initial velocity [m/s]
//! ```

mod deformed;
mod family;
mod images;
pub mod plane;
mod resume;
mod rows;
pub use deformed::{deformed_bond, place_references, track_displacements};
pub use images::{check_resumed_families, ImageCheck, ResumedFamilies};
pub use plane::{
    declare_dimension, declare_mechanics, dilatation_factor, LpsConstants, PlaneCondition,
};

pub use resume::{
    recover_box_crossings, refuse_lost_crossings, restore_box_crossings, UntrackedCheckpoint,
};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;

use soil_core::{
    register_atom_data, Atom, AtomDataRegistry, AtomPlugin, CommResource, Config, Domain,
    ParticleSimScheduleSet, ParticleStore, Real, ScheduleSetupSet,
};

/// Poisson's ratio is fixed at ¼ in the bond-based peridynamic model.
pub const BOND_BASED_POISSON: f64 = 0.25;

// ── Horizon quadrature helpers ───────────────────────────────────────────────

/// One-point quadrature treatment of neighbour cells that straddle the horizon.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum PartialVolumeScheme {
    /// Full cell volume inside δ, nothing outside — the bare one-point rule.
    None,
    /// Linear partial-volume weight. A cell of edge `Δx` whose centre sits at
    /// `r` contributes the fraction `(δ + Δx/2 − r)/Δx`, clamped to `[0, 1]`
    /// (Parks et al., PDLAMMPS; analysed in Seleson, *Comput. Methods Appl.
    /// Mech. Engrg.* **282** (2014) 184). The family search radius grows to
    /// `δ + Δx/2` accordingly.
    #[default]
    Linear,
}

impl PartialVolumeScheme {
    /// Reference-configuration search radius needed to capture every cell that
    /// can carry a non-zero weight.
    #[inline]
    pub fn search_radius(self, delta: f64, dx: f64) -> f64 {
        match self {
            PartialVolumeScheme::None => delta,
            PartialVolumeScheme::Linear => delta + 0.5 * dx,
        }
    }

    /// Reference-configuration search radius needed to capture every cell that
    /// can carry a non-zero weight, deriving cell edge length `dx = V^{1/dim}`
    /// from cell volume `volume` and spatial dimension `dim` (`1`, `2`, or `3`).
    #[inline]
    pub fn search_radius_for_volume(self, delta: f64, volume: f64, dim: usize) -> f64 {
        match self {
            PartialVolumeScheme::None => delta,
            PartialVolumeScheme::Linear => delta + 0.5 * cell_spacing_for_dim(volume, dim),
        }
    }

    /// Fraction of a neighbour cell of edge `dx`, centred `r` from the source
    /// point, that lies inside the horizon `delta`.
    #[inline]
    pub fn fraction(self, r: f64, delta: f64, dx: f64) -> f64 {
        match self {
            PartialVolumeScheme::None => {
                if r <= delta {
                    1.0
                } else {
                    0.0
                }
            }
            PartialVolumeScheme::Linear => {
                if dx <= 0.0 {
                    return if r <= delta { 1.0 } else { 0.0 };
                }
                if r <= delta - 0.5 * dx {
                    1.0
                } else if r < delta + 0.5 * dx {
                    (delta + 0.5 * dx - r) / dx
                } else {
                    0.0
                }
            }
        }
    }

    /// Fraction of a `dim`-dimensional neighbour cell of volume `volume = Δx^dim`,
    /// centred `r` from the source point, that lies inside the horizon `delta`.
    ///
    /// Skips computing `Δx = V^{1/dim}` when `self == PartialVolumeScheme::None`.
    #[inline]
    pub fn fraction_for_volume(self, r: f64, delta: f64, volume: f64, dim: usize) -> f64 {
        match self {
            PartialVolumeScheme::None => {
                if r <= delta {
                    1.0
                } else {
                    0.0
                }
            }
            PartialVolumeScheme::Linear => {
                self.fraction(r, delta, cell_spacing_for_dim(volume, dim))
            }
        }
    }
}

/// Horizon quadrature rule a reference family was built with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FamilyQuadrature {
    /// Partial-volume scheme that set the family search radius.
    pub partial_volume: PartialVolumeScheme,
    /// Spatial dimension used to recover `Δx = V^{1/dim}`.
    pub dim: usize,
}

impl FamilyQuadrature {
    /// Fraction of a family member's cell `volume`, at reference length `r`, inside the horizon.
    #[inline]
    pub fn fraction(self, r: f64, delta: f64, volume: f64) -> f64 {
        match self.partial_volume {
            // Membership already implies `r <= delta`.
            PartialVolumeScheme::None => 1.0,
            scheme => scheme.fraction_for_volume(r, delta, volume, self.dim),
        }
    }
}

/// Cell edge length of a `dim`-dimensional lattice point from its cell volume
/// (`Δx = V^{1/dim}` for `dim` in `{1, 2, 3}`).
///
/// - `dim == 1`: `volume` (1-D line of unit cross-sectional area, `V = Δx`)
/// - `dim == 2`: `volume.sqrt()` (2-D plate of unit thickness, `V = Δx²`)
/// - `dim == 3`: `volume.cbrt()` (3-D cell, `V = Δx³`)
///
/// Returns `0.0` for non-positive or non-finite-negative `volume`.
///
/// # Panics
///
/// Panics if `dim` is not `1`, `2`, or `3`.
#[inline]
pub fn cell_spacing_for_dim(volume: f64, dim: usize) -> f64 {
    match dim {
        1 => {
            if volume > 0.0 {
                volume
            } else {
                0.0
            }
        }
        2 => {
            if volume > 0.0 {
                volume.sqrt()
            } else {
                0.0
            }
        }
        3 => {
            if volume > 0.0 {
                volume.cbrt()
            } else {
                0.0
            }
        }
        other => panic!("cell_spacing_for_dim: dim must be 1, 2, or 3; got {other}"),
    }
}

/// Cell edge length of a 3-D point from its cell volume (`Δx = V^{1/3}`).
///
/// Equivalent to [`cell_spacing_for_dim`]`(volume, 3)`. Preserved for 3-D
/// compatibility; use [`cell_spacing_for_dim`] on 1-D or 2-D lattices where
/// `V = Δx^dim`.
#[inline]
pub fn cell_spacing(volume: f64) -> f64 {
    cell_spacing_for_dim(volume, 3)
}

// ── Config structs ───────────────────────────────────────────────────────────

/// The `[dev_soil_peri]` configuration section: horizon plus material,
/// interface-override, and lattice lists.
#[derive(Deserialize, Clone, Default)]
pub struct PondConfig {
    /// Peridynamic horizon δ \[m\] — the bond interaction radius. A point bonds to
    /// every other point within δ in the reference configuration.
    pub horizon: f64,
    /// Out-of-plane condition of a 2-D run (`"strain"` or `"stress"`); `None` means plane strain.
    #[serde(default)]
    pub plane: Option<PlaneCondition>,
    /// Material definitions (`[[dev_soil_peri.materials]]`).
    pub materials: Option<Vec<PeriMaterialDef>>,
    /// Optional per-pair material interface overrides (`[[dev_soil_peri.interfaces]]`).
    #[serde(default)]
    pub interfaces: Option<Vec<PeriInterfaceDef>>,
    /// Reference point-cloud blocks (`[[dev_soil_peri.lattice]]`).
    pub lattice: Option<Vec<LatticeDef>>,
}

fn deserialize_opt_critical_stretch<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct StretchVisitor;

    impl<'de> serde::de::Visitor<'de> for StretchVisitor {
        type Value = Option<f64>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a non-negative critical stretch float, inf, \"inf\", \"infinity\", or \"unbreakable\"")
        }

        fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
            if v.is_nan() || v < 0.0 {
                return Err(E::custom(format!(
                    "interface critical_stretch must be >= 0 or infinity, got {v}"
                )));
            }
            Ok(Some(v))
        }

        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
            if v < 0 {
                return Err(E::custom(format!(
                    "interface critical_stretch must be >= 0, got {v}"
                )));
            }
            Ok(Some(v as f64))
        }

        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v as f64))
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            match v.trim().to_ascii_lowercase().as_str() {
                "inf" | "+inf" | "infinity" | "+infinity" | "unbreakable" => {
                    Ok(Some(f64::INFINITY))
                }
                other => match other.parse::<f64>() {
                    Ok(val) if !val.is_nan() && val >= 0.0 => Ok(Some(val)),
                    _ => Err(E::custom(format!(
                        "invalid interface critical_stretch '{v}'; expected non-negative float or \"inf\""
                    ))),
                },
            }
        }
    }

    deserializer.deserialize_any(StretchVisitor)
}

/// A single `[[dev_soil_peri.interfaces]]` entry overriding pairwise bond
/// properties between two named materials symmetrically.
#[derive(Deserialize, Clone, Debug)]
pub struct PeriInterfaceDef {
    /// Name of the first material (must match an entry in `[[dev_soil_peri.materials]]`).
    pub material_a: String,
    /// Name of the second material (must match an entry in `[[dev_soil_peri.materials]]`).
    pub material_b: String,
    /// Optional critical bond stretch override `s₀_ij` for bonds connecting
    /// `material_a` and `material_b`.
    ///
    /// Accepts non-negative finite floats as well as `f64::INFINITY` (TOML
    /// `inf` or `"inf"` / `"infinity"` / `"unbreakable"`) for unbreakable
    /// multi-material interfaces independent of bulk `critical_stretch`.
    #[serde(default, deserialize_with = "deserialize_opt_critical_stretch")]
    pub critical_stretch: Option<f64>,
}

/// A single `[[dev_soil_peri.materials]]` entry.
#[derive(Deserialize, Clone)]
pub struct PeriMaterialDef {
    /// Material name, referenced by `[[dev_soil_peri.lattice]] material`.
    pub name: String,
    /// Young's modulus E \[Pa\].
    pub youngs_mod: f64,
    /// Poisson's ratio ν (dimensionless). Optional; omitted means ν = ¼, the
    /// value the bond-based model is restricted to. A state-based tier
    /// (`soil_peri_state`) honours any ν in `(-1, 0.5)`; the bond-based constants
    /// below (`micromodulus`, and `critical_stretch` derived from
    /// `fracture_energy`) are **always** built at ν = ¼ because that is a
    /// property of the bond-based model itself, not of the material.
    pub poisson_ratio: Option<f64>,
    /// Mass density ρ [kg/m³].
    pub density: f64,
    /// Critical bond stretch s₀ (dimensionless). Takes precedence over
    /// `fracture_energy` when both are given.
    pub critical_stretch: Option<f64>,
    /// Fracture energy G₀ [J/m²]. Converted to a critical stretch via
    /// `s₀ = sqrt(5 G₀ / (9 K δ))` (3-D constant-micromodulus model), or
    /// [`PlaneCondition::critical_stretch`] in 2-D.
    pub fracture_energy: Option<f64>,
}

/// Default spatial dimension (`3`) for TOML config sections that accept `dim`.
#[inline]
pub fn default_dim() -> usize {
    3
}

/// Deserializes a spatial dimension (`1`, `2`, `3`, `"1d"`, `"2d"`, `"3d"`,
/// `"one"`, `"two"`, or `"three"`) into `usize` in `{1, 2, 3}`.
pub fn deserialize_dim<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_lattice_dim(deserializer).map(usize::from)
}

fn default_lattice_dim() -> u8 {
    3
}

fn deserialize_lattice_dim<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct DimVisitor;

    impl<'de> serde::de::Visitor<'de> for DimVisitor {
        type Value = u8;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a lattice dimension (1, 2, 3, \"1d\", \"2d\", \"3d\", \"one\", \"two\", or \"three\")")
        }

        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<u8, E> {
            match v {
                1..=3 => Ok(v as u8),
                other => Err(E::custom(format!(
                    "unsupported lattice dimension {other}; expected 1, 2, or 3"
                ))),
            }
        }

        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<u8, E> {
            match v {
                1..=3 => Ok(v as u8),
                other => Err(E::custom(format!(
                    "unsupported lattice dimension {other}; expected 1, 2, or 3"
                ))),
            }
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<u8, E> {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "1d" | "one" => Ok(1),
                "2" | "2d" | "two" => Ok(2),
                "3" | "3d" | "three" => Ok(3),
                other => Err(E::custom(format!(
                    "unsupported lattice dimension '{other}'; expected 1, 2, 3, \"one\", \"two\", or \"three\""
                ))),
            }
        }
    }

    deserializer.deserialize_any(DimVisitor)
}

/// Computes the per-point cell volume `dx^dim` for a uniform lattice of spacing
/// `dx` and spatial dimension `dim` (`1`, `2`, or `3`).
///
/// - `dim == 1`: `dx` (1-D line of unit cross-sectional area)
/// - `dim == 2`: `dx * dx` (2-D plate of unit thickness)
/// - `dim == 3`: `dx * dx * dx` (3-D cell)
///
/// # Panics
///
/// Panics if `dx` is non-positive or non-finite, or if `dim` is not `1`, `2`,
/// or `3`.
#[inline]
pub fn lattice_cell_volume(dx: f64, dim: u8) -> f64 {
    assert!(
        dx > 0.0 && dx.is_finite(),
        "dev_soil_peri.lattice spacing must be finite and > 0, got {dx}"
    );
    match dim {
        1 => dx,
        2 => dx * dx,
        3 => dx * dx * dx,
        other => panic!("dev_soil_peri.lattice dim must be 1, 2, or 3; got {other}"),
    }
}

/// A single `[[dev_soil_peri.lattice]]` point-cloud block.
#[derive(Deserialize, Clone)]
pub struct LatticeDef {
    /// Name of the material these points are made of.
    pub material: String,
    /// Reference-box lower corner \[m\].
    pub min: [f64; 3],
    /// Reference-box upper corner \[m\].
    pub max: [f64; 3],
    /// Point spacing Δx \[m\]. The cell volume per point is `Δx^dim`.
    pub spacing: f64,
    /// Spatial dimension `dim` (`1`, `2`, or `3`; default `3`) used to scale
    /// each point's cell volume as `V = Δx^dim` (and mass `ρ·V`).
    #[serde(default = "default_lattice_dim", deserialize_with = "deserialize_lattice_dim")]
    pub dim: u8,
    /// Optional uniform initial velocity [m/s].
    pub velocity: Option<[f64; 3]>,
}

// ── Material table ────────────────────────────────────────────────────────────

/// A resolved PD material: density plus the precomputed bond constants for the
/// configured horizon.
#[derive(Clone, Debug)]
pub struct PeriMaterial {
    /// Material name.
    pub name: String,
    /// Mass density ρ [kg/m³].
    pub density: f64,
    /// Young's modulus E \[Pa\].
    pub youngs_mod: f64,
    /// Poisson's ratio ν (dimensionless). Defaults to [`BOND_BASED_POISSON`].
    pub poisson_ratio: f64,
    /// Bulk modulus K = E / (3(1 − 2ν)) at the **configured** ν \[Pa\]. With the
    /// default ν = ¼ this is 2E/3, the bond-based value.
    pub bulk_modulus: f64,
    /// Shear modulus μ = E / (2(1 + ν)) at the **configured** ν \[Pa\]. With the
    /// default ν = ¼ this is 2E/5.
    pub shear_modulus: f64,
    /// Constant bond micromodulus c = 18K_bb / (πδ⁴) [N/m⁶], with
    /// K_bb = 2E/3 the ν = ¼ bulk modulus the bond-based model is tied to, or
    /// [`PlaneCondition::micromodulus`] in 2-D.
    /// Independent of `poisson_ratio` by construction.
    pub micromodulus: f64,
    /// Critical bond stretch s₀ (dimensionless). `INFINITY` ⇒ unbreakable
    /// (purely elastic).
    pub critical_stretch: f64,
}

/// Timestep \[s\] of the current step's drift, added by the plugin that keeps `Atom::dt` in step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepTimestep(pub f64);

/// Named PD materials with their precomputed bond constants. Added as a
/// resource by [`PeriAtomPlugin`].
#[derive(Clone, Debug, Default)]
pub struct PeriMaterialTable {
    /// The horizon δ \[m\] these constants were built for.
    pub horizon: f64,
    /// Resolved materials, indexed by atom type.
    pub materials: Vec<PeriMaterial>,
    /// Optional flat row-major `ntypes * ntypes` per-pair critical-stretch
    /// override table, indexed as `ti * materials.len() + tj`. Empty when no
    /// interface overrides are configured.
    ///
    /// Stored as a flat SoA buffer (no per-pair maps or hashing) so hot bond
    /// loops stay allocation-free and GPU-compatible.
    pub critical_stretch_overrides: Vec<Option<f64>>,
    /// Quadrature rule of the reference family, set by the plugin that builds it.
    pub family: Option<FamilyQuadrature>,
    /// Plane condition of a 2-D run, set by [`declare_dimension`]; `None` otherwise.
    pub planar: Option<PlaneCondition>,
}

/// Volume and edge length of one point's cell, from [`PeriMaterialTable::cell_of`].
#[derive(Clone, Copy, Debug)]
pub struct PointCell {
    volume: f64,
    edge: f64,
}

/// Mean of both fractions, or zero if either endpoint excludes the other.
#[inline]
fn mean_fraction(fraction_i: f64, fraction_j: f64) -> f64 {
    if fraction_i <= 0.0 || fraction_j <= 0.0 {
        return 0.0;
    }
    0.5 * (fraction_i + fraction_j)
}

impl PeriMaterialTable {
    /// Builds the table from the parsed `[dev_soil_peri]` config, precomputing the
    /// bond constants for the given horizon and applying any configured
    /// `[[dev_soil_peri.interfaces]]` per-pair critical-stretch overrides.
    pub fn from_config(cfg: &PondConfig) -> Self {
        let horizon = cfg.horizon;
        assert!(horizon > 0.0, "dev_soil_peri.horizon must be > 0");

        let mut materials = Vec::new();
        if let Some(defs) = &cfg.materials {
            for def in defs {
                // Bond-based PD fixes ν = ¼  ⇒  K_bb = E / (3(1 − 2ν)) = 2E/3.
                // Every bond-based constant below is built from K_bb, so a
                // material that declares a different ν for the state-based
                // tier leaves the bond-based model bit-for-bit unchanged.
                let k_bb = def.youngs_mod / (3.0 * (1.0 - 2.0 * BOND_BASED_POISSON));
                let c = 18.0 * k_bb / (std::f64::consts::PI * horizon.powi(4));
                let s0 = match (def.critical_stretch, def.fracture_energy) {
                    (Some(s0), _) => s0,
                    (None, Some(g0)) => (5.0 * g0 / (9.0 * k_bb * horizon)).sqrt(),
                    (None, None) => f64::INFINITY, // elastic, never breaks
                };
                let nu = def.poisson_ratio.unwrap_or(BOND_BASED_POISSON);
                assert!(
                    nu > -1.0 && nu < 0.5,
                    "dev_soil_peri.materials '{}': poisson_ratio must lie in (-1, 0.5), got {nu}",
                    def.name
                );
                materials.push(PeriMaterial {
                    name: def.name.clone(),
                    density: def.density,
                    youngs_mod: def.youngs_mod,
                    poisson_ratio: nu,
                    bulk_modulus: def.youngs_mod / (3.0 * (1.0 - 2.0 * nu)),
                    shear_modulus: def.youngs_mod / (2.0 * (1.0 + nu)),
                    micromodulus: c,
                    critical_stretch: s0,
                });
            }
        }
        let mut table = PeriMaterialTable {
            horizon,
            materials,
            critical_stretch_overrides: Vec::new(),
            family: None,
            planar: None,
        };
        if let Some(interfaces) = &cfg.interfaces {
            for iface in interfaces {
                if let Some(s0) = iface.critical_stretch {
                    table.set_critical_stretch_between(
                        &iface.material_a,
                        &iface.material_b,
                        Some(s0),
                    );
                }
            }
        }
        table
    }

    /// Records the family's quadrature rule unless one is already set, and returns the active rule.
    pub fn record_family(
        &mut self,
        partial_volume: PartialVolumeScheme,
        dim: usize,
    ) -> FamilyQuadrature {
        *self.family.get_or_insert(FamilyQuadrature {
            partial_volume,
            dim,
        })
    }

    /// Partial-volume fraction of a family member with cell `volume` at reference length `r`.
    #[inline]
    pub fn family_fraction(&self, r: f64, volume: f64) -> f64 {
        self.family
            .map_or(1.0, |family| family.fraction(r, self.horizon, volume))
    }

    /// Mean of both endpoints' partial-volume fractions, or zero if either endpoint excludes the other.
    #[inline]
    pub fn pair_fraction(&self, r: f64, volume_i: f64, volume_j: f64) -> f64 {
        let fraction_j = self.family_fraction(r, volume_j);
        if volume_i == volume_j {
            return fraction_j;
        }
        mean_fraction(self.family_fraction(r, volume_i), fraction_j)
    }

    /// The cell of row `i`, read once before a loop over its bonds.
    #[inline]
    pub fn cell_of(&self, pd: &PeriAtom, i: usize) -> PointCell {
        let edge = match self.family {
            Some(FamilyQuadrature { partial_volume: PartialVolumeScheme::Linear, dim }) => {
                pd.cell_edge(i, dim)
            }
            _ => 0.0,
        };
        PointCell { volume: pd.volume[i], edge }
    }

    /// [`Self::family_fraction`] for the cell of row `j`, a partner of the point with cell `own`.
    #[inline]
    pub fn family_fraction_of(&self, pd: &PeriAtom, own: PointCell, r: f64, j: usize) -> f64 {
        match self.family {
            Some(FamilyQuadrature { partial_volume: PartialVolumeScheme::Linear, dim }) => {
                let edge = if pd.volume[j] == own.volume { own.edge } else { pd.cell_edge(j, dim) };
                PartialVolumeScheme::Linear.fraction(r, self.horizon, edge)
            }
            // Membership already implies `r <= horizon`.
            _ => 1.0,
        }
    }

    /// [`Self::pair_fraction`] for the point with cell `own` and its partner in row `j`.
    #[inline]
    pub fn pair_fraction_of(&self, pd: &PeriAtom, own: PointCell, r: f64, j: usize) -> f64 {
        let fraction_j = self.family_fraction_of(pd, own, r, j);
        if pd.volume[j] == own.volume {
            return fraction_j;
        }
        let fraction_i = match self.family {
            Some(FamilyQuadrature { partial_volume: PartialVolumeScheme::Linear, .. }) => {
                PartialVolumeScheme::Linear.fraction(r, self.horizon, own.edge)
            }
            _ => 1.0,
        };
        mean_fraction(fraction_i, fraction_j)
    }

    /// Index of a material by name.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.materials.iter().position(|m| m.name == name)
    }

    /// Sets (or clears, when `None`) a symmetric critical-stretch override for
    /// bonds connecting material types `ti` and `tj` (applied to both `(ti, tj)`
    /// and `(tj, ti)`).
    ///
    /// Supports `Some(f64::INFINITY)` for unbreakable multi-material interfaces
    /// independently of either bulk material's `critical_stretch`.
    ///
    /// # Panics
    ///
    /// Panics if `ti` or `tj` is out of range, or if `s0` is `Some(v)` where
    /// `v.is_nan()` or `v < 0.0`.
    pub fn set_critical_stretch_ij(&mut self, ti: usize, tj: usize, s0: Option<f64>) {
        let n = self.materials.len();
        assert!(
            ti < n && tj < n,
            "material index ({ti}, {tj}) out of range for {n} materials"
        );
        if let Some(v) = s0 {
            assert!(
                !v.is_nan() && v >= 0.0,
                "interface critical_stretch must be >= 0 or infinity, got {v}"
            );
        }
        let needed = n * n;
        if self.critical_stretch_overrides.len() < needed {
            self.critical_stretch_overrides.resize(needed, None);
        }
        self.critical_stretch_overrides[ti * n + tj] = s0;
        self.critical_stretch_overrides[tj * n + ti] = s0;
    }

    /// Sets (or clears, when `None`) a symmetric critical-stretch override for
    /// bonds connecting the two named materials.
    ///
    /// # Panics
    ///
    /// Panics if either material name is unknown, or if `s0` is `Some(v)` where
    /// `v.is_nan()` or `v < 0.0`.
    pub fn set_critical_stretch_between(&mut self, mat_a: &str, mat_b: &str, s0: Option<f64>) {
        let ti = self.index_of(mat_a).unwrap_or_else(|| {
            panic!("dev_soil_peri.interfaces references unknown material '{mat_a}'")
        });
        let tj = self.index_of(mat_b).unwrap_or_else(|| {
            panic!("dev_soil_peri.interfaces references unknown material '{mat_b}'")
        });
        self.set_critical_stretch_ij(ti, tj, s0);
    }

    /// Effective micromodulus for a bond between two material types — the
    /// arithmetic mean of the two single-material micromoduli.
    #[inline]
    pub fn micromodulus_ij(&self, ti: usize, tj: usize) -> f64 {
        0.5 * (self.materials[ti].micromodulus + self.materials[tj].micromodulus)
    }

    /// Critical stretch for a bond between two material types.
    ///
    /// Returns the configured per-pair interface override when present
    /// (including `f64::INFINITY` for unbreakable multi-material interfaces),
    /// otherwise falls back to the smaller of the two bulk critical stretches
    /// (the bond fails at the weaker endpoint).
    #[inline]
    pub fn critical_stretch_ij(&self, ti: usize, tj: usize) -> f64 {
        let n = self.materials.len();
        if let Some(Some(override_s0)) = self.critical_stretch_overrides.get(ti * n + tj) {
            return *override_s0;
        }
        self.materials[ti]
            .critical_stretch
            .min(self.materials[tj].critical_stretch)
    }
}

// ── Per-point data ────────────────────────────────────────────────────────────

/// Per-point peridynamic extension data, registered as a SOIL [`AtomData`](soil_core::AtomData)
/// column.
///
/// - `ref_pos` — the **reference** (undeformed) position. Marked `#[forward]`
///   so ghost points carry their reference coordinates for nonlocal operators
///   that depend on the reference bond vector `ξ` (e.g. directional surface
///   corrections).
/// - `volume` — the cell volume Δx³ represented by the point. Marked
///   `#[forward]` so a ghost point carries its volume to the rank that needs it
///   when summing `Vⱼ` into a bond force.
/// - `damage` — the fraction of the point's bonds that have broken, in `[0, 1]`.
///   This is the field a crack shows up in.
/// - `displacement` — the total displacement, with every crossing of a periodic box. Kept by
///   [`track_displacements`] and marked `#[forward]`; `NaN` in a run without that system.
/// - `plane` — the plane condition of a 2-D run, so that a checkpoint records it.
#[derive(Clone)]
pub struct PeriAtom {
    /// Reference (undeformed) position \[m\].
    pub ref_pos: Vec<[f64; 3]>,
    /// Cell volume represented by the point \[m³\].
    pub volume: Vec<f64>,
    /// Initial bond count of the point (the damage denominator). Set once in
    /// the reference configuration when the family is built.
    pub n0: Vec<f64>,
    /// Local damage: fraction of broken bonds, in `[0, 1]`.
    pub damage: Vec<f64>,
    /// Total displacement, box crossings included \[m\]; `NaN` if it is not tracked.
    pub displacement: Vec<[f64; 3]>,
    /// Reference place next to the present copy of every row, set by [`place_references`]; empty before.
    pub place: Vec<[i32; 3]>,
    /// Width of the box that the reference positions belong to \[m\]; `NaN` before the first step.
    pub reference_box: [f64; 3],
    /// Width of the box in the last step \[m\], for checkpoints.
    pub(crate) current_box: [f64; 3],
    /// Width at which a resumed checkpoint was written where the box now has another, otherwise `NaN`;
    /// infinite if the checkpoint did not record it.
    pub(crate) other_box: [f64; 3],
    /// Width of the box in which a checkpoint was resumed, before the first step.
    pub(crate) resumed_box: [f64; 3],
    /// [`PlaneCondition::code`] of a 2-D mechanical run, otherwise zero.
    pub plane: Vec<f64>,
    /// Volume of every row and the cell edge that belongs to it, set by [`place_references`].
    pub(crate) edges: Vec<[f64; 2]>,
    /// Dimension of [`Self::edges`].
    pub(crate) edge_dim: usize,
}

impl Default for PeriAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriAtom {
    /// Creates an empty `PeriAtom` with no points. Columns are appended during
    /// lattice generation.
    pub fn new() -> Self {
        PeriAtom {
            ref_pos: Vec::new(),
            volume: Vec::new(),
            n0: Vec::new(),
            damage: Vec::new(),
            displacement: Vec::new(),
            place: Vec::new(),
            reference_box: [f64::NAN; 3],
            current_box: [f64::NAN; 3],
            other_box: [f64::NAN; 3],
            resumed_box: [f64::NAN; 3],
            plane: Vec::new(),
            edges: Vec::new(),
            edge_dim: 0,
        }
    }

    /// Stores the cell edge of every row, so that the bond loops need no root.
    pub(crate) fn store_edges(&mut self, dim: usize) {
        if self.edge_dim != dim {
            self.edges.clear();
            self.edge_dim = dim;
        }
        self.edges.resize(self.volume.len(), [f64::NAN; 2]);
        for (edge, &volume) in self.edges.iter_mut().zip(&self.volume) {
            if edge[0] != volume {
                *edge = [volume, cell_spacing_for_dim(volume, dim)];
            }
        }
    }

    /// Cell edge length of row `j`, equal to [`cell_spacing_for_dim`] of its volume.
    ///
    /// The stored edge counts only for the volume it was computed from, so a row that was moved,
    /// added or given another volume since is never read with a wrong edge.
    #[inline]
    pub fn cell_edge(&self, j: usize, dim: usize) -> f64 {
        let volume = self.volume[j];
        match self.edges.get(j) {
            Some(&[of, edge]) if of == volume && self.edge_dim == dim => edge,
            _ => cell_spacing_for_dim(volume, dim),
        }
    }

    /// [`PartialVolumeScheme::fraction_for_volume`] for the cell of row `j`.
    #[inline]
    pub fn cell_fraction(
        &self,
        scheme: PartialVolumeScheme,
        r: f64,
        delta: f64,
        j: usize,
        dim: usize,
    ) -> f64 {
        match scheme {
            PartialVolumeScheme::None => scheme.fraction(r, delta, 0.0),
            PartialVolumeScheme::Linear => scheme.fraction(r, delta, self.cell_edge(j, dim)),
        }
    }
}

// ── Plugins ───────────────────────────────────────────────────────────────────

/// Registers [`PeriAtom`] and builds the [`PeriMaterialTable`] from `[dev_soil_peri]` config.
pub struct PeriAtomPlugin;

impl Plugin for PeriAtomPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Peridynamic horizon and materials
[dev_soil_peri]
horizon = 0.0015

[[dev_soil_peri.materials]]
name = "pmma"
youngs_mod = 3.0e9
density = 1190.0
critical_stretch = 0.04"#,
        )
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(AtomPlugin);

        register_atom_data!(app, PeriAtom::new());

        let cfg = Config::load::<PondConfig>(app, "dev_soil_peri");
        let table = PeriMaterialTable::from_config(&cfg);

        app.add_resource(cfg);
        app.add_resource(table);
        app.add_setup_system(set_pd_ntypes, ScheduleSetupSet::Setup);
        app.add_resource(ResumedFamilies::default());
        app.add_update_system(
            plane::check_checkpoint_plane.label("peri_check_checkpoint_plane"),
            ParticleSimScheduleSet::Setup,
        );
        app.add_resource(UntrackedCheckpoint::default());
        app.add_update_system(
            restore_box_crossings.after("peri_check_checkpoint_plane"),
            ParticleSimScheduleSet::Setup,
        );
        app.add_update_system(
            track_displacements.after(soil_core::PBC),
            ParticleSimScheduleSet::PreExchange,
        );
        // Ghost points exist from here on, the rule of the families only before the forces.
        app.add_update_system(
            recover_box_crossings.label("peri_recover_box_crossings"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            place_references.after("peri_recover_box_crossings"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            check_resumed_families.label("peri_check_resumed_families"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            family::refuse_points_without_family.before("peri_check_resumed_families"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            refuse_lost_crossings.after("peri_check_resumed_families"),
            ParticleSimScheduleSet::PreForce,
        );
    }
}

/// Setup system that sets `Atom::ntypes` from the number of registered materials.
fn set_pd_ntypes(mut atoms: ResMut<Atom>, table: Res<PeriMaterialTable>) {
    atoms.ntypes = table.materials.len().max(1);
}

/// Generates the reference point cloud from `[[dev_soil_peri.lattice]]` blocks, once per simulation.
pub struct PeriLatticePlugin;

impl Plugin for PeriLatticePlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn build(&self, app: &mut App) {
        // Must run after domain decomposition so each rank's subdomain bounds
        // are populated before points are placed and filtered to the subdomain.
        app.add_setup_system(
            peri_lattice_insert
                .after("domain_read_input")
                .run_if(first_stage_only()),
            ScheduleSetupSet::Setup,
        );
    }
}

/// Whether `pos` lies inside this rank's subdomain, using a half-open interval
/// `[sub_domain_low, sub_domain_high)` per axis.
#[inline]
fn owns_position(domain: &Domain, pos: &[f64; 3]) -> bool {
    (0..3).all(|d| pos[d] >= domain.sub_domain_low[d] && pos[d] < domain.sub_domain_high[d])
}

/// Reserve a deterministic tag interval immediately after existing atom tags.
///
/// A lattice cannot use a rank-local offset (MPI ranks would then reuse tags),
/// nor may it overlap a pre-existing atom set. The caller supplies the global
/// maximum existing tag, obtained collectively before insertion.
fn lattice_tag_first(max_existing_tag: u32, lattice_cells: u64) -> u32 {
    let available = u64::from(u32::MAX) - u64::from(max_existing_tag);
    assert!(
        lattice_cells <= available,
        "dev_soil_peri lattice tag interval exceeds u32::MAX"
    );
    u32::try_from(u64::from(max_existing_tag) + 1)
        .expect("validated lattice tag interval must fit u32")
}

/// Everything one peridynamic point needs in its core and PD rows.
///
/// The row itself is created by [`ParticleStore`]; this record only carries the
/// values written into a row that already exists, so a structural edit can
/// never be expressed here.
#[derive(Clone, Copy, Debug)]
struct PeriPoint {
    tag: u32,
    pos: [f64; 3],
    vel: [f64; 3],
    mass: f64,
    inv_mass: f64,
    volume: f64,
    horizon: f64,
    mat_idx: u32,
}

/// Appends one locally-owned peridynamic point.
///
/// Growing the particle store is a structural operation: the core SoA and every
/// registered `AtomData` column must gain their row together or not at all.
/// [`ParticleStore::push_default_local`] is the public seam that guarantees
/// that, so this function only fills the row it returns.
///
/// The global count handed to the store is provisional: a rank-local append
/// cannot know the global total. [`peri_lattice_insert`] installs the
/// collectively reduced count with [`Atom::set_global_natoms`] once the whole
/// cloud is placed.
fn insert_peri_point(atoms: &mut Atom, registry: &AtomDataRegistry, point: PeriPoint) {
    let provisional_natoms = atoms
        .natoms()
        .checked_add(1)
        .expect("global peridynamic point count overflow during lattice insertion");
    ParticleStore::new(atoms, registry)
        .push_default_local(provisional_natoms)
        .expect("registered peridynamic rows must accept transactional insertion");

    let i = atoms.len() - 1;

    // Base SOIL atom columns — writes into the row the store just created.
    atoms.tag[i] = point.tag;
    atoms.origin_index[i] = 0;
    atoms.cutoff_radius[i] = point.horizon as Real;
    atoms.image[i] = [0, 0, 0];
    atoms.is_ghost[i] = false;
    atoms.pos[i] = [
        point.pos[0] as Real,
        point.pos[1] as Real,
        point.pos[2] as Real,
    ];
    atoms.vel[i] = [
        point.vel[0] as Real,
        point.vel[1] as Real,
        point.vel[2] as Real,
    ];
    atoms.force[i] = [0.0; 3];
    atoms.mass[i] = point.mass as Real;
    atoms.inv_mass[i] = point.inv_mass as Real;
    atoms.atom_type[i] = point.mat_idx;

    // PD columns. `n0` is filled when the family is built.
    let mut pd = registry.expect_mut::<PeriAtom>("insert_peri_point");
    pd.ref_pos[i] = point.pos;
    pd.volume[i] = point.volume;
    pd.n0[i] = 0.0;
    pd.damage[i] = 0.0;
}

/// Setup system: lays down a uniform grid of points for every `[[dev_soil_peri.lattice]]`
/// block, placing each point at a cell centre and giving it a cell volume,
/// mass, horizon cutoff, and the configured material type.
fn peri_lattice_insert(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<PondConfig>,
    table: Res<PeriMaterialTable>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
) {
    let lattices = match &cfg.lattice {
        Some(l) if !l.is_empty() => l,
        _ => return,
    };

    let horizon = table.horizon;

    // Tags are a function of the declarative lattice cell, not of the local
    // insertion count. Every rank iterates the same lattice, then retains only
    // its subdomain; a rank-local counter would duplicate tags across an MPI
    // split and make cross-rank BondStore partners ambiguous. Use the global
    // pre-insertion maximum plus one, so the interval is both decomposition
    // invariant and disjoint from every pre-existing tag.
    let lattice_cells_total: u64 = lattices
        .iter()
        .map(|lat| {
            let n: [i64; 3] = std::array::from_fn(|d| {
                (((lat.max[d] - lat.min[d]) / lat.spacing).round() as i64).max(0)
            });
            (n[0] as u64) * (n[1] as u64) * (n[2] as u64)
        })
        .sum();
    let local_max = atoms.get_max_tag();
    // SOIL supplies a deterministic MIN reduction; negation gives MAX. u32
    // tags are exactly representable as f64, so this cannot lose an identity.
    let max_existing_tag = -comm.all_reduce_min_f64(-(local_max as f64)) as u32;
    let lattice_tag_first = lattice_tag_first(max_existing_tag, lattice_cells_total);

    // The authoritative global count is reinstalled from a collective reduction
    // once every rank has placed its share; see the end of this function.
    let natoms_before = atoms.natoms();

    let mut lattice_tag_base = 0u64;
    let mut placed: u64 = 0;

    for lat in lattices {
        let mat_idx = table.index_of(&lat.material).unwrap_or_else(|| {
            panic!(
                "dev_soil_peri.lattice references unknown material '{}'",
                lat.material
            )
        });
        let density = table.materials[mat_idx].density;
        let dx = lat.spacing;
        let volume = lattice_cell_volume(dx, lat.dim);
        let mass = density * volume;
        let inv_mass = 1.0 / mass;
        let vel = lat.velocity.unwrap_or([0.0; 3]);

        // Number of cells along each axis; points sit at cell centres so the
        // reference box [min, max] is tiled by Δx³ cells.
        let n: [i64; 3] =
            std::array::from_fn(|d| (((lat.max[d] - lat.min[d]) / dx).round() as i64).max(0));
        let lattice_cells = (n[0] as u64) * (n[1] as u64) * (n[2] as u64);

        for ix in 0..n[0] {
            for iy in 0..n[1] {
                for iz in 0..n[2] {
                    let pos = [
                        lat.min[0] + (ix as f64 + 0.5) * dx,
                        lat.min[1] + (iy as f64 + 0.5) * dx,
                        lat.min[2] + (iz as f64 + 0.5) * dx,
                    ];
                    let linear = ((ix as u64 * n[1] as u64) + iy as u64) * n[2] as u64 + iz as u64;
                    let tag =
                        u32::try_from(u64::from(lattice_tag_first) + lattice_tag_base + linear)
                            .expect("validated lattice tag interval must fit u32");

                    if !owns_position(&domain, &pos) {
                        continue;
                    }

                    insert_peri_point(
                        &mut atoms,
                        &registry,
                        PeriPoint {
                            tag,
                            pos,
                            vel,
                            mass,
                            inv_mass,
                            volume,
                            horizon,
                            mat_idx: mat_idx as u32,
                        },
                    );

                    placed += 1;
                }
            }
        }
        lattice_tag_base += lattice_cells;
    }

    let total = comm.all_reduce_sum_f64(placed as f64) as u64;
    // Each rank appended with a provisional rank-local count. Only now, after a
    // collective reduction, is the true global total known — install it so
    // `Atom::natoms()` means the same thing on every rank.
    atoms.set_global_natoms(
        natoms_before
            .checked_add(total)
            .expect("global peridynamic point count overflow"),
    );
    if comm.rank() == 0 {
        println!("PeriLattice: placed {total} peridynamic points");
    }
}

#[cfg(test)]
mod lattice_tag_tests {
    use super::lattice_tag_first;

    #[test]
    fn lattice_tags_follow_the_global_existing_maximum() {
        assert_eq!(lattice_tag_first(0, 3), 1);
        assert_eq!(lattice_tag_first(41, 3), 42);
    }

    #[test]
    fn a_rank_partition_preserves_each_lattice_cells_tag() {
        // A two-rank x split might retain cells 0..4 on rank 0 and 5..9 on
        // rank 1. Both must retain the tags from the one-rank traversal rather
        // than renumbering from a local insertion counter.
        let first = lattice_tag_first(41, 10);
        let serial: Vec<u32> = (0..10).map(|cell| first + cell).collect();
        let rank_zero: Vec<u32> = (0..5).map(|cell| first + cell).collect();
        let rank_one: Vec<u32> = (5..10).map(|cell| first + cell).collect();
        assert_eq!([rank_zero, rank_one].concat(), serial);
    }

    #[test]
    #[should_panic(expected = "exceeds u32::MAX")]
    fn lattice_tag_interval_rejects_unaddressable_clouds() {
        lattice_tag_first(u32::MAX - 1, 2);
    }
}

#[cfg(test)]
mod lattice_volume_tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use soil_core::{
        CommunicationPlugin, DomainPlugin, GroupPlugin, NeighborPlugin, ParticleSimScheduleSet,
        RunPlugin,
    };

    #[test]
    fn lattice_cell_volume_scales_as_dx_pow_dim() {
        let dx = 0.005;
        assert_eq!(lattice_cell_volume(dx, 1), dx);
        assert_eq!(lattice_cell_volume(dx, 2), dx * dx);
        assert_eq!(lattice_cell_volume(dx, 3), dx * dx * dx);
    }

    #[test]
    #[should_panic(expected = "dim must be 1, 2, or 3")]
    fn lattice_cell_volume_rejects_invalid_dim() {
        lattice_cell_volume(0.01, 4);
    }

    #[test]
    #[should_panic(expected = "spacing must be finite and > 0")]
    fn lattice_cell_volume_rejects_nonpositive_spacing() {
        lattice_cell_volume(0.0, 1);
    }

    fn run_lattice_dim_case(dim_line: &str) -> (usize, Vec<f64>, Vec<f64>, Vec<f64>) {
        let toml_str = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.02
x_high = 0.05
y_low = -0.02
y_high = 0.05
z_low = -0.02
z_high = 0.05
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.02
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.015

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e9
density = 2.5

[[dev_soil_peri.lattice]]
material = "mat"
min = [0.0, 0.0, 0.0]
max = [0.02, 0.005, 0.005]
spacing = 0.005
{dim_line}

[run]
steps = 1
dt = 1.0e-6
"#
        );

        let mut app = App::new();
        app.add_resource(Config::from_str(&toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin);

        let out = Arc::new(Mutex::new((0usize, Vec::new(), Vec::new(), Vec::new())));
        let sink = Arc::clone(&out);
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("lattice_volume_test");
                let mut guard = sink.lock().unwrap();
                guard.0 = nlocal;
                guard.1 = pd.volume[..nlocal].to_vec();
                guard.2 = atoms.mass[..nlocal].to_vec();
                guard.3 = atoms.inv_mass[..nlocal].to_vec();
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let guard = out.lock().unwrap();
        guard.clone()
    }

    pub(crate) fn peri_lattice_plugin_assigns_dim_scaled_volumes_and_masses() {
        let dx = 0.005f64;
        let rho = 2.5f64;

        for (dim_line, expected_vol) in [
            ("", dx * dx * dx),
            ("dim = 3", dx * dx * dx),
            ("dim = \"three\"", dx * dx * dx),
            ("dim = 2", dx * dx),
            ("dim = \"2d\"", dx * dx),
            ("dim = 1", dx),
            ("dim = \"one\"", dx),
        ] {
            let (n, vols, masses, inv_masses) = run_lattice_dim_case(dim_line);
            assert_eq!(n, 4, "expected 4 points for {dim_line:?}");
            for i in 0..n {
                assert!(
                    (vols[i] - expected_vol).abs() <= 1.0e-18,
                    "dim_line={dim_line:?}: vol[{}]={} expected={}",
                    i,
                    vols[i],
                    expected_vol
                );
                let expected_mass = rho * expected_vol;
                assert!(
                    (masses[i] - expected_mass).abs() <= 1.0e-12 * expected_mass,
                    "dim_line={dim_line:?}: mass[{}]={} expected={}",
                    i,
                    masses[i],
                    expected_mass
                );
                assert!(
                    (inv_masses[i] - 1.0 / expected_mass).abs() <= 1.0e-12 / expected_mass,
                    "dim_line={dim_line:?}: inv_mass[{}]={}",
                    i,
                    inv_masses[i]
                );
            }
        }
    }
}

#[cfg(test)]
mod interface_critical_stretch_tests {
    use super::*;

    fn two_material_config(interfaces: Option<Vec<PeriInterfaceDef>>) -> PondConfig {
        PondConfig {
            plane: None,
            horizon: 0.003,
            materials: Some(vec![
                PeriMaterialDef {
                    name: "mat_a".to_string(),
                    youngs_mod: 3.0e9,
                    poisson_ratio: None,
                    density: 1200.0,
                    critical_stretch: Some(0.01),
                    fracture_energy: None,
                },
                PeriMaterialDef {
                    name: "mat_b".to_string(),
                    youngs_mod: 6.0e9,
                    poisson_ratio: None,
                    density: 2400.0,
                    critical_stretch: Some(0.03),
                    fracture_energy: None,
                },
            ]),
            interfaces,
            lattice: None,
        }
    }

    #[test]
    fn critical_stretch_ij_defaults_to_min_of_bulk() {
        let table = PeriMaterialTable::from_config(&two_material_config(None));
        assert_eq!(table.critical_stretch_ij(0, 0), 0.01);
        assert_eq!(table.critical_stretch_ij(1, 1), 0.03);
        assert_eq!(table.critical_stretch_ij(0, 1), 0.01);
        assert_eq!(table.critical_stretch_ij(1, 0), 0.01);
    }

    #[test]
    fn critical_stretch_ij_interface_override_supports_infinity_and_finite_values() {
        let mut table = PeriMaterialTable::from_config(&two_material_config(None));

        // Unbreakable multi-material interface independent of finite bulk critical_stretch.
        table.set_critical_stretch_ij(0, 1, Some(f64::INFINITY));
        assert!(table.critical_stretch_ij(0, 1).is_infinite());
        assert!(table.critical_stretch_ij(1, 0).is_infinite());
        // Bulk pairs unchanged.
        assert_eq!(table.critical_stretch_ij(0, 0), 0.01);
        assert_eq!(table.critical_stretch_ij(1, 1), 0.03);

        // Weaker finite interface override.
        table.set_critical_stretch_between("mat_a", "mat_b", Some(0.004));
        assert_eq!(table.critical_stretch_ij(0, 1), 0.004);
        assert_eq!(table.critical_stretch_ij(1, 0), 0.004);

        // Stronger finite interface override.
        table.set_critical_stretch_between("mat_b", "mat_a", Some(0.05));
        assert_eq!(table.critical_stretch_ij(0, 1), 0.05);
        assert_eq!(table.critical_stretch_ij(1, 0), 0.05);

        // Clearing reverts to min(s0_i, s0_j).
        table.set_critical_stretch_ij(0, 1, None);
        assert_eq!(table.critical_stretch_ij(0, 1), 0.01);
        assert_eq!(table.critical_stretch_ij(1, 0), 0.01);
    }

    #[test]
    fn pond_config_interfaces_toml_deserialization() {
        for (iface_val, expected) in [
            ("inf", f64::INFINITY),
            ("\"inf\"", f64::INFINITY),
            ("\"infinity\"", f64::INFINITY),
            ("\"unbreakable\"", f64::INFINITY),
            ("0.025", 0.025),
            ("0.0", 0.0),
        ] {
            let toml_str = format!(
                r#"
[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 3.0e9
density = 1200.0
critical_stretch = 0.01

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 6.0e9
density = 2400.0
critical_stretch = 0.02

[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = {iface_val}
"#
            );
            let mut app = App::new();
            app.add_resource(Config::from_str(&toml_str));
            app.add_plugins(PeriAtomPlugin);
            let table = app
                .get_resource_ref::<PeriMaterialTable>()
                .expect("PeriMaterialTable registered");
            assert_eq!(
                table.critical_stretch_ij(0, 1),
                expected,
                "failed for iface_val={iface_val}"
            );
            assert_eq!(
                table.critical_stretch_ij(1, 0),
                expected,
                "symmetry failed for iface_val={iface_val}"
            );
            assert_eq!(table.critical_stretch_ij(0, 0), 0.01);
            assert_eq!(table.critical_stretch_ij(1, 1), 0.02);
        }
    }

    #[test]
    #[should_panic(expected = "unknown material")]
    fn interface_override_rejects_unknown_material() {
        let mut table = PeriMaterialTable::from_config(&two_material_config(None));
        table.set_critical_stretch_between("mat_a", "missing", Some(f64::INFINITY));
    }

    #[test]
    #[should_panic(expected = "interface critical_stretch must be >= 0")]
    fn interface_override_rejects_negative() {
        let mut table = PeriMaterialTable::from_config(&two_material_config(None));
        table.set_critical_stretch_ij(0, 1, Some(-0.01));
    }

    #[test]
    #[should_panic(expected = "interface critical_stretch must be >= 0")]
    fn interface_override_rejects_nan() {
        let mut table = PeriMaterialTable::from_config(&two_material_config(None));
        table.set_critical_stretch_ij(0, 1, Some(f64::NAN));
    }
}

#[cfg(test)]
mod partial_volume_dim_tests {
    use super::*;

    #[test]
    fn pair_fraction_is_symmetric_and_zero_when_either_side_is() {
        let table = PeriMaterialTable {
            horizon: 3.0,
            family: Some(FamilyQuadrature {
                partial_volume: PartialVolumeScheme::Linear,
                dim: 3,
            }),
            ..PeriMaterialTable::default()
        };
        let (fine, coarse) = (1.0, 1.5f64.powi(3));
        for k in 0..=80 {
            let r = 2.0 + 0.025 * f64::from(k);
            let (f, c) = (
                table.family_fraction(r, fine),
                table.family_fraction(r, coarse),
            );
            let pair = table.pair_fraction(r, fine, coarse);
            assert_eq!(pair, table.pair_fraction(r, coarse, fine));
            assert_eq!(pair == 0.0, f == 0.0 || c == 0.0, "r = {r}");
            assert_eq!(table.pair_fraction(r, fine, fine), f);
        }
    }

    #[test]
    fn a_stored_cell_edge_counts_only_for_its_volume() {
        let mut pd = PeriAtom::new();
        pd.volume = vec![1.0e-9, 2.7e-8, 3.0e-9, 0.0, f64::NAN];
        let same = |pd: &PeriAtom, dim: usize| {
            for (j, &volume) in pd.volume.iter().enumerate() {
                let edge = cell_spacing_for_dim(volume, dim);
                assert_eq!(pd.cell_edge(j, dim).to_bits(), edge.to_bits());
                for scheme in [PartialVolumeScheme::None, PartialVolumeScheme::Linear] {
                    for r in [0.9e-3, 2.9e-3, 3.1e-3, 4.0e-3] {
                        let fraction = scheme.fraction_for_volume(r, 3.0e-3, volume, dim);
                        let stored = pd.cell_fraction(scheme, r, 3.0e-3, j, dim);
                        assert_eq!(stored.to_bits(), fraction.to_bits());
                    }
                }
            }
        };
        same(&pd, 3);
        pd.store_edges(3);
        same(&pd, 3);
        same(&pd, 2);
        // Rows that were swapped, added or resized since.
        pd.volume.swap(0, 1);
        pd.volume[2] *= 1.5;
        pd.volume.push(8.0e-9);
        same(&pd, 3);
        pd.store_edges(3);
        assert_eq!(pd.edges.len(), 6);
        same(&pd, 3);
        pd.store_edges(2);
        same(&pd, 2);
        // The stored edge is what the loops read.
        pd.edges[0][1] = 7.0;
        assert_eq!(pd.cell_edge(0, 2), 7.0);
    }

    #[test]
    fn fractions_of_rows_equal_those_of_their_volumes() {
        let mut pd = PeriAtom::new();
        pd.volume = vec![1.0, 8.0, 1.0];
        pd.store_edges(3);
        let rules = [PartialVolumeScheme::None, PartialVolumeScheme::Linear]
            .map(|partial_volume| Some(FamilyQuadrature { partial_volume, dim: 3 }));
        for family in rules.into_iter().chain([None]) {
            let table = PeriMaterialTable {
                horizon: 3.0,
                materials: Vec::new(),
                critical_stretch_overrides: Vec::new(),
                family,
                planar: None,
            };
            for r in [1.0, 2.3, 2.9, 3.0, 3.4, 3.9, 4.1] {
                for (i, j) in [(0, 1), (1, 0), (0, 2), (1, 1)] {
                    let (vi, vj) = (pd.volume[i], pd.volume[j]);
                    let own = table.cell_of(&pd, i);
                    assert_eq!(table.family_fraction_of(&pd, own, r, j), table.family_fraction(r, vj));
                    assert_eq!(table.pair_fraction_of(&pd, own, r, j), table.pair_fraction(r, vi, vj));
                }
            }
        }
    }

    #[test]
    fn cell_spacing_for_dim_recovers_exact_dx_in_1d_2d_3d() {
        for dx in [1.0e-4, 0.0025, 0.01, 0.25, 2.0] {
            for dim in [1usize, 2, 3] {
                let vol = lattice_cell_volume(dx, dim as u8);
                let recovered = cell_spacing_for_dim(vol, dim);
                let rel_err = (recovered - dx).abs() / dx;
                assert!(
                    rel_err <= 1.0e-14,
                    "dim={dim} dx={dx}: recovered={recovered} rel_err={rel_err:.3e}"
                );
            }
            // 3-D compatibility wrapper matches cell_spacing_for_dim(_, 3).
            let vol3 = lattice_cell_volume(dx, 3);
            assert_eq!(cell_spacing(vol3), cell_spacing_for_dim(vol3, 3));
        }

        // Non-positive and NaN volumes return 0.0 for every valid dim.
        for dim in [1usize, 2, 3] {
            assert_eq!(cell_spacing_for_dim(0.0, dim), 0.0);
            assert_eq!(cell_spacing_for_dim(-1.0e-6, dim), 0.0);
            assert_eq!(cell_spacing_for_dim(f64::NAN, dim), 0.0);
        }
        assert_eq!(cell_spacing(0.0), 0.0);
        assert_eq!(cell_spacing(-1.0), 0.0);
        assert_eq!(cell_spacing(f64::NAN), 0.0);
    }

    #[test]
    #[should_panic(expected = "dim must be 1, 2, or 3")]
    fn cell_spacing_for_dim_rejects_zero_dim() {
        let _ = cell_spacing_for_dim(1.0e-3, 0);
    }

    #[test]
    #[should_panic(expected = "dim must be 1, 2, or 3")]
    fn cell_spacing_for_dim_rejects_dim_four() {
        let _ = cell_spacing_for_dim(1.0e-3, 4);
    }

    #[test]
    fn partial_volume_linear_search_radius_and_fraction_match_exact_dx_in_1d_2d_3d() {
        let dx = 1.0e-3;
        let delta = 3.2 * dx;
        for dim in [1usize, 2, 3] {
            let vol = lattice_cell_volume(dx, dim as u8);
            let search = PartialVolumeScheme::Linear.search_radius_for_volume(delta, vol, dim);
            assert!(
                (search - (delta + 0.5 * dx)).abs() <= 1.0e-15,
                "dim={dim}: search={search}"
            );
            // Interior bond (r <= delta - dx/2) -> 1.0
            let f_in = PartialVolumeScheme::Linear.fraction_for_volume(2.0 * dx, delta, vol, dim);
            assert!((f_in - 1.0).abs() <= 1.0e-15, "dim={dim}: f_in={f_in}");
            // Straddling bond at r = 3.0 * dx -> (3.2 + 0.5 - 3.0) = 0.7
            let f_mid = PartialVolumeScheme::Linear.fraction_for_volume(3.0 * dx, delta, vol, dim);
            assert!((f_mid - 0.7).abs() <= 1.0e-14, "dim={dim}: f_mid={f_mid}");
            // Outside bond at r = 4.0 * dx -> 0.0
            let f_out = PartialVolumeScheme::Linear.fraction_for_volume(4.0 * dx, delta, vol, dim);
            assert_eq!(f_out, 0.0, "dim={dim}: f_out={f_out}");
        }
    }

    #[test]
    fn partial_volume_linear_smooth_m_convergence_in_1d_2d_3d() {
        let delta = 0.01;

        // 1-D: linear partial volume is the exact interval overlap length, so
        // V_self + sum_{j != 0} w_j V_j = 2 * delta to machine precision for all m >= 1.
        for &m in &[1.5_f64, 2.25, 3.0, 3.7, 5.0] {
            let dx = delta / m;
            let vol = lattice_cell_volume(dx, 1);
            let search = PartialVolumeScheme::Linear.search_radius_for_volume(delta, vol, 1);
            let k_max = (search / dx).ceil() as i64 + 1;
            let mut sum = vol; // self cell
            for k in -k_max..=k_max {
                if k == 0 {
                    continue;
                }
                let r = (k as f64).abs() * dx;
                let frac = PartialVolumeScheme::Linear.fraction_for_volume(r, delta, vol, 1);
                sum += frac * vol;
            }
            let exact = 2.0 * delta;
            let rel_err = (sum - exact).abs() / exact;
            assert!(
                rel_err <= 1.0e-14,
                "1-D m={m}: discrete={sum} exact={exact} rel_err={rel_err:.3e}"
            );
        }

        // 2-D: discrete horizon area converges smoothly to pi * delta^2 as m increases.
        let exact_2d = std::f64::consts::PI * delta * delta;
        let mut errs_2d_linear = Vec::new();
        let mut errs_2d_none = Vec::new();
        for &m in &[2.5_f64, 3.5, 5.0, 7.0] {
            let dx = delta / m;
            let vol = lattice_cell_volume(dx, 2);
            let search = PartialVolumeScheme::Linear.search_radius_for_volume(delta, vol, 2);
            let k_max = (search / dx).ceil() as i64 + 1;
            let mut sum_lin = vol;
            let mut sum_none = vol;
            for ix in -k_max..=k_max {
                for iy in -k_max..=k_max {
                    if ix == 0 && iy == 0 {
                        continue;
                    }
                    let r = ((ix * ix + iy * iy) as f64).sqrt() * dx;
                    sum_lin +=
                        PartialVolumeScheme::Linear.fraction_for_volume(r, delta, vol, 2) * vol;
                    sum_none +=
                        PartialVolumeScheme::None.fraction_for_volume(r, delta, vol, 2) * vol;
                }
            }
            errs_2d_linear.push((sum_lin - exact_2d).abs() / exact_2d);
            errs_2d_none.push((sum_none - exact_2d).abs() / exact_2d);
        }
        assert!(
            errs_2d_linear.last().unwrap() < errs_2d_linear.first().unwrap(),
            "2-D linear partial-volume error should decrease with m: {errs_2d_linear:?}"
        );
        assert!(
            *errs_2d_linear.last().unwrap() < 0.01,
            "2-D linear partial-volume error at m=7 should be < 1%, got {:?}",
            errs_2d_linear.last()
        );
        assert!(
            errs_2d_linear.iter().sum::<f64>() < errs_2d_none.iter().sum::<f64>(),
            "2-D linear partial-volume should beat bare none: linear={errs_2d_linear:?} none={errs_2d_none:?}"
        );

        // 3-D: discrete horizon volume converges smoothly to (4/3) * pi * delta^3 as m increases.
        let exact_3d = (4.0 / 3.0) * std::f64::consts::PI * delta.powi(3);
        let mut errs_3d_linear = Vec::new();
        for &m in &[2.5_f64, 3.5, 5.0] {
            let dx = delta / m;
            let vol = lattice_cell_volume(dx, 3);
            let search = PartialVolumeScheme::Linear.search_radius_for_volume(delta, vol, 3);
            let k_max = (search / dx).ceil() as i64 + 1;
            let mut sum_lin = vol;
            for ix in -k_max..=k_max {
                for iy in -k_max..=k_max {
                    for iz in -k_max..=k_max {
                        if ix == 0 && iy == 0 && iz == 0 {
                            continue;
                        }
                        let r = ((ix * ix + iy * iy + iz * iz) as f64).sqrt() * dx;
                        sum_lin +=
                            PartialVolumeScheme::Linear.fraction_for_volume(r, delta, vol, 3) * vol;
                    }
                }
            }
            errs_3d_linear.push((sum_lin - exact_3d).abs() / exact_3d);
        }
        assert!(
            errs_3d_linear.last().unwrap() < errs_3d_linear.first().unwrap(),
            "3-D linear partial-volume error should decrease with m: {errs_3d_linear:?}"
        );
        assert!(
            *errs_3d_linear.last().unwrap() < 0.02,
            "3-D linear partial-volume error at m=5 should be < 2%, got {:?}",
            errs_3d_linear.last()
        );
    }
}

#[cfg(test)]
mod mpi_app_suite {
    /// The single `#[test]` in this binary that builds GRASS `App`s with
    /// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
    /// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
    /// `App`-driven test here as a case, not as its own `#[test]`.
    #[test]
    fn mpi_app_cases() {
        soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
            crate::lattice_volume_tests::peri_lattice_plugin_assigns_dim_scaled_volumes_and_masses,
        ]);
    }
}
