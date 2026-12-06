//! GRASS/SOIL plugin wiring for non-ordinary state-based (correspondence)
//! peridynamics with pluggable continuum constitutive laws (default:
//! compressible neo-Hookean elasticity) and zero-energy-mode stabilisation.
//!
//! # Model & Scheduling
//!
//! Each step runs three stages across the SOIL particle schedule, after a
//! one-time setup resolution of per-material constitutive laws
//! (`ScheduleSetupSet::Setup`, [`init_corr_material_laws`]):
//!
//! 1. **Reference family & shape tensor** (`ParticleSimScheduleSet::Neighbor`,
//!    once): [`build_corr_families`] populates SOIL's [`BondStore`] (or reuses
//!    an existing family), copies `PeriAtom::ref_pos` into [`PeriCorrAtom`],
//!    and precomputes the inverse nonlocal shape tensor `K^{-1}` for every
//!    local material point. A forward ghost sync immediately propagates
//!    `ref_pos` to ghost rows.
//! 2. **Kinematics, constitutive stress & ghost sync**
//!    (`ParticleSimScheduleSet::PreForce`): [`corr_kinematics_and_stress`]
//!    computes the nonlocal deformation gradient `F`, evaluates the
//!    material's resolved [`ConstitutiveLaw`] from [`CorrMaterialLaws`] to
//!    obtain the first Piola–Kirchhoff stress `P(F)`, and forms `P K^{-1}`
//!    for every local point; [`corr_ghost_sync`] then forwards `F`,
//!    `P K^{-1}`, and validity flags to ghosts.
//! 3. **Correspondence + stabilisation force** (`ParticleSimScheduleSet::Force`):
//!    [`correspondence_force`] evaluates the pairwise force states `T_ij` and
//!    `T_ji` (correspondence plus Littlewood-style non-affine stabilisation)
//!    via [`crate::force_state`] and accumulates `V_i sum_j (T_ij - T_ji) w_j V_j`
//!    into `Atom::force`.
//!
//! # TOML Configuration
//!
//! ```toml
//! [peri_corr]
//! influence = "inverse_length"   # constant | inverse_length | linear_decay
//! partial_volume = "linear"      # none | linear
//! stabilisation_coeff = 0.1      # dimensionless gain g >= 0 (0 disables)
//! # default_law = "neo_hookean"  # optional default for unlisted materials
//!
//! # Optional per-material constitutive law selection:
//! # [[peri_corr.materials]]
//! # material = "elastomer"
//! # law = "mooney_rivlin"
//! # c10 = 2.0e5
//! # c01 = 5.0e4
//! # d1 = 1.0e-7
//! ```
//!
//! # Pluggable Constitutive Laws & Future GPU Path
//!
//! Non-neo-Hookean constitutive laws (for example Mooney–Rivlin, Ogden, or
//! user-defined hyperelastic models) are registered by name on the
//! [`ConstitutiveLawRegistry`] resource and selected per material in
//! `[[peri_corr.materials]]` without replacing [`corr_kinematics_and_stress`].
//! During setup, [`init_corr_material_laws`] resolves every material once into
//! a flat `Vec<ResolvedLaw>` indexed by `atom_type` ([`CorrMaterialLaws`]), so
//! the per-particle `PreForce` loop performs **zero heap allocations**.
//!
//! **GPU note:** Built-in laws ([`ResolvedLaw::NeoHookean`]) carry plain-old-data
//! (`Copy`) parameters that map directly to device buffers and closed-enum
//! `#[cube]` kernels. User-registered laws ([`ResolvedLaw::Custom`]) dispatch
//! through a CPU `&dyn ConstitutiveLaw` vtable; because GPU targets (CUDA/HIP/
//! CubeCL) do not support Rust trait-object vtables on device, a future GPU
//! backend will either require promoting device-resident laws to closed POD
//! enum variants / monomorphized `#[cube]` kernels or evaluating custom
//! `dyn ConstitutiveLaw` models on the host.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use serde::Deserialize;
use soil_core::{
    register_atom_data, Atom, AtomData, AtomDataRegistry, BondEntry, BondStore, CommBuffers,
    CommResource, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet, ScheduleSetupSet,
};
use soil_derive::AtomData;

use peri_atom::{PeriAtom, PeriMaterial, PeriMaterialTable};

use crate::constitutive::ConstitutiveLaw;
use crate::force_state::{
    correspondence_bond_force_state, micromodulus_3d, stabilisation_bond_force_state,
};
use crate::neo_hookean::NeoHookean;
use crate::shape::shape_tensor;
use crate::tensor::{identity, inverse, mul, outer, trace, zero, Mat3, Vec3};
use crate::transversely_isotropic::{normalise_direction, TransverselyIsotropic};

/// `bond_type` value of an intact bond participating in the correspondence force.
/// Matches `peri_bond::BOND_INTACT` and `peri_state::BOND_INTACT`.
pub const BOND_INTACT: u32 = 0;

/// Default dimensionless zero-energy-mode stabilisation gain `g`.
pub const DEFAULT_STABILISATION_COEFF: f64 = 0.1;

/// Default built-in constitutive law name (`"neo_hookean"`).
pub const DEFAULT_CONSTITUTIVE_LAW: &str = "neo_hookean";

fn default_stabilisation_coeff() -> f64 {
    DEFAULT_STABILISATION_COEFF
}

fn default_constitutive_law_name() -> String {
    DEFAULT_CONSTITUTIVE_LAW.to_string()
}

// ── Configuration ─────────────────────────────────────────────────────────────

/// Influence (weight) function `omega(|xi|)` for correspondence peridynamics.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum CorrInfluenceFn {
    /// `omega = 1`.
    Constant,
    /// `omega = 1 / |xi|`.
    #[default]
    InverseLength,
    /// `omega = max(1 - |xi| / delta, 0)`.
    LinearDecay,
}

impl CorrInfluenceFn {
    /// Evaluates `omega(r)` for reference bond length `r` under horizon `delta`.
    #[inline]
    pub fn omega(self, r: f64, delta: f64) -> f64 {
        match self {
            CorrInfluenceFn::Constant => 1.0,
            CorrInfluenceFn::InverseLength => {
                if r > 0.0 {
                    1.0 / r
                } else {
                    0.0
                }
            }
            CorrInfluenceFn::LinearDecay => {
                if delta > 0.0 {
                    (1.0 - r / delta).max(0.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// One-point quadrature treatment of neighbour cells straddling the horizon.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "snake_case")]
pub enum PartialVolumeScheme {
    /// Full cell volume inside `delta`, zero outside.
    None,
    /// Linear partial-volume ramp `(delta + dx/2 - r) / dx` clamped to `[0, 1]`.
    ///
    /// Primary sources: Parks, M. L., Lehoucq, R. B., Plimpton, S. J. & Silling, S. A.
    /// (2008), "Implementing peridynamics within a molecular dynamics code",
    /// *Comput. Phys. Commun.* 179(11), 777-783, doi:10.1016/j.cpc.2008.06.011;
    /// Seleson, P. (2014), "Improved one-point quadrature algorithms for two-dimensional
    /// peridynamic models based on analytical calculations", *Comput. Methods Appl.
    /// Mech. Eng.* 282, 184-217, doi:10.1016/j.cma.2014.06.016.
    #[default]
    Linear,
}

impl PartialVolumeScheme {
    /// Reference-configuration search radius needed to capture all weighted cells.
    #[inline]
    pub fn search_radius(self, delta: f64, dx: f64) -> f64 {
        match self {
            PartialVolumeScheme::None => delta,
            PartialVolumeScheme::Linear => delta + 0.5 * dx,
        }
    }

    /// Fraction of a neighbour cell of edge `dx` at distance `r` inside `delta`.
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
}

fn default_direction() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}

/// Optional `[peri_corr.transversely_isotropic]` TOML subtable selecting the
/// 5-constant transversely isotropic correspondence constitutive law.
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct TransverselyIsotropicConfig {
    /// Young's modulus along the principal symmetry axis `d` (`E_a`).
    pub e_axial: f64,
    /// Young's modulus in the isotropy plane perpendicular to `d` (`E_t`).
    pub e_transverse: f64,
    /// Axial-to-transverse Poisson's ratio (`nu_a`).
    pub nu_axial: f64,
    /// In-plane transverse Poisson's ratio (`nu_t`).
    pub nu_transverse: f64,
    /// Axial shear modulus (`G_a`).
    pub g_axial: f64,
    /// Default principal material direction `d` (normalised to unit length;
    /// may be overridden per point via [`PeriCorrAtom::direction`]).
    #[serde(default = "default_direction")]
    pub direction: [f64; 3],
}

impl TransverselyIsotropicConfig {
    /// Builds and validates the [`TransverselyIsotropic`] constitutive model.
    pub fn build(&self) -> Result<TransverselyIsotropic, String> {
        TransverselyIsotropic::from_engineering(
            self.e_axial,
            self.e_transverse,
            self.nu_axial,
            self.nu_transverse,
            self.g_axial,
        )
    }

    /// Returns the normalised default material direction.
    pub fn normalised_direction(&self) -> Option<[f64; 3]> {
        normalise_direction(self.direction)
    }
}

/// A single `[[peri_corr.materials]]` constitutive-law override entry.
///
/// Any extra keys in the TOML table besides `material` and `law` are collected
/// into [`params`](Self::params) and forwarded to the registered factory in
/// [`ConstitutiveLawRegistry`].
#[derive(Deserialize, Clone, Debug)]
pub struct CorrMaterialDef {
    /// Material name matching a `[[dev_soil_peri.materials]]` entry.
    pub material: String,
    /// Name of a law registered in [`ConstitutiveLawRegistry`]
    /// (defaults to `"neo_hookean"`).
    #[serde(default = "default_constitutive_law_name")]
    pub law: String,
    /// Law-specific TOML key/value parameters forwarded to the law factory.
    #[serde(flatten)]
    pub params: toml::Table,
}

/// The `[peri_corr]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
pub struct CorrConfig {
    /// Influence function `omega(|xi|)`.
    #[serde(default)]
    pub influence: CorrInfluenceFn,
    /// Partial-volume quadrature treatment at the horizon.
    #[serde(default)]
    pub partial_volume: PartialVolumeScheme,
    /// Dimensionless zero-energy-mode stabilisation gain `g >= 0` (`0.0` disables
    /// stabilisation). Accepts both `stabilisation_coeff` and `stabilization_coeff`.
    #[serde(
        default = "default_stabilisation_coeff",
        alias = "stabilization_coeff"
    )]
    pub stabilisation_coeff: f64,
    /// Optional 5-constant transversely isotropic constitutive law. When `None`
    /// (default), per-material laws resolved via [`CorrMaterialLaws`] are used.
    #[serde(default)]
    pub transversely_isotropic: Option<TransverselyIsotropicConfig>,
    /// Default constitutive law name used for any material not listed in
    /// `[[peri_corr.materials]]` (defaults to `"neo_hookean"`).
    #[serde(default = "default_constitutive_law_name")]
    pub default_law: String,
    /// Optional per-material constitutive-law selections (`[[peri_corr.materials]]`).
    #[serde(default)]
    pub materials: Vec<CorrMaterialDef>,
}

impl Default for CorrConfig {
    fn default() -> Self {
        Self {
            influence: CorrInfluenceFn::default(),
            partial_volume: PartialVolumeScheme::default(),
            stabilisation_coeff: DEFAULT_STABILISATION_COEFF,
            transversely_isotropic: None,
            default_law: default_constitutive_law_name(),
            materials: Vec::new(),
        }
    }
}

impl CorrConfig {
    /// Returns the normalised default material direction from
    /// `transversely_isotropic.direction` (or `[1, 0, 0]` when isotropic).
    pub fn default_direction(&self) -> [f64; 3] {
        match self.transversely_isotropic {
            Some(ti) => ti
                .normalised_direction()
                .expect("peri_corr.transversely_isotropic.direction must be finite and non-zero"),
            None => [1.0, 0.0, 0.0],
        }
    }
}

// ── Pluggable ConstitutiveLaw Registry ────────────────────────────────────────

/// Factory callback constructing a [`ConstitutiveLaw`] for one material from
/// its resolved [`PeriMaterial`] properties and any extra TOML parameters from
/// `[[peri_corr.materials]]`.
///
/// Returning `Err(message)` causes [`init_corr_material_laws`] to fail with a
/// diagnostic identifying the material and law name.
pub type ConstitutiveLawFactory = Arc<
    dyn Fn(&PeriMaterial, &toml::Table) -> Result<Box<dyn ConstitutiveLaw>, String> + Send + Sync,
>;

#[derive(Clone)]
enum RegistryEntry {
    BuiltinNeoHookean,
    Fixed(Arc<dyn ConstitutiveLaw>),
    Factory(ConstitutiveLawFactory),
}

/// A resolved per-material constitutive law stored in [`CorrMaterialLaws`].
///
/// Built-in laws are stored inline as plain-old-data (`Copy`) values so the
/// all-neo-Hookean fast path avoids dynamic dispatch entirely and maps cleanly
/// onto a future GPU/CubeCL kernel. User-registered laws are held as
/// `Arc<dyn ConstitutiveLaw>` so the hot per-particle stress loop indexes a
/// flat `Vec<ResolvedLaw>` by `atom_type` with **zero heap allocations**.
///
/// # Future GPU / CubeCL Implications
///
/// `ResolvedLaw::Custom` invokes [`ConstitutiveLaw::pk1`] through a CPU
/// trait-object vtable (`&dyn ConstitutiveLaw`). GPU backends (CUDA, HIP,
/// CubeCL) cannot execute Rust `dyn Trait` vtables on device: a future GPU
/// path must either represent device-resident laws as closed POD enum variants
/// / monomorphized `#[cube]` kernels (like [`ResolvedLaw::NeoHookean`]), or
/// fall back to host-side `P(F)` evaluation for custom trait-object laws.
#[derive(Clone)]
pub enum ResolvedLaw {
    /// Built-in compressible neo-Hookean hyperelastic law (statically
    /// dispatched, inlineable, POD parameters).
    NeoHookean(NeoHookean),
    /// User-registered constitutive law dispatched via `&dyn ConstitutiveLaw`
    /// without per-particle allocation.
    Custom(Arc<dyn ConstitutiveLaw>),
}

impl ConstitutiveLaw for ResolvedLaw {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.energy(f),
            ResolvedLaw::Custom(law) => law.energy(f),
        }
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.pk1(f),
            ResolvedLaw::Custom(law) => law.pk1(f),
        }
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.cauchy(f),
            ResolvedLaw::Custom(law) => law.cauchy(f),
        }
    }
}

/// Resource mapping TOML constitutive-law names to constructors.
///
/// [`PeriCorrDataPlugin`] (and therefore [`PeriCorrPlugin`] and
/// `CorrespondenceDefaultPlugins`) installs a [`ConstitutiveLawRegistry::with_builtins`]
/// resource if none is already present. Applications can register additional
/// laws either **before** adding [`PeriCorrPlugin`]:
///
/// ```ignore
/// let registry = ConstitutiveLawRegistry::with_builtins()
///     .with_factory("my_law", |mat, params| { ... });
/// app.add_resource(registry);
/// app.add_plugins(PeriCorrPlugin);
/// ```
///
/// or **after** adding `CorrespondenceDefaultPlugins` (before `app.start()`),
/// because [`init_corr_material_laws`] resolves the per-material table during
/// `ScheduleSetupSet::Setup`:
///
/// ```ignore
/// app.add_plugins(CorrespondenceDefaultPlugins);
/// let mut registry = app
///     .get_resource_ref::<ConstitutiveLawRegistry>()
///     .cloned()
///     .unwrap_or_default();
/// registry.register("my_law", |mat, params| { ... });
/// app.add_resource(registry);
/// ```
#[derive(Clone)]
pub struct ConstitutiveLawRegistry {
    entries: HashMap<String, RegistryEntry>,
}

impl Default for ConstitutiveLawRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl ConstitutiveLawRegistry {
    /// Creates an empty registry with no built-in laws.
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Creates a registry pre-populated with built-in laws (`"neo_hookean"`).
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.entries.insert(
            DEFAULT_CONSTITUTIVE_LAW.to_string(),
            RegistryEntry::BuiltinNeoHookean,
        );
        reg
    }

    /// Registers a named constitutive-law factory callable from TOML
    /// (`[[peri_corr.materials]] law = "<name>"`).
    ///
    /// Overwrites any existing entry with the same name.
    pub fn register<F>(&mut self, name: impl Into<String>, factory: F) -> &mut Self
    where
        F: Fn(&PeriMaterial, &toml::Table) -> Result<Box<dyn ConstitutiveLaw>, String>
            + Send
            + Sync
            + 'static,
    {
        self.entries
            .insert(name.into(), RegistryEntry::Factory(Arc::new(factory)));
        self
    }

    /// Builder-style variant of [`register`](Self::register).
    pub fn with_factory<F>(mut self, name: impl Into<String>, factory: F) -> Self
    where
        F: Fn(&PeriMaterial, &toml::Table) -> Result<Box<dyn ConstitutiveLaw>, String>
            + Send
            + Sync
            + 'static,
    {
        self.register(name, factory);
        self
    }

    /// Registers a pre-built, parameterless [`ConstitutiveLaw`] instance under
    /// `name`.
    ///
    /// Any material selecting `law = "<name>"` in TOML shares this immutable
    /// instance (rejecting unexpected TOML parameters).
    pub fn register_law<L>(&mut self, name: impl Into<String>, law: L) -> &mut Self
    where
        L: ConstitutiveLaw + 'static,
    {
        self.entries
            .insert(name.into(), RegistryEntry::Fixed(Arc::new(law)));
        self
    }

    /// Builder-style variant of [`register_law`](Self::register_law).
    pub fn with_law<L>(mut self, name: impl Into<String>, law: L) -> Self
    where
        L: ConstitutiveLaw + 'static,
    {
        self.register_law(name, law);
        self
    }

    /// Returns `true` if a law named `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Returns the sorted list of registered law names.
    pub fn registered_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Instantiates the registered law `name` for `mat` with TOML `params`.
    pub fn build_law(
        &self,
        name: &str,
        mat: &PeriMaterial,
        params: &toml::Table,
    ) -> Result<ResolvedLaw, String> {
        let Some(entry) = self.entries.get(name) else {
            let available = self.registered_names().join(", ");
            return Err(format!(
                "unknown constitutive law '{name}' (registered: [{available}])"
            ));
        };
        match entry {
            RegistryEntry::BuiltinNeoHookean => {
                if !params.is_empty() {
                    let mut keys: Vec<&str> = params.keys().map(String::as_str).collect();
                    keys.sort_unstable();
                    return Err(format!(
                        "built-in law '{DEFAULT_CONSTITUTIVE_LAW}' does not accept extra TOML parameters: {keys:?}"
                    ));
                }
                Ok(ResolvedLaw::NeoHookean(NeoHookean::from_youngs(
                    mat.youngs_mod,
                    mat.poisson_ratio,
                )))
            }
            RegistryEntry::Fixed(law) => {
                if !params.is_empty() {
                    let mut keys: Vec<&str> = params.keys().map(String::as_str).collect();
                    keys.sort_unstable();
                    return Err(format!(
                        "fixed constitutive law '{name}' does not accept extra TOML parameters: {keys:?}"
                    ));
                }
                Ok(ResolvedLaw::Custom(Arc::clone(law)))
            }
            RegistryEntry::Factory(factory) => {
                let boxed = factory(mat, params)?;
                Ok(ResolvedLaw::Custom(Arc::from(boxed)))
            }
        }
    }
}

/// Resolved per-material constitutive laws indexed by `atom_type` (matching
/// [`PeriMaterialTable::materials`]).
///
/// Populated once during `ScheduleSetupSet::Setup` by
/// [`init_corr_material_laws`] so the hot per-particle loop in
/// [`corr_kinematics_and_stress`] performs O(1) slice indexing with zero heap
/// allocations.
#[derive(Clone, Default)]
pub struct CorrMaterialLaws {
    laws: Vec<ResolvedLaw>,
    law_names: Vec<String>,
    all_neo_hookean: bool,
}

impl CorrMaterialLaws {
    /// Resolves a constitutive law for every material in `table` from `cfg`
    /// and `registry`, returning an error string on misconfiguration.
    pub fn try_from_config(
        cfg: &CorrConfig,
        table: &PeriMaterialTable,
        registry: &ConstitutiveLawRegistry,
    ) -> Result<Self, String> {
        let n = table.materials.len();
        let mut overrides: Vec<Option<&CorrMaterialDef>> = vec![None; n];
        let mut seen = HashSet::with_capacity(cfg.materials.len());

        for def in &cfg.materials {
            if !seen.insert(def.material.as_str()) {
                return Err(format!(
                    "peri_corr.materials: duplicate entry for material '{}'",
                    def.material
                ));
            }
            let Some(idx) = table.index_of(&def.material) else {
                return Err(format!(
                    "peri_corr.materials references unknown material '{}'",
                    def.material
                ));
            };
            overrides[idx] = Some(def);
        }

        let empty_params = toml::Table::new();
        let mut laws = Vec::with_capacity(n);
        let mut law_names = Vec::with_capacity(n);
        let mut all_neo_hookean = true;

        for (idx, mat) in table.materials.iter().enumerate() {
            let (law_name, params) = match overrides[idx] {
                Some(def) => (def.law.as_str(), &def.params),
                None => (cfg.default_law.as_str(), &empty_params),
            };
            let resolved = registry
                .build_law(law_name, mat, params)
                .map_err(|err| format!("peri_corr material '{}' (law '{law_name}'): {err}", mat.name))?;
            if !matches!(resolved, ResolvedLaw::NeoHookean(_)) {
                all_neo_hookean = false;
            }
            laws.push(resolved);
            law_names.push(law_name.to_string());
        }

        Ok(Self {
            laws,
            law_names,
            all_neo_hookean,
        })
    }

    /// Resolves a constitutive law for every material in `table` from `cfg`
    /// and `registry`.
    ///
    /// # Panics
    ///
    /// Panics if a `[[peri_corr.materials]]` entry names an unknown or
    /// duplicate material, references an unregistered constitutive law, or
    /// fails factory parameter validation.
    pub fn from_config(
        cfg: &CorrConfig,
        table: &PeriMaterialTable,
        registry: &ConstitutiveLawRegistry,
    ) -> Self {
        Self::try_from_config(cfg, table, registry).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Returns the resolved constitutive law for material index `mat_id`.
    #[inline]
    pub fn law(&self, mat_id: usize) -> &ResolvedLaw {
        &self.laws[mat_id]
    }

    /// Returns the configured law name for material index `mat_id`.
    #[inline]
    pub fn law_name(&self, mat_id: usize) -> &str {
        &self.law_names[mat_id]
    }

    /// Number of resolved materials.
    #[inline]
    pub fn len(&self) -> usize {
        self.laws.len()
    }

    /// Returns `true` if no materials have been resolved yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.laws.is_empty()
    }

    /// Returns `true` if every resolved material uses the built-in
    /// [`NeoHookean`] law (allowing a statically dispatched fast path with no
    /// vtable calls).
    #[inline]
    pub fn all_neo_hookean(&self) -> bool {
        self.all_neo_hookean
    }

    #[inline]
    fn neo_hookean_unchecked(&self, mat_id: usize) -> NeoHookean {
        match self.laws[mat_id] {
            ResolvedLaw::NeoHookean(nh) => nh,
            ResolvedLaw::Custom(_) => unreachable!("checked all_neo_hookean()"),
        }
    }
}

// ── Per-point state ───────────────────────────────────────────────────────────

/// Per-point correspondence peridynamics state, registered as a SOIL
/// [`AtomData`] column.
///
/// Tensor columns are stored in row-major flattened `[f64; 9]` form so they
/// remain contiguous SoA columns compatible with SOIL's `AtomData` derive and
/// future device backends.
#[derive(AtomData)]
pub struct PeriCorrAtom {
    /// Reference (undeformed) position `[m]`, forwarded to ghosts so partner
    /// reference bond vectors `xi_ij = X_j - X_i` are always available.
    #[forward]
    pub ref_pos: Vec<[f64; 3]>,
    /// Inverse of the reference nonlocal shape tensor `K^{-1}`, row-major.
    pub k_inv: Vec<[f64; 9]>,
    /// Approximate nonlocal deformation gradient `F`, row-major, forwarded for
    /// partner stabilisation force evaluation.
    #[forward]
    pub def_grad: Vec<[f64; 9]>,
    /// First Piola–Kirchhoff stress tensor `P(F)`, row-major (diagnostic / local).
    pub pk1: Vec<[f64; 9]>,
    /// Pre-multiplied `P(F) K^{-1}`, row-major, forwarded for partner
    /// correspondence force state evaluation.
    #[forward]
    pub pk_inv: Vec<[f64; 9]>,
    /// Validity flag (`1.0` if `K` is invertible and `det(F) > 0`, `0.0` otherwise).
    #[forward]
    pub valid: Vec<f64>,
    /// Trace of the reference shape tensor `tr(K)` (diagnostic / interior mask).
    pub shape_trace: Vec<f64>,
    /// Per-point unit principal material direction `d_hat` in the reference
    /// configuration for anisotropic correspondence laws, forwarded to ghosts.
    #[forward]
    pub direction: Vec<[f64; 3]>,
}

impl Default for PeriCorrAtom {
    fn default() -> Self {
        Self::new()
    }
}

impl PeriCorrAtom {
    /// Creates an empty column set.
    pub fn new() -> Self {
        Self {
            ref_pos: Vec::new(),
            k_inv: Vec::new(),
            def_grad: Vec::new(),
            pk1: Vec::new(),
            pk_inv: Vec::new(),
            valid: Vec::new(),
            shape_trace: Vec::new(),
            direction: Vec::new(),
        }
    }
}

/// Sets the normalised per-point principal material direction on [`PeriCorrAtom`].
///
/// # Panics
/// Panics if `d` is zero or non-finite.
#[inline]
pub fn set_corr_point_direction(corr: &mut PeriCorrAtom, i: usize, d: [f64; 3]) {
    let d_hat = normalise_direction(d).unwrap_or_else(|| {
        panic!("set_corr_point_direction: direction {d:?} must be finite and non-zero")
    });
    corr.direction[i] = d_hat;
}

/// Prescribes a spatially varying per-point material direction field `d(X)`
/// on [`PeriCorrAtom::direction`] over all local points using `PeriAtom::ref_pos`.
pub fn set_corr_direction_field<F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    mut field: F,
) where
    F: FnMut([f64; 3]) -> [f64; 3],
{
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let d = field(pd.ref_pos[i]);
        set_corr_point_direction(corr, i, d);
    }
}

#[inline]
fn is_nonzero_dir(d: [f64; 3]) -> bool {
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.0
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Flattens a row-major `Mat3` into `[f64; 9]`.
#[inline]
pub fn mat3_to_flat(m: &Mat3) -> [f64; 9] {
    [
        m[0][0], m[0][1], m[0][2],
        m[1][0], m[1][1], m[1][2],
        m[2][0], m[2][1], m[2][2],
    ]
}

/// Unflattens a row-major `[f64; 9]` into `Mat3`.
#[inline]
pub fn flat_to_mat3(a: &[f64; 9]) -> Mat3 {
    [
        [a[0], a[1], a[2]],
        [a[3], a[4], a[5]],
        [a[6], a[7], a[8]],
    ]
}

/// Cell edge length from cell volume (`dx = V^{1/3}`).
#[inline]
pub fn cell_spacing(volume: f64) -> f64 {
    if volume > 0.0 {
        volume.cbrt()
    } else {
        0.0
    }
}

#[inline]
fn min_image(mut d: Vec3, pflags: [bool; 3], box_size: [f64; 3]) -> Vec3 {
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

/// Direct-address `tag -> current row index` table over locals and ghosts.
///
/// Uses a contiguous `Vec<i32>` rather than a hash map so partner lookups in
/// the force loop remain O(1) and SoA-friendly.
pub struct TagIndex {
    table: Vec<i32>,
}

impl TagIndex {
    /// Builds the lookup table from current atom rows (locals + ghosts).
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

/// Builds a [`TagIndex`] for the current atom rows.
pub fn tag_index_map(atoms: &Atom) -> TagIndex {
    TagIndex::build(atoms)
}

// ── Kernels ───────────────────────────────────────────────────────────────────

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using the configured constitutive model (`TransverselyIsotropic` when
/// `[peri_corr.transversely_isotropic]` is set, otherwise compressible neo-Hookean).
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
) {
    if let Some(ti_cfg) = cfg.transversely_isotropic {
        let ti = ti_cfg
            .build()
            .expect("validated peri_corr.transversely_isotropic parameters");
        let default_d = ti_cfg
            .normalised_direction()
            .expect("validated peri_corr.transversely_isotropic.direction");
        compute_kinematics_and_stress_by_point(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |_i, _mat_id, dir| {
                let d_i = if is_nonzero_dir(dir) { dir } else { default_d };
                ti.with_direction(d_i)
            },
        );
    } else {
        compute_kinematics_and_stress_with(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |mat_id| {
                let mat = &table.materials[mat_id];
                NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio)
            },
        );
    }
}

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using the resolved per-material [`CorrMaterialLaws`] table.
///
/// When every material uses the built-in [`NeoHookean`] law, this dispatches
/// through the statically monomorphized `NeoHookean` path; otherwise it
/// indexes `laws.law(mat_id)` with zero per-particle heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress_with_laws(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    laws: &CorrMaterialLaws,
) {
    if let Some(ti_cfg) = cfg.transversely_isotropic {
        let ti = ti_cfg
            .build()
            .expect("validated peri_corr.transversely_isotropic parameters");
        let default_d = ti_cfg
            .normalised_direction()
            .expect("validated peri_corr.transversely_isotropic.direction");
        compute_kinematics_and_stress_by_point(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |_i, _mat_id, dir| {
                let d_i = if is_nonzero_dir(dir) { dir } else { default_d };
                ti.with_direction(d_i)
            },
        );
        return;
    }
    assert!(
        laws.len() >= table.materials.len(),
        "CorrMaterialLaws has {} entries for {} materials in PeriMaterialTable; \
         ensure init_corr_material_laws ran during setup",
        laws.len(),
        table.materials.len()
    );
    if laws.all_neo_hookean() {
        compute_kinematics_and_stress_with(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |mat_id| laws.neo_hookean_unchecked(mat_id),
        );
    } else {
        compute_kinematics_and_stress_with(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |mat_id| laws.law(mat_id),
        );
    }
}

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using an arbitrary classical [`ConstitutiveLaw`] selected by material index.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress_with<L, F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    law_for_material: F,
) where
    L: ConstitutiveLaw,
    F: Fn(usize) -> L,
{
    compute_kinematics_and_stress_by_point(
        atoms,
        pd,
        corr,
        bond_store,
        table,
        cfg,
        domain,
        map,
        |_i, mat_id, _dir| law_for_material(mat_id),
    );
}

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using an arbitrary classical [`ConstitutiveLaw`] selected per point
/// `(point_index, material_id, per_point_direction)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress_by_point<L, F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    law_for_point: F,
) where
    L: ConstitutiveLaw,
    F: Fn(usize, usize, Vec3) -> L,
{
    let delta = table.horizon;
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let zero_flat = mat3_to_flat(&zero());

    for i in 0..nlocal {
        if corr.shape_trace[i] <= 0.0 {
            corr.valid[i] = 0.0;
            corr.pk1[i] = zero_flat;
            corr.pk_inv[i] = zero_flat;
            continue;
        }
        let k_inv = flat_to_mat3(&corr.k_inv[i]);
        let ref_i = corr.ref_pos[i];
        let pos_i = atoms.pos[i];

        let mut num = zero();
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
            let vj = pd.volume[j];
            let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
            if frac <= 0.0 {
                continue;
            }
            let w = cfg.influence.omega(r0, delta);
            let wv = w * frac * vj;

            let xi_ij = min_image(
                [
                    corr.ref_pos[j][0] - ref_i[0],
                    corr.ref_pos[j][1] - ref_i[1],
                    corr.ref_pos[j][2] - ref_i[2],
                ],
                pflags,
                box_size,
            );
            let y_ij = min_image(
                [
                    atoms.pos[j][0] as f64 - pos_i[0] as f64,
                    atoms.pos[j][1] as f64 - pos_i[1] as f64,
                    atoms.pos[j][2] as f64 - pos_i[2] as f64,
                ],
                pflags,
                box_size,
            );

            let yx = outer(&y_ij, &xi_ij);
            for r in 0..3 {
                for c in 0..3 {
                    num[r][c] += wv * yx[r][c];
                }
            }
        }

        let f_i = mul(&num, &k_inv);
        corr.def_grad[i] = mat3_to_flat(&f_i);

        let dir_i = if i < corr.direction.len() {
            corr.direction[i]
        } else {
            [0.0; 3]
        };
        let law = law_for_point(i, atoms.atom_type[i] as usize, dir_i);
        match law.pk1(&f_i) {
            Some(p_i) => {
                let pk_inv_i = mul(&p_i, &k_inv);
                corr.pk1[i] = mat3_to_flat(&p_i);
                corr.pk_inv[i] = mat3_to_flat(&pk_inv_i);
                corr.valid[i] = 1.0;
            }
            None => {
                corr.pk1[i] = zero_flat;
                corr.pk_inv[i] = zero_flat;
                corr.valid[i] = 0.0;
            }
        }
    }
}

/// Computes the total correspondence + stabilisation force on local point `i`.
///
/// Formula:
/// ```text
/// F_i = V_i * sum_j (T_ij - T_ji) * w_j * V_j
/// ```
/// where `T_ij = T_corr(i, xi_ij) + T_stab(i, xi_ij, y_ij)` and
/// `T_ji = T_corr(j, -xi_ij) + T_stab(j, -xi_ij, -y_ij)`.
#[allow(clippy::too_many_arguments)]
pub fn corr_force_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
) -> Vec3 {
    let mut force_density = [0.0f64; 3];
    if corr.valid[i] <= 0.0 {
        return force_density;
    }

    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let v_i = pd.volume[i];
    let ref_i = corr.ref_pos[i];
    let pos_i = atoms.pos[i];
    let f_i = flat_to_mat3(&corr.def_grad[i]);
    let pk_inv_i = flat_to_mat3(&corr.pk_inv[i]);
    let ti_bulk = cfg.transversely_isotropic.map(|ti_cfg| {
        ti_cfg
            .build()
            .expect("validated peri_corr.transversely_isotropic parameters")
            .voigt_bulk_modulus()
    });
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let c_i = micromodulus_3d(ti_bulk.unwrap_or(mat_i.bulk_modulus), delta);
    let g = cfg.stabilisation_coeff;

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        if corr.valid[j] <= 0.0 {
            continue;
        }
        let r0 = bond.r0;
        if r0 <= 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let omega = cfg.influence.omega(r0, delta);

        let xi_ij = min_image(
            [
                corr.ref_pos[j][0] - ref_i[0],
                corr.ref_pos[j][1] - ref_i[1],
                corr.ref_pos[j][2] - ref_i[2],
            ],
            pflags,
            box_size,
        );
        let xi_ji = [-xi_ij[0], -xi_ij[1], -xi_ij[2]];

        let pk_inv_j = flat_to_mat3(&corr.pk_inv[j]);
        let mut t_ij = correspondence_bond_force_state(&pk_inv_i, &xi_ij, omega);
        let mut t_ji = correspondence_bond_force_state(&pk_inv_j, &xi_ji, omega);

        if g > 0.0 {
            let y_ij = min_image(
                [
                    atoms.pos[j][0] as f64 - pos_i[0] as f64,
                    atoms.pos[j][1] as f64 - pos_i[1] as f64,
                    atoms.pos[j][2] as f64 - pos_i[2] as f64,
                ],
                pflags,
                box_size,
            );
            let y_ji = [-y_ij[0], -y_ij[1], -y_ij[2]];
            let f_j = flat_to_mat3(&corr.def_grad[j]);
            let mat_j = &table.materials[atoms.atom_type[j] as usize];
            let c_j = micromodulus_3d(ti_bulk.unwrap_or(mat_j.bulk_modulus), delta);

            let ts_ij = stabilisation_bond_force_state(&f_i, &xi_ij, &y_ij, omega, c_i, g);
            let ts_ji = stabilisation_bond_force_state(&f_j, &xi_ji, &y_ji, omega, c_j, g);
            for k in 0..3 {
                t_ij[k] += ts_ij[k];
                t_ji[k] += ts_ji[k];
            }
        }

        let wv = frac * v_j;
        for k in 0..3 {
            force_density[k] += (t_ij[k] - t_ji[k]) * wv;
        }
    }

    [
        v_i * force_density[0],
        v_i * force_density[1],
        v_i * force_density[2],
    ]
}

// ── Family construction ───────────────────────────────────────────────────────

/// Builds the reference family (if not already present) and precomputes the
/// inverse nonlocal shape tensor `K^{-1}` for every local point.
pub fn build_corr_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
) {
    let mut bond_store = registry.expect_mut::<BondStore>("build_corr_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_corr_families");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("build_corr_families");
    let nlocal = atoms.nlocal() as usize;

    // Collective guards: every rank must take the same branch before entering
    // the MPI reduction for family-count reporting, even when some ranks own
    // zero local atoms.
    let global_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    if global_atoms == 0.0 {
        return;
    }
    let local_built = if corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
        1.0
    } else {
        0.0
    };
    if comm.all_reduce_sum_f64(local_built) > 0.0 {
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

    let total = atoms.len();
    while bond_store.bonds.len() < total {
        bond_store.bonds.push(Vec::new());
    }

    let default_d = cfg.default_direction();
    for i in 0..nlocal {
        corr.ref_pos[i] = pd.ref_pos[i];
        if i < corr.direction.len() && !is_nonzero_dir(corr.direction[i]) {
            corr.direction[i] = default_d;
        }
    }

    let delta = table.horizon;
    let family_preexisting = pd.n0.iter().take(nlocal).any(|&n| n > 0.0);
    let existing_map = if family_preexisting {
        Some(tag_index_map(&atoms))
    } else {
        None
    };

    let id_flat = mat3_to_flat(&identity());
    let zero_flat = mat3_to_flat(&zero());

    let mut xi_buf: Vec<Vec3> = Vec::with_capacity(512);
    let mut omega_buf: Vec<f64> = Vec::with_capacity(512);
    let mut weight_buf: Vec<f64> = Vec::with_capacity(512);
    let mut family_entries = 0u64;

    for i in 0..nlocal {
        let dx_i = cell_spacing(pd.volume[i]);
        let search = cfg.partial_volume.search_radius(delta, dx_i);

        xi_buf.clear();
        omega_buf.clear();
        weight_buf.clear();

        if family_preexisting {
            let map = existing_map
                .as_ref()
                .expect("pre-existing family implies tag map was built");
            collect_existing_family(
                i,
                &atoms,
                &bond_store,
                &pd,
                &cfg,
                &domain,
                delta,
                map,
                &mut xi_buf,
                &mut omega_buf,
                &mut weight_buf,
            );
        } else {
            bond_store.bonds[i].clear();
            scan_family(
                i,
                &atoms,
                &neighbor,
                &domain,
                &pd,
                &cfg,
                delta,
                search,
                &mut bond_store.bonds[i],
                &mut xi_buf,
                &mut omega_buf,
                &mut weight_buf,
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
        }
        family_entries += xi_buf.len() as u64;

        let k_mat = shape_tensor(&xi_buf, &omega_buf, &weight_buf);
        corr.shape_trace[i] = trace(&k_mat);
        corr.def_grad[i] = id_flat;
        corr.pk1[i] = zero_flat;
        corr.pk_inv[i] = zero_flat;

        match inverse(&k_mat) {
            Some(k_inv) => {
                corr.k_inv[i] = mat3_to_flat(&k_inv);
                corr.valid[i] = 1.0;
            }
            None => {
                corr.k_inv[i] = zero_flat;
                corr.valid[i] = 0.0;
            }
        }
    }

    let entries = comm.all_reduce_sum_f64(family_entries as f64) as u64;
    if comm.rank() == 0 {
        let reused = if family_preexisting { " (reused)" } else { "" };
        println!(
            "PeriCorr: {entries} peridynamic family entries{reused}; influence={:?} partial_volume={:?} stabilisation_coeff={}",
            cfg.influence, cfg.partial_volume, cfg.stabilisation_coeff
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_existing_family(
    i: usize,
    atoms: &Atom,
    bond_store: &BondStore,
    pd: &PeriAtom,
    cfg: &CorrConfig,
    domain: &Domain,
    delta: f64,
    map: &TagIndex,
    xi_buf: &mut Vec<Vec3>,
    omega_buf: &mut Vec<f64>,
    weight_buf: &mut Vec<f64>,
) {
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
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
        let vj = pd.volume[j];
        let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
        if frac <= 0.0 {
            continue;
        }
        let d = min_image(
            [
                atoms.pos[j][0] as f64 - xi[0] as f64,
                atoms.pos[j][1] as f64 - xi[1] as f64,
                atoms.pos[j][2] as f64 - xi[2] as f64,
            ],
            pflags,
            box_size,
        );
        xi_buf.push(d);
        omega_buf.push(cfg.influence.omega(r0, delta));
        weight_buf.push(frac * vj);
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_family(
    i: usize,
    atoms: &Atom,
    neighbor: &Neighbor,
    domain: &Domain,
    pd: &PeriAtom,
    cfg: &CorrConfig,
    delta: f64,
    search: f64,
    bonds: &mut Vec<BondEntry>,
    xi_buf: &mut Vec<Vec3>,
    omega_buf: &mut Vec<f64>,
    weight_buf: &mut Vec<f64>,
) {
    let Some(&my_cell) = neighbor.bin_atom_cell.get(i) else {
        return;
    };
    let my_cell = my_cell as usize;
    let mut seen: HashSet<u32> = HashSet::new();
    let search_sq = search * search;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let xi = atoms.pos[i];
    let my_tag = atoms.tag[i];

    for pass in 0..=neighbor.bin_stencil.len() {
        let cell = if pass == 0 {
            my_cell
        } else {
            let offset = neighbor.bin_stencil[pass - 1];
            if offset == 0 {
                continue;
            }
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
            let d = min_image(
                [
                    atoms.pos[j][0] as f64 - xi[0] as f64,
                    atoms.pos[j][1] as f64 - xi[1] as f64,
                    atoms.pos[j][2] as f64 - xi[2] as f64,
                ],
                pflags,
                box_size,
            );
            let r2 = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
            if r2 <= 0.0 || r2 > search_sq {
                continue;
            }
            let r0 = r2.sqrt();
            bonds.push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            let vj = pd.volume[j];
            let frac = cfg.partial_volume.fraction(r0, delta, cell_spacing(vj));
            if frac > 0.0 {
                xi_buf.push(d);
                omega_buf.push(cfg.influence.omega(r0, delta));
                weight_buf.push(frac * vj);
            }
        }
    }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Setup system: resolves [`CorrMaterialLaws`] from [`CorrConfig`],
/// [`PeriMaterialTable`], and [`ConstitutiveLawRegistry`].
pub fn init_corr_material_laws(
    cfg: Res<CorrConfig>,
    table: Res<PeriMaterialTable>,
    law_registry: Res<ConstitutiveLawRegistry>,
    mut material_laws: ResMut<CorrMaterialLaws>,
) {
    *material_laws = CorrMaterialLaws::from_config(&cfg, &table, &law_registry);
}

/// Update system: recomputes `F`, `P(F)`, and `P(F) K^{-1}` for every local point
/// using the per-material constitutive laws resolved in [`CorrMaterialLaws`].
pub fn corr_kinematics_and_stress(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    laws: Res<CorrMaterialLaws>,
) {
    let bond_store = registry.expect::<BondStore>("corr_kinematics_and_stress");
    let pd = registry.expect::<PeriAtom>("corr_kinematics_and_stress");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("corr_kinematics_and_stress");
    let map = tag_index_map(&atoms);
    compute_kinematics_and_stress_with_laws(
        &atoms,
        &pd,
        &mut corr,
        &bond_store,
        &table,
        &cfg,
        &domain,
        &map,
        &laws,
    );
}

/// Update system: forwards `ref_pos`, `def_grad`, `pk_inv`, and `valid` to ghosts.
pub fn corr_ghost_sync(
    comm: Res<CommResource>,
    config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
) {
    soil_core::forward_comm_borders(comm, config, topo, atoms, registry, buffers);
}

/// Update system: accumulates correspondence + stabilisation forces on every local point.
pub fn correspondence_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
) {
    let bond_store = registry.expect::<BondStore>("correspondence_force");
    let pd = registry.expect::<PeriAtom>("correspondence_force");
    let corr = registry.expect::<PeriCorrAtom>("correspondence_force");
    let nlocal = atoms.nlocal() as usize;
    if bond_store.bonds.len() < nlocal {
        return;
    }
    let map = tag_index_map(&atoms);
    for i in 0..nlocal {
        let f = corr_force_on_point(
            i,
            &atoms,
            &pd,
            &corr,
            &bond_store,
            &table,
            &cfg,
            &domain,
            &map,
        );
        atoms.force[i][0] += f[0];
        atoms.force[i][1] += f[1];
        atoms.force[i][2] += f[2];
    }
}

// ── Plugins ───────────────────────────────────────────────────────────────────

/// Registers [`PeriCorrAtom`], loads `[peri_corr]`, and builds the reference
/// family and inverse shape tensor `K^{-1}` — without registering the force
/// systems.
///
/// Useful for patch tests or drivers that invoke [`compute_kinematics_and_stress`]
/// and [`corr_force_on_point`] directly across multiple load cases in one process.
pub struct PeriCorrDataPlugin;

impl Plugin for PeriCorrDataPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_corr_data"]
    }

    fn default_config(&self) -> Option<&str> {
        Some(
            r#"# Non-ordinary state-based (correspondence) peridynamics
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1"#,
        )
    }

    fn build(&self, app: &mut App) {
        let has_bond_store = app
            .get_resource_ref::<AtomDataRegistry>()
            .is_some_and(|reg| reg.get::<BondStore>().is_some());
        if !has_bond_store {
            app.add_plugins(soil_core::BondPlugin);
        }
        register_atom_data!(app, PeriCorrAtom::new());
        let cfg = Config::load::<CorrConfig>(app, "peri_corr");
        assert!(
            cfg.stabilisation_coeff.is_finite() && cfg.stabilisation_coeff >= 0.0,
            "peri_corr.stabilisation_coeff must be finite and >= 0, got {}",
            cfg.stabilisation_coeff
        );
        if let Some(ti_cfg) = cfg.transversely_isotropic {
            ti_cfg
                .build()
                .unwrap_or_else(|e| panic!("invalid [peri_corr.transversely_isotropic]: {e}"));
            assert!(
                ti_cfg.normalised_direction().is_some(),
                "peri_corr.transversely_isotropic.direction {:?} must be finite and non-zero",
                ti_cfg.direction
            );
        }
        if app.get_resource_ref::<ConstitutiveLawRegistry>().is_none() {
            app.add_resource(ConstitutiveLawRegistry::with_builtins());
        }
        if app.get_resource_ref::<CorrMaterialLaws>().is_none() {
            app.add_resource(CorrMaterialLaws::default());
        }
        app.add_setup_system(
            init_corr_material_laws.label("peri_corr_init_laws"),
            ScheduleSetupSet::Setup,
        );
        app.add_update_system(
            build_corr_families.label("peri_corr_build_families"),
            ParticleSimScheduleSet::Neighbor,
        );
        app.add_update_system(
            corr_ghost_sync
                .after("peri_corr_build_families")
                .label("peri_corr_ref_ghost_sync"),
            ParticleSimScheduleSet::Neighbor,
        );
    }
}

/// Non-ordinary state-based (correspondence) peridynamics plugin with
/// compressible neo-Hookean elasticity and zero-energy-mode stabilisation.
pub struct PeriCorrPlugin;

impl Plugin for PeriCorrPlugin {
    fn requires(&self) -> Vec<&str> {
        vec!["pd_points"]
    }

    fn provides(&self) -> Vec<&str> {
        vec!["pd_corr_forces"]
    }

    fn build(&self, app: &mut App) {
        app.add_plugins(PeriCorrDataPlugin);
        app.add_update_system(
            corr_kinematics_and_stress.label("peri_corr_kinematics"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            corr_ghost_sync
                .after("peri_corr_kinematics")
                .label("peri_corr_ghost_sync"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(
            correspondence_force.label("peri_corr_force"),
            ParticleSimScheduleSet::Force,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{det, frob, sub, transpose};
    use peri_atom::PondConfig;

    /// Compressible Mooney–Rivlin hyperelastic law used in tests to exercise
    /// TOML-parameterised non-neo-Hookean law factories:
    ///
    /// `W(F) = c10 (I1 - 3) + c01 (I2 - 3) - 2 (c10 + 2 c01) ln(J) + 0.5 kappa (J - 1)^2`
    /// where `I1 = tr(C)`, `I2 = 0.5 (I1^2 - tr(C^2))`, `C = F^T F`, `J = det(F)`.
    ///
    /// First Piola–Kirchhoff stress:
    /// `P(F) = 2 (c10 + c01 I1) F - 2 c01 F C + (kappa (J - 1) J - 2 (c10 + 2 c01)) F^{-T}`.
    struct TestMooneyRivlin {
        c10: f64,
        c01: f64,
        kappa: f64,
    }

    impl ConstitutiveLaw for TestMooneyRivlin {
        fn energy(&self, f: &Mat3) -> Option<f64> {
            let j = det(f);
            if !(j > 0.0) || !j.is_finite() {
                return None;
            }
            let c = mul(&transpose(f), f);
            let i1 = trace(&c);
            let c2 = mul(&c, &c);
            let i2 = 0.5 * (i1 * i1 - trace(&c2));
            let d = 2.0 * (self.c10 + 2.0 * self.c01);
            Some(
                self.c10 * (i1 - 3.0) + self.c01 * (i2 - 3.0) - d * j.ln()
                    + 0.5 * self.kappa * (j - 1.0).powi(2),
            )
        }

        fn pk1(&self, f: &Mat3) -> Option<Mat3> {
            let j = det(f);
            if !(j > 0.0) || !j.is_finite() {
                return None;
            }
            let f_inv = inverse(f)?;
            let f_inv_t = transpose(&f_inv);
            let c = mul(&transpose(f), f);
            let i1 = trace(&c);
            let fc = mul(f, &c);
            let a = 2.0 * (self.c10 + self.c01 * i1);
            let b = -2.0 * self.c01;
            let vol = self.kappa * (j - 1.0) * j - 2.0 * (self.c10 + 2.0 * self.c01);
            let mut p = zero();
            for r in 0..3 {
                for col in 0..3 {
                    p[r][col] = a * f[r][col] + b * fc[r][col] + vol * f_inv_t[r][col];
                }
            }
            Some(p)
        }
    }

    struct ScaledLinearLaw {
        scale: f64,
    }

    impl ConstitutiveLaw for ScaledLinearLaw {
        fn energy(&self, f: &Mat3) -> Option<f64> {
            let d = sub(f, &identity());
            let n = frob(&d);
            Some(0.5 * self.scale * n * n)
        }

        fn pk1(&self, f: &Mat3) -> Option<Mat3> {
            let id = identity();
            let mut p = zero();
            for r in 0..3 {
                for c in 0..3 {
                    p[r][c] = self.scale * (f[r][c] - id[r][c]);
                }
            }
            Some(p)
        }
    }

    fn sample_material_table() -> PeriMaterialTable {
        let raw = r#"
horizon = 0.003

[[materials]]
name = "mat_a"
youngs_mod = 1.0e9
poisson_ratio = 0.30
density = 1200.0

[[materials]]
name = "mat_b"
youngs_mod = 5.0e8
poisson_ratio = 0.35
density = 1100.0

[[materials]]
name = "mat_c"
youngs_mod = 2.0e9
poisson_ratio = 0.25
density = 1500.0
"#;
        let pond: PondConfig = toml::from_str(raw).expect("valid PondConfig");
        PeriMaterialTable::from_config(&pond)
    }

    #[test]
    fn peri_corr_data_plugin_skips_duplicate_bond_plugin() {
        let toml_str = r#"
[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0
"#;
        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(peri_atom::PeriAtomPlugin)
            .add_plugins(soil_core::BondPlugin)
            .add_plugins(PeriCorrDataPlugin);

        let registry = app
            .get_resource_ref::<AtomDataRegistry>()
            .expect("AtomDataRegistry registered");
        assert!(registry.get::<BondStore>().is_some());
        assert!(registry.get::<PeriCorrAtom>().is_some());
        assert!(app.get_resource_ref::<ConstitutiveLawRegistry>().is_some());
        assert!(app.get_resource_ref::<CorrMaterialLaws>().is_some());
    }

    #[test]
    fn constitutive_law_registry_defaults_to_neo_hookean() {
        let table = sample_material_table();
        let cfg = CorrConfig::default();
        let reg = ConstitutiveLawRegistry::with_builtins();
        let laws = CorrMaterialLaws::from_config(&cfg, &table, &reg);

        assert_eq!(laws.len(), 3);
        assert!(laws.all_neo_hookean());
        for idx in 0..3 {
            assert_eq!(laws.law_name(idx), DEFAULT_CONSTITUTIVE_LAW);
        }

        let f: Mat3 = [[1.20, 0.10, 0.0], [0.0, 0.92, 0.0], [0.0, 0.0, 0.95]];
        for (idx, mat) in table.materials.iter().enumerate() {
            let expected = NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio)
                .pk1(&f)
                .unwrap();
            let got = laws.law(idx).pk1(&f).unwrap();
            assert!(frob(&sub(&got, &expected)) < 1e-12);
        }
    }

    #[test]
    fn constitutive_law_registry_multi_material_toml_dispatch() {
        let table = sample_material_table();
        let cfg: CorrConfig = toml::from_str(
            r#"
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[[materials]]
material = "mat_b"
law = "mooney_rivlin"
c10 = 1.5e8
c01 = 4.0e7
kappa = 8.0e8

[[materials]]
material = "mat_c"
law = "fixed_linear"
"#,
        )
        .expect("valid CorrConfig");

        let mut reg = ConstitutiveLawRegistry::with_builtins();
        reg.register("mooney_rivlin", |_mat, params| {
            let c10 = params
                .get("c10")
                .and_then(|v| v.as_float())
                .ok_or_else(|| "missing float 'c10'".to_string())?;
            let c01 = params
                .get("c01")
                .and_then(|v| v.as_float())
                .ok_or_else(|| "missing float 'c01'".to_string())?;
            let kappa = params
                .get("kappa")
                .and_then(|v| v.as_float())
                .ok_or_else(|| "missing float 'kappa'".to_string())?;
            Ok(Box::new(TestMooneyRivlin { c10, c01, kappa }))
        });
        reg.register_law("fixed_linear", ScaledLinearLaw { scale: 3.0e8 });

        let laws = CorrMaterialLaws::from_config(&cfg, &table, &reg);
        assert_eq!(laws.len(), 3);
        assert!(!laws.all_neo_hookean());
        assert_eq!(laws.law_name(0), "neo_hookean");
        assert_eq!(laws.law_name(1), "mooney_rivlin");
        assert_eq!(laws.law_name(2), "fixed_linear");

        let f: Mat3 = [[1.25, 0.08, 0.0], [0.0, 0.90, 0.0], [0.0, 0.0, 0.96]];
        let p0_expected = NeoHookean::from_youngs(
            table.materials[0].youngs_mod,
            table.materials[0].poisson_ratio,
        )
        .pk1(&f)
        .unwrap();
        let p1_expected = TestMooneyRivlin {
            c10: 1.5e8,
            c01: 4.0e7,
            kappa: 8.0e8,
        }
        .pk1(&f)
        .unwrap();
        let p2_expected = ScaledLinearLaw { scale: 3.0e8 }.pk1(&f).unwrap();

        assert!(frob(&sub(&laws.law(0).pk1(&f).unwrap(), &p0_expected)) < 1e-12);
        assert!(frob(&sub(&laws.law(1).pk1(&f).unwrap(), &p1_expected)) < 1e-12);
        assert!(frob(&sub(&laws.law(2).pk1(&f).unwrap(), &p2_expected)) < 1e-12);
        // Confirm all three materials produce distinct stresses.
        assert!(frob(&sub(&p0_expected, &p1_expected)) > 1.0e6);
        assert!(frob(&sub(&p1_expected, &p2_expected)) > 1.0e6);
    }

    #[test]
    fn constitutive_law_registry_custom_default_law() {
        let table = sample_material_table();
        let cfg: CorrConfig = toml::from_str(
            r#"
default_law = "scaled_from_youngs"

[[materials]]
material = "mat_b"
law = "neo_hookean"
"#,
        )
        .expect("valid CorrConfig");

        let reg = ConstitutiveLawRegistry::with_builtins().with_factory(
            "scaled_from_youngs",
            |mat, _params| {
                Ok(Box::new(ScaledLinearLaw {
                    scale: 0.5 * mat.youngs_mod,
                }))
            },
        );

        let laws = CorrMaterialLaws::from_config(&cfg, &table, &reg);
        assert!(!laws.all_neo_hookean());
        assert_eq!(laws.law_name(0), "scaled_from_youngs");
        assert_eq!(laws.law_name(1), "neo_hookean");
        assert_eq!(laws.law_name(2), "scaled_from_youngs");

        let f: Mat3 = [[1.10, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(
            (laws.law(0).pk1(&f).unwrap()[0][0] - 0.5 * table.materials[0].youngs_mod * 0.10).abs()
                < 1e-6
        );
        assert!(
            (laws.law(2).pk1(&f).unwrap()[0][0] - 0.5 * table.materials[2].youngs_mod * 0.10).abs()
                < 1e-6
        );
    }

    #[test]
    fn constitutive_law_registry_validation_errors() {
        let table = sample_material_table();
        let reg = ConstitutiveLawRegistry::with_builtins()
            .with_law("fixed_linear", ScaledLinearLaw { scale: 1.0e8 })
            .with_factory("needs_c10", |_mat, params| {
                if params.get("c10").and_then(|v| v.as_float()).is_none() {
                    return Err("missing required float parameter 'c10'".to_string());
                }
                Ok(Box::new(ScaledLinearLaw { scale: 1.0e8 }))
            });

        // Unknown material name.
        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "nonexistent"
law = "neo_hookean"
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg, &table, &reg)
            .err()
            .expect("should reject unknown material");
        assert!(err.contains("unknown material 'nonexistent'"), "{err}");

        // Duplicate material entry.
        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "neo_hookean"

[[materials]]
material = "mat_a"
law = "fixed_linear"
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg, &table, &reg)
            .err()
            .expect("should reject duplicate material");
        assert!(err.contains("duplicate entry for material 'mat_a'"), "{err}");

        // Unregistered law name.
        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "ogden_unregistered"
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg, &table, &reg)
            .err()
            .expect("should reject unknown law");
        assert!(err.contains("ogden_unregistered"), "{err}");
        assert!(err.contains("neo_hookean"), "{err}");

        // Extra TOML params on built-in neo_hookean.
        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "neo_hookean"
bogus = 42.0
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg, &table, &reg)
            .err()
            .expect("should reject extra params on built-in neo_hookean");
        assert!(err.contains("bogus"), "{err}");

        // Extra TOML params on fixed law.
        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "fixed_linear"
extra = 1.0
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg, &table, &reg)
            .err()
            .expect("should reject extra params on fixed law");
        assert!(err.contains("extra"), "{err}");

        // Factory validation error propagated.
        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "needs_c10"
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg, &table, &reg)
            .err()
            .expect("should propagate factory error");
        assert!(err.contains("missing required float parameter 'c10'"), "{err}");
    }
}
