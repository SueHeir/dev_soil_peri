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
//!    An inverted point (`det F` not positive) carries no stress, so [`stop_on_inverted_points`]
//!    stops the run on every rank. Points that lost more than half of their family in
//!    each direction do not count: their `F` no longer measures a deformation. Neither do the
//!    points listed in [`InvertedPointsIgnored`], for example those of a sacrificial support.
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
//! allow_inverted_points = false  # true: warn and go on without force on inverted points
//! #   A point is inverted if its neighbourhood is turned inside out; points that lost most of
//! #   their bonds are not counted.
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
    register_atom_data, Atom, AtomDataRegistry, BondEntry, BondStore, CommBuffers, CommResource,
    CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet, ScheduleSetupSet,
};
use soil_derive::AtomData;

use soil_peri_atom::{
    deformed_bond, refuse_lost_crossings, FamilyQuadrature, ImageCheck, PeriAtom, PeriMaterial,
    PeriMaterialTable, ResumedFamilies,
};
pub use soil_peri_atom::{cell_spacing, cell_spacing_for_dim, PartialVolumeScheme};

use crate::constitutive::ConstitutiveLaw;
use crate::force_state::{
    correspondence_bond_force_state, micromodulus_3d, stabilisation_bond_force_state,
};
use crate::neo_hookean::NeoHookean;
use crate::orthotropic::{frame_axes, Orthotropic};
use crate::shape::shape_tensor;
use crate::tensor::{det, identity, inverse, mul, outer, trace, zero, Mat3, Vec3};
use crate::transversely_isotropic::{normalise_direction, TransverselyIsotropic};

/// `bond_type` value of an intact bond participating in the correspondence force.
/// Matches `soil_peri_bond::BOND_INTACT` and `soil_peri_state::BOND_INTACT`.
pub const BOND_INTACT: u32 = 0;

/// Default dimensionless zero-energy-mode stabilisation gain `g`.
pub const DEFAULT_STABILISATION_COEFF: f64 = 0.1;

/// Default built-in constitutive law name (`"neo_hookean"`).
pub const DEFAULT_CONSTITUTIVE_LAW: &str = "neo_hookean";

/// Built-in 9-constant orthotropic constitutive law name (`"orthotropic"`).
pub const ORTHOTROPIC_CONSTITUTIVE_LAW: &str = "orthotropic";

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

/// Least `det F` that the intact bonds of an undeformed point must show for the point to count.
///
/// It lies just below 1/8, the value of a point with half of its family left in each direction.
const HALF_FAMILY: f64 = 0.12;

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
    /// Whether inverted points only cause a warning and carry no force, instead of a stop.
    ///
    /// A point is inverted if its neighbourhood is turned inside out; points that lost most of
    /// their bonds are not counted.
    #[serde(default)]
    pub allow_inverted_points: bool,
    /// Influence function `omega(|xi|)`.
    #[serde(default)]
    pub influence: CorrInfluenceFn,
    /// Partial-volume quadrature treatment at the horizon.
    #[serde(default)]
    pub partial_volume: PartialVolumeScheme,
    /// Spatial dimension `dim` (the plugins accept only the default `3`) used to recover
    /// cell spacing `dx = V^{1/dim}` from per-point cell volume `V` when
    /// `partial_volume = "linear"`.
    #[serde(
        default = "soil_peri_atom::default_dim",
        deserialize_with = "soil_peri_atom::deserialize_dim"
    )]
    pub dim: usize,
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
            allow_inverted_points: false,
            influence: CorrInfluenceFn::default(),
            partial_volume: PartialVolumeScheme::default(),
            dim: 3,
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
    BuiltinOrthotropic,
    Fixed(Arc<dyn ConstitutiveLaw>),
    Factory(ConstitutiveLawFactory),
}

/// A resolved per-material constitutive law stored in [`CorrMaterialLaws`].
///
/// Built-in laws ([`ResolvedLaw::NeoHookean`] and [`ResolvedLaw::Orthotropic`])
/// are stored inline as plain-old-data (`Copy`) values so the hot per-particle
/// stress loop avoids dynamic dispatch and heap allocation entirely and maps
/// cleanly onto a future GPU/CubeCL kernel. User-registered laws are held as
/// `Arc<dyn ConstitutiveLaw>` so the hot per-particle stress loop indexes a
/// flat `Vec<ResolvedLaw>` by `atom_type` with **zero heap allocations**.
///
/// # Future GPU / CubeCL Implications
///
/// `ResolvedLaw::NeoHookean` and `ResolvedLaw::Orthotropic` carry closed POD
/// parameters and read contiguous SoA columns (`PeriCorrAtom::direction`,
/// `PeriCorrAtom::direction2`), so they map directly to device buffers and
/// closed-enum `#[cube]` kernels. `ResolvedLaw::Custom` invokes
/// [`ConstitutiveLaw::pk1`] through a CPU trait-object vtable
/// (`&dyn ConstitutiveLaw`). GPU backends (CUDA, HIP, CubeCL) cannot execute
/// Rust `dyn Trait` vtables on device: a future GPU path must either represent
/// device-resident laws as closed POD enum variants / monomorphized `#[cube]`
/// kernels, or fall back to host-side `P(F)` evaluation for custom trait-object
/// laws.
#[derive(Clone)]
pub enum ResolvedLaw {
    /// Built-in compressible neo-Hookean hyperelastic law (statically
    /// dispatched, inlineable, POD parameters).
    NeoHookean(NeoHookean),
    /// Built-in 9-constant orthotropic Saint-Venant–Kirchhoff hyperelastic law
    /// (statically dispatched, inlineable, POD parameters), evaluated with each
    /// point's orthonormal frame `(PeriCorrAtom::direction[i],
    /// PeriCorrAtom::direction2[i])` or `(default_d1, default_d2)` when unset.
    Orthotropic {
        model: Orthotropic,
        default_d1: Vec3,
        default_d2: Vec3,
    },
    /// User-registered constitutive law dispatched via `&dyn ConstitutiveLaw`
    /// without per-particle allocation.
    Custom(Arc<dyn ConstitutiveLaw>),
}

impl ResolvedLaw {
    /// Evaluates `W(F)` using the per-point material frame `(d1, d2)` when the
    /// law is orientation-dependent (falling back to the material's default
    /// frame if either axis is zero).
    #[inline]
    pub fn energy_with_frame(&self, f: &Mat3, d1: Vec3, d2: Vec3) -> Option<f64> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.energy(f),
            ResolvedLaw::Orthotropic {
                model,
                default_d1,
                default_d2,
            } => {
                let (eff_d1, eff_d2) = if is_nonzero_dir(d1) && is_nonzero_dir(d2) {
                    (d1, d2)
                } else {
                    (*default_d1, *default_d2)
                };
                model.energy(f, eff_d1, eff_d2)
            }
            ResolvedLaw::Custom(law) => law.energy(f),
        }
    }

    /// Evaluates `P(F)` using the per-point material frame `(d1, d2)` when the
    /// law is orientation-dependent (falling back to the material's default
    /// frame if either axis is zero).
    #[inline]
    pub fn pk1_with_frame(&self, f: &Mat3, d1: Vec3, d2: Vec3) -> Option<Mat3> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.pk1(f),
            ResolvedLaw::Orthotropic {
                model,
                default_d1,
                default_d2,
            } => {
                let (eff_d1, eff_d2) = if is_nonzero_dir(d1) && is_nonzero_dir(d2) {
                    (d1, d2)
                } else {
                    (*default_d1, *default_d2)
                };
                model.pk1(f, eff_d1, eff_d2)
            }
            ResolvedLaw::Custom(law) => law.pk1(f),
        }
    }

    /// Returns a Voigt-average bulk modulus override for zero-energy-mode
    /// stabilisation when the law defines its own anisotropic moduli.
    #[inline]
    pub fn voigt_bulk_modulus_override(&self) -> Option<f64> {
        match self {
            ResolvedLaw::Orthotropic { model, .. } => Some(model.voigt_bulk_modulus()),
            ResolvedLaw::NeoHookean(_) | ResolvedLaw::Custom(_) => None,
        }
    }

    /// Returns the material's default orthonormal frame `(d1, d2)` if the law
    /// carries one.
    #[inline]
    pub fn default_frame(&self) -> Option<(Vec3, Vec3)> {
        match self {
            ResolvedLaw::Orthotropic {
                default_d1,
                default_d2,
                ..
            } => Some((*default_d1, *default_d2)),
            ResolvedLaw::NeoHookean(_) | ResolvedLaw::Custom(_) => None,
        }
    }
}

impl ConstitutiveLaw for ResolvedLaw {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.energy(f),
            ResolvedLaw::Orthotropic {
                model,
                default_d1,
                default_d2,
            } => model.energy(f, *default_d1, *default_d2),
            ResolvedLaw::Custom(law) => law.energy(f),
        }
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.pk1(f),
            ResolvedLaw::Orthotropic {
                model,
                default_d1,
                default_d2,
            } => model.pk1(f, *default_d1, *default_d2),
            ResolvedLaw::Custom(law) => law.pk1(f),
        }
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        match self {
            ResolvedLaw::NeoHookean(nh) => nh.cauchy(f),
            ResolvedLaw::Orthotropic {
                model,
                default_d1,
                default_d2,
            } => model.cauchy(f, *default_d1, *default_d2),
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

    /// Creates a registry pre-populated with built-in laws (`"neo_hookean"`,
    /// `"orthotropic"`).
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.entries.insert(
            DEFAULT_CONSTITUTIVE_LAW.to_string(),
            RegistryEntry::BuiltinNeoHookean,
        );
        reg.entries.insert(
            ORTHOTROPIC_CONSTITUTIVE_LAW.to_string(),
            RegistryEntry::BuiltinOrthotropic,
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
            RegistryEntry::BuiltinOrthotropic => parse_orthotropic_params(params),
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
                .map_err(|err| format!("soil_peri_corr material '{}' (law '{law_name}'): {err}", mat.name))?;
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
            ResolvedLaw::Orthotropic { .. } | ResolvedLaw::Custom(_) => {
                unreachable!("checked all_neo_hookean()")
            }
        }
    }

    /// Returns a Voigt-average bulk modulus override for material `mat_id`, if
    /// its resolved law defines anisotropic moduli.
    #[inline]
    pub fn voigt_bulk_modulus_override(&self, mat_id: usize) -> Option<f64> {
        self.laws
            .get(mat_id)
            .and_then(ResolvedLaw::voigt_bulk_modulus_override)
    }

    /// Returns the default orthonormal material frame `(d1, d2)` for material
    /// `mat_id`, if its resolved law carries one.
    #[inline]
    pub fn default_frame(&self, mat_id: usize) -> Option<(Vec3, Vec3)> {
        self.laws.get(mat_id).and_then(ResolvedLaw::default_frame)
    }
}

fn toml_number(params: &toml::Table, key: &str) -> Result<f64, String> {
    match params.get(key) {
        Some(toml::Value::Float(v)) => Ok(*v),
        Some(toml::Value::Integer(v)) => Ok(*v as f64),
        Some(_) => Err(format!("parameter '{key}' must be a number")),
        None => Err(format!(
            "built-in law '{ORTHOTROPIC_CONSTITUTIVE_LAW}' requires parameter '{key}'"
        )),
    }
}

fn toml_vec3(params: &toml::Table, key: &str, default: Vec3) -> Result<Vec3, String> {
    let Some(val) = params.get(key) else {
        return Ok(default);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| format!("parameter '{key}' must be a 3-element array of numbers"))?;
    if arr.len() != 3 {
        return Err(format!(
            "parameter '{key}' must have length 3, got {}",
            arr.len()
        ));
    }
    let mut out = [0.0_f64; 3];
    for (idx, item) in arr.iter().enumerate() {
        out[idx] = match item {
            toml::Value::Float(v) => *v,
            toml::Value::Integer(v) => *v as f64,
            _ => {
                return Err(format!(
                    "parameter '{key}[{idx}]' must be a number"
                ))
            }
        };
    }
    Ok(out)
}

fn parse_orthotropic_params(params: &toml::Table) -> Result<ResolvedLaw, String> {
    const ALLOWED: [&str; 11] = [
        "e1", "e2", "e3", "nu12", "nu13", "nu23", "g12", "g13", "g23", "d1", "d2",
    ];
    let mut unknown: Vec<&str> = params
        .keys()
        .map(String::as_str)
        .filter(|k| !ALLOWED.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(format!(
            "built-in law '{ORTHOTROPIC_CONSTITUTIVE_LAW}' does not accept unknown TOML parameters: {unknown:?}"
        ));
    }
    let e1 = toml_number(params, "e1")?;
    let e2 = toml_number(params, "e2")?;
    let e3 = toml_number(params, "e3")?;
    let nu12 = toml_number(params, "nu12")?;
    let nu13 = toml_number(params, "nu13")?;
    let nu23 = toml_number(params, "nu23")?;
    let g12 = toml_number(params, "g12")?;
    let g13 = toml_number(params, "g13")?;
    let g23 = toml_number(params, "g23")?;
    let d1_raw = toml_vec3(params, "d1", [1.0, 0.0, 0.0])?;
    let d2_raw = toml_vec3(params, "d2", [0.0, 1.0, 0.0])?;
    let [default_d1, default_d2, _] = frame_axes(d1_raw, d2_raw).ok_or_else(|| {
        format!(
            "built-in law '{ORTHOTROPIC_CONSTITUTIVE_LAW}' requires non-collinear finite frame axes d1={d1_raw:?}, d2={d2_raw:?}"
        )
    })?;
    let model = Orthotropic::from_engineering(e1, e2, e3, nu12, nu13, nu23, g12, g13, g23)?;
    Ok(ResolvedLaw::Orthotropic {
        model,
        default_d1,
        default_d2,
    })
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
    /// Per-point unit principal material direction `d1` (`d_hat`) in the
    /// reference configuration for anisotropic correspondence laws, forwarded
    /// to ghosts.
    #[forward]
    pub direction: Vec<[f64; 3]>,
    /// Second per-point unit material frame axis `d2` (orthogonal to
    /// `direction = d1`, with `d3 = d1 x d2`) in the reference configuration
    /// for orthotropic correspondence laws, forwarded to ghosts.
    #[forward]
    pub direction2: Vec<[f64; 3]>,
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
            direction2: Vec::new(),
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
    for (i, &rp) in pd.ref_pos[..nlocal].iter().enumerate() {
        let d = field(rp);
        set_corr_point_direction(corr, i, d);
    }
}

/// Sets and Gram–Schmidt orthonormalises the per-point right-handed material
/// frame `(d1, d2)` (`d3 = d1 x d2`) on [`PeriCorrAtom::direction`] and
/// [`PeriCorrAtom::direction2`].
///
/// # Panics
/// Panics if `d1` and `d2` are zero, non-finite, or collinear.
#[inline]
pub fn set_corr_point_frame(
    corr: &mut PeriCorrAtom,
    i: usize,
    d1: [f64; 3],
    d2: [f64; 3],
) {
    let [e1, e2, _] = frame_axes(d1, d2).unwrap_or_else(|| {
        panic!("set_corr_point_frame: frame axes d1={d1:?}, d2={d2:?} must be finite and non-collinear")
    });
    corr.direction[i] = e1;
    corr.direction2[i] = e2;
}

/// Prescribes a spatially varying per-point orthonormal material frame field
/// `(d1(X), d2(X))` on [`PeriCorrAtom::direction`] and
/// [`PeriCorrAtom::direction2`] over all local points using `PeriAtom::ref_pos`.
pub fn set_corr_frame_field<F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    mut field: F,
) where
    F: FnMut([f64; 3]) -> ([f64; 3], [f64; 3]),
{
    let nlocal = atoms.nlocal() as usize;
    for (i, &rp) in pd.ref_pos[..nlocal].iter().enumerate() {
        let (d1, d2) = field(rp);
        set_corr_point_frame(corr, i, d1, d2);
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
        compute_kinematics_and_stress_by_point_frame(
            atoms,
            pd,
            corr,
            bond_store,
            table,
            cfg,
            domain,
            map,
            |_i, mat_id, d1, d2, f_i| laws.law(mat_id).pk1_with_frame(f_i, d1, d2),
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
    compute_kinematics_and_stress_by_point_frame(
        atoms,
        pd,
        corr,
        bond_store,
        table,
        cfg,
        domain,
        map,
        |i, mat_id, d1, _d2, f_i| law_for_point(i, mat_id, d1).pk1(f_i),
    );
}

/// Recomputes `F`, `P(F)`, `P(F) K^{-1}`, and validity flags for every local point
/// using a closure that evaluates `P(F)` from
/// `(point_index, material_id, d1, d2, &F)`.
///
/// Reads `PeriCorrAtom::direction[i]` (`d1`) and `PeriCorrAtom::direction2[i]`
/// (`d2`) from contiguous SoA columns with zero per-particle heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn compute_kinematics_and_stress_by_point_frame<F>(
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &mut PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    pk1_for_point: F,
) where
    F: Fn(usize, usize, Vec3, Vec3, &Mat3) -> Option<Mat3>,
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
            let frac = pd.cell_fraction(cfg.partial_volume, r0, delta, j, cfg.dim);
            if frac <= 0.0 {
                continue;
            }
            let w = cfg.influence.omega(r0, delta);
            let wv = w * frac * vj;

            let xi_ij = pd.reference_bond(i, j, pflags, box_size);
            let y_ij = deformed_bond(
                [
                    atoms.pos[j][0] - pos_i[0],
                    atoms.pos[j][1] - pos_i[1],
                    atoms.pos[j][2] - pos_i[2],
                ],
                pd,
                i,
                j,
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

        let dir1_i = if i < corr.direction.len() {
            corr.direction[i]
        } else {
            [0.0; 3]
        };
        let dir2_i = if i < corr.direction2.len() {
            corr.direction2[i]
        } else {
            [0.0; 3]
        };
        match pk1_for_point(i, atoms.atom_type[i] as usize, dir1_i, dir2_i, &f_i) {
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
    corr_force_on_point_inner(i, atoms, pd, corr, bond_store, table, cfg, domain, map, None)
}

/// Computes the total correspondence + stabilisation force on local point `i`,
/// using [`CorrMaterialLaws`] to obtain Voigt-average bulk moduli for
/// anisotropic built-in laws (such as [`Orthotropic`]) in the stabilisation term.
#[allow(clippy::too_many_arguments)]
pub fn corr_force_on_point_with_laws(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    laws: &CorrMaterialLaws,
) -> Vec3 {
    corr_force_on_point_inner(
        i,
        atoms,
        pd,
        corr,
        bond_store,
        table,
        cfg,
        domain,
        map,
        Some(laws),
    )
}

#[allow(clippy::too_many_arguments)]
fn corr_force_on_point_inner(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    corr: &PeriCorrAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
    laws: Option<&CorrMaterialLaws>,
) -> Vec3 {
    let mut force_density = [0.0f64; 3];
    if corr.valid[i] <= 0.0 {
        return force_density;
    }

    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let v_i = pd.volume[i];
    let pos_i = atoms.pos[i];
    let f_i = flat_to_mat3(&corr.def_grad[i]);
    let pk_inv_i = flat_to_mat3(&corr.pk_inv[i]);
    let ti_bulk = cfg.transversely_isotropic.map(|ti_cfg| {
        ti_cfg
            .build()
            .expect("validated peri_corr.transversely_isotropic parameters")
            .voigt_bulk_modulus()
    });
    let mat_id_i = atoms.atom_type[i] as usize;
    let bulk_i = ti_bulk
        .or_else(|| laws.and_then(|l| l.voigt_bulk_modulus_override(mat_id_i)))
        .unwrap_or(table.materials[mat_id_i].bulk_modulus);
    // Supply the missing inverse length for dimensionless influence functions.
    let stabilisation_modulus = |bulk| {
        let c = micromodulus_3d(bulk, delta);
        match cfg.influence {
            CorrInfluenceFn::InverseLength => c,
            CorrInfluenceFn::Constant | CorrInfluenceFn::LinearDecay => c / delta,
        }
    };
    let c_i = stabilisation_modulus(bulk_i);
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
        let frac = pd.cell_fraction(cfg.partial_volume, r0, delta, j, cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let omega = cfg.influence.omega(r0, delta);

        let xi_ij = pd.reference_bond(i, j, pflags, box_size);
        let xi_ji = [-xi_ij[0], -xi_ij[1], -xi_ij[2]];

        let pk_inv_j = flat_to_mat3(&corr.pk_inv[j]);
        let mut t_ij = correspondence_bond_force_state(&pk_inv_i, &xi_ij, omega);
        let mut t_ji = correspondence_bond_force_state(&pk_inv_j, &xi_ji, omega);

        if g > 0.0 {
            let y_ij = deformed_bond(
                [
                    atoms.pos[j][0] - pos_i[0],
                    atoms.pos[j][1] - pos_i[1],
                    atoms.pos[j][2] - pos_i[2],
                ],
                pd,
                i,
                j,
                pflags,
                box_size,
            );
            let y_ji = [-y_ij[0], -y_ij[1], -y_ij[2]];
            let f_j = flat_to_mat3(&corr.def_grad[j]);
            let mat_id_j = atoms.atom_type[j] as usize;
            let bulk_j = ti_bulk
                .or_else(|| laws.and_then(|l| l.voigt_bulk_modulus_override(mat_id_j)))
                .unwrap_or(table.materials[mat_id_j].bulk_modulus);
            let c_j = stabilisation_modulus(bulk_j);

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
/// inverse nonlocal shape tensor `K^{-1}` for every local point; panics if no point has one.
#[allow(clippy::too_many_arguments)]
pub fn build_corr_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    mut table: ResMut<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    laws: Res<CorrMaterialLaws>,
    domain: Res<Domain>,
    neighbor: Res<Neighbor>,
    comm: Res<CommResource>,
    resumed: Option<Res<ResumedFamilies>>,
    mut built: Local<bool>,
) {
    if *built {
        return;
    }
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
    table.record_family(cfg.partial_volume, cfg.dim);
    // Only a checkpoint brings them; a program may have set the stored values on new points.
    let restored = resumed.is_some_and(|resumed| resumed.0)
        && corr.shape_trace[..nlocal].iter().any(|&t| t > 0.0);
    *built = comm.all_reduce_sum_f64(f64::from(u8::from(restored))) > 0.0;
    if *built {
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

    let cfg_default_d = cfg.default_direction();
    for i in 0..nlocal {
        corr.ref_pos[i] = pd.ref_pos[i];
        let mat_id = atoms.atom_type[i] as usize;
        let (mat_d1, mat_d2) = laws
            .default_frame(mat_id)
            .unwrap_or((cfg_default_d, [0.0, 1.0, 0.0]));
        if i < corr.direction.len() && !is_nonzero_dir(corr.direction[i]) {
            corr.direction[i] = mat_d1;
        }
        if i < corr.direction2.len() && !is_nonzero_dir(corr.direction2[i]) {
            corr.direction2[i] = mat_d2;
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

    let mut images = ImageCheck::new(
        &domain,
        delta,
        FamilyQuadrature {
            partial_volume: cfg.partial_volume,
            dim: cfg.dim,
        },
    );
    for i in 0..nlocal {
        let search = cfg
            .partial_volume
            .search_radius_for_volume(delta, pd.volume[i], cfg.dim);
        images.visit([0.0; 3], pd.volume[i]);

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
                &mut images,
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
    images.finish(&comm);
    *built = true;

    let entries = comm.all_reduce_sum_f64(family_entries as f64) as u64;
    let invertible = corr.valid[..nlocal].iter().filter(|&&v| v > 0.0).count();
    assert!(
        entries == 0 || comm.all_reduce_sum_f64(invertible as f64) > 0.0,
        "[peri_corr] every point's shape tensor is singular, so no point carries a force: the \
         lattice is flat or straight. Make it at least two cells thick in every direction"
    );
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
        let frac = pd.cell_fraction(cfg.partial_volume, r0, delta, j, cfg.dim);
        if frac <= 0.0 {
            continue;
        }
        let d = min_image(
            [
                atoms.pos[j][0] - xi[0],
                atoms.pos[j][1] - xi[1],
                atoms.pos[j][2] - xi[2],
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
    images: &mut ImageCheck,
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
                    atoms.pos[j][0] - xi[0],
                    atoms.pos[j][1] - xi[1],
                    atoms.pos[j][2] - xi[2],
                ],
                pflags,
                box_size,
            );
            let r2 = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
            if r2 <= 0.0 || r2 > search_sq {
                continue;
            }
            images.visit(d, pd.volume[j]);
            let r0 = r2.sqrt();
            bonds.push(BondEntry {
                partner_tag: tag,
                bond_type: BOND_INTACT,
                r0,
            });
            let vj = pd.volume[j];
            let frac = pd.cell_fraction(cfg.partial_volume, r0, delta, j, cfg.dim);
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

/// `det F` that point `i` would have without deformation: 1 with all bonds, 0 if the intact ones
/// lie in a plane.
#[allow(clippy::too_many_arguments)]
fn undeformed_det(
    i: usize,
    corr: &PeriCorrAtom,
    pd: &PeriAtom,
    bonds: &[BondEntry],
    table: &PeriMaterialTable,
    cfg: &CorrConfig,
    domain: &Domain,
    map: &TagIndex,
) -> f64 {
    let (mut xi, mut omega, mut weight) = (Vec::new(), Vec::new(), Vec::new());
    for bond in bonds
        .iter()
        .filter(|bond| bond.bond_type == BOND_INTACT && bond.r0 > 0.0)
    {
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let volume = pd.volume[j];
        let delta = table.horizon;
        let fraction = pd.cell_fraction(cfg.partial_volume, bond.r0, delta, j, cfg.dim);
        xi.push(pd.reference_bond(i, j, domain.periodic_flags(), domain.size));
        omega.push(cfg.influence.omega(bond.r0, delta));
        weight.push(fraction.max(0.0) * volume);
    }
    det(&mul(
        &shape_tensor(&xi, &omega, &weight),
        &flat_to_mat3(&corr.k_inv[i]),
    ))
}

/// Optional resource: tags of the points that [`stop_on_inverted_points`] leaves out.
///
/// It is meant for auxiliary points, for example a rigid or sacrificial support behind a body: its
/// outer layer has neighbours on one side only and can invert first, while the body is still sound.
/// **Results at listed points must not be read.** They still carry no force when they are inverted,
/// and one rank warns the first time that happens.
///
/// Tags, not indices, because points move between ranks and are sorted. Every rank needs the whole
/// list, not only the tags of its own points. The run stops if the lists differ between ranks or if
/// a tag belongs to no point. The list can be set or changed until the check runs in a step.
#[derive(Clone, Debug, Default)]
pub struct InvertedPointsIgnored(pub Vec<u32>);

/// Returns the tags of an [`InvertedPointsIgnored`] in ascending order, each once.
///
/// Every rank must call this.
///
/// # Panics
/// On every rank if the lists differ between ranks or if a tag belongs to no point.
fn checked_tags(list: &[u32], atoms: &Atom, comm: &CommResource) -> Vec<u32> {
    let mut tags = list.to_vec();
    tags.sort_unstable();
    tags.dedup();

    // FNV-1a, cut to the 53 bits that an `f64` holds exactly.
    let hash = tags.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &tag| {
        (hash ^ u64::from(tag)).wrapping_mul(0x0100_0000_01b3)
    });
    let hash = (hash >> 11) as f64;
    assert!(
        comm.all_reduce_min_f64(hash) == -comm.all_reduce_min_f64(-hash),
        "[peri_corr] the list InvertedPointsIgnored differs between ranks. Every rank needs \
         the whole list, because points move between ranks"
    );

    let mut here: Vec<u32> = atoms.tag[..atoms.nlocal() as usize].to_vec();
    here.sort_unstable();
    let missing_among_first = |n: usize| {
        let found = tags[..n]
            .iter()
            .filter(|tag| here.binary_search(tag).is_ok())
            .count();
        n - comm.all_reduce_sum_f64(found as f64) as usize
    };
    let missing = missing_among_first(tags.len());
    if missing > 0 {
        // The first `low` tags all exist, and one of the first `high` does not.
        let (mut low, mut high) = (0, tags.len());
        while high - low > 1 {
            let middle = low.midpoint(high);
            if missing_among_first(middle) > 0 {
                high = middle;
            } else {
                low = middle;
            }
        }
        panic!(
            "[peri_corr] the list InvertedPointsIgnored names tags that belong to no point \
             ({missing}), the lowest is {}",
            tags[low]
        );
    }
    tags
}

/// What [`stop_on_inverted_points`] keeps between steps.
#[derive(Default)]
pub struct InvertedPointsState {
    /// Largest number of inverted points so far.
    most: f64,
    /// The list as it was at the last check of its tags.
    list: Vec<u32>,
    /// The same, sorted.
    ignored: Vec<u32>,
    /// Whether a warning about listed points was given.
    warned: bool,
}

/// Update system: stops every rank if a point is inverted, or warns if that is allowed.
///
/// The warning comes from one rank, and only when more points are inverted than ever before.
/// Points in [`InvertedPointsIgnored`] do not count.
#[allow(clippy::too_many_arguments)]
pub fn stop_on_inverted_points(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    list: Option<Res<InvertedPointsIgnored>>,
    mut state: Local<InvertedPointsState>,
) {
    let store = registry.expect::<BondStore>("stop_on_inverted_points");
    let pd = registry.expect::<PeriAtom>("stop_on_inverted_points");
    let corr = registry.expect::<PeriCorrAtom>("stop_on_inverted_points");
    let mut map = None;
    let nlocal = (atoms.nlocal() as usize).min(store.bonds.len());
    let inverted = (0..nlocal).filter(|&i| {
        let det_f = det(&flat_to_mat3(&corr.def_grad[i]));
        if corr.shape_trace[i] <= 0.0 || (det_f > 0.0 && det_f.is_finite()) {
            return false;
        }
        let map = map.get_or_insert_with(|| tag_index_map(&atoms));
        undeformed_det(i, &corr, &pd, &store.bonds[i], &table, &cfg, &domain, map) > HALF_FAMILY
    });
    let inverted: Vec<u32> = inverted.map(|i| atoms.tag[i]).collect();
    let list = list.as_deref().map_or(&[][..], |list| &list.0);
    // Number and lowest tag of the inverted points of this rank that are listed, or are not.
    let here = |ignored: &[u32], listed: bool| {
        inverted
            .iter()
            .filter(|tag| ignored.binary_search(tag).is_ok() == listed)
            .fold((0.0, f64::INFINITY), |(count, lowest), &tag| {
                (count + 1.0, f64::min(lowest, f64::from(tag)))
            })
    };

    // Every rank takes part, also one without points. NaN tells all ranks that the list is new
    // on one of them, so a list that does not change costs no communication.
    let (mut count, mut lowest) = here(&state.ignored, false);
    if list != state.list {
        count = f64::NAN;
    }
    count = comm.all_reduce_sum_f64(count);
    if count.is_nan() {
        state.ignored = checked_tags(list, &atoms, &comm);
        state.list = list.to_vec();
        (count, lowest) = here(&state.ignored, false);
        count = comm.all_reduce_sum_f64(count);
    }

    if !state.ignored.is_empty() && !state.warned {
        let (count, lowest) = here(&state.ignored, true);
        let count = comm.all_reduce_sum_f64(count);
        if count > 0.0 {
            state.warned = true;
            let tag = comm.all_reduce_min_f64(lowest);
            if comm.rank() == 0 {
                eprintln!(
                    "[peri_corr] warning: {count} listed points are inverted (det F is not \
                     positive), lowest tag {tag}. The check leaves them out and they carry no \
                     force; results at listed points must not be read"
                );
            }
        }
    }

    if count <= state.most {
        return;
    }
    state.most = count;
    let tag = comm.all_reduce_min_f64(lowest);
    let found = format!("{count} inverted points (det F is not positive), lowest tag {tag}");
    assert!(
        cfg.allow_inverted_points,
        "[peri_corr] {found}. They would carry no force; set peri_corr.allow_inverted_points = true \
         to go on without them"
    );
    if comm.rank() == 0 {
        eprintln!("[peri_corr] warning: {found} carry no force");
    }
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
    laws: Res<CorrMaterialLaws>,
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
        let f = corr_force_on_point_with_laws(
            i,
            &atoms,
            &pd,
            &corr,
            &bond_store,
            &table,
            &cfg,
            &domain,
            &map,
            &laws,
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
            cfg.dim == 3,
            "[peri_corr] dim = {} is not supported, only dim = 3: the 3-D shape tensor of a flat or straight family is singular and gives no force",
            cfg.dim
        );
        soil_peri_atom::declare_mechanics(app, "peri_corr", cfg.dim);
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
        // A checkpoint whose bonds are not known must be refused first, as `F` is wrong then.
        app.add_update_system(
            stop_on_inverted_points
                .after("peri_corr_kinematics")
                .after(refuse_lost_crossings)
                .before("peri_corr_ghost_sync"),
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
    use soil_peri_atom::PondConfig;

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
            if !j.is_finite() || j <= 0.0 {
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
            if !j.is_finite() || j <= 0.0 {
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
        app.add_plugins(soil_peri_atom::PeriAtomPlugin)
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

    #[test]
    fn constitutive_law_registry_builtin_orthotropic_and_validation() {
        let table = sample_material_table();
        let reg = ConstitutiveLawRegistry::with_builtins();
        assert!(reg.contains(ORTHOTROPIC_CONSTITUTIVE_LAW));

        let cfg: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_b"
law = "orthotropic"
e1 = 120.0e9
e2 = 24.0e9
e3 = 10.0e9
nu12 = 0.28
nu13 = 0.32
nu23 = 0.40
g12 = 7.5e9
g13 = 5.0e9
g23 = 3.0e9
d1 = [0.8660254037844386, 0.5, 0.0]
d2 = [-0.5, 0.8660254037844386, 0.0]
"#,
        )
        .expect("valid orthotropic CorrConfig");

        let laws = CorrMaterialLaws::from_config(&cfg, &table, &reg);
        assert!(!laws.all_neo_hookean());
        assert_eq!(laws.law_name(0), "neo_hookean");
        assert_eq!(laws.law_name(1), "orthotropic");
        assert!(laws.voigt_bulk_modulus_override(0).is_none());
        assert!(laws.voigt_bulk_modulus_override(1).is_some());
        assert!(laws.default_frame(1).is_some());

        let expected_model = Orthotropic::from_engineering(
            120.0e9, 24.0e9, 10.0e9, 0.28, 0.32, 0.40, 7.5e9, 5.0e9, 3.0e9,
        )
        .unwrap();
        let f: Mat3 = [[1.05, 0.02, -0.01], [0.01, 0.98, 0.03], [-0.02, 0.01, 1.02]];
        let d1_def = [0.8660254037844386, 0.5, 0.0];
        let d2_def = [-0.5, 0.8660254037844386, 0.0];
        let p_def = laws.law(1).pk1(&f).unwrap();
        let p_exp = expected_model.pk1(&f, d1_def, d2_def).unwrap();
        assert!(frob(&sub(&p_def, &p_exp)) / frob(&p_exp) < 1e-13);

        // Per-point frame override via pk1_with_frame
        let d1_pt = [0.0, 0.0, 1.0];
        let d2_pt = [1.0, 0.0, 0.0];
        let p_pt = laws.law(1).pk1_with_frame(&f, d1_pt, d2_pt).unwrap();
        let p_pt_exp = expected_model.pk1(&f, d1_pt, d2_pt).unwrap();
        assert!(frob(&sub(&p_pt, &p_pt_exp)) / frob(&p_pt_exp) < 1e-13);
        assert!(frob(&sub(&p_pt, &p_def)) / frob(&p_def) > 0.1);

        // Missing required constant rejected
        let cfg_missing: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "orthotropic"
e1 = 120.0e9
e2 = 24.0e9
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg_missing, &table, &reg)
            .err()
            .expect("missing e3 must fail");
        assert!(err.contains("e3"), "{err}");

        // Unknown key rejected
        let cfg_unknown: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "orthotropic"
e1 = 120.0e9
e2 = 24.0e9
e3 = 10.0e9
nu12 = 0.28
nu13 = 0.32
nu23 = 0.40
g12 = 7.5e9
g13 = 5.0e9
g23 = 3.0e9
bogus = 1.0
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg_unknown, &table, &reg)
            .err()
            .expect("unknown key must fail");
        assert!(err.contains("bogus"), "{err}");

        // Collinear d1/d2 rejected
        let cfg_collinear: CorrConfig = toml::from_str(
            r#"
[[materials]]
material = "mat_a"
law = "orthotropic"
e1 = 120.0e9
e2 = 24.0e9
e3 = 10.0e9
nu12 = 0.28
nu13 = 0.32
nu23 = 0.40
g12 = 7.5e9
g13 = 5.0e9
g23 = 3.0e9
d1 = [1.0, 0.0, 0.0]
d2 = [-2.0, 0.0, 0.0]
"#,
        )
        .unwrap();
        let err = CorrMaterialLaws::try_from_config(&cfg_collinear, &table, &reg)
            .err()
            .expect("collinear d1/d2 must fail");
        assert!(err.contains("non-collinear"), "{err}");
    }

    #[test]
    fn corr_config_dim_defaults_to_three_and_parses_int_and_word() {
        let def = CorrConfig::default();
        assert_eq!(def.dim, 3);

        let c_empty: CorrConfig = toml::from_str("").unwrap();
        assert_eq!(c_empty.dim, 3);

        let c1: CorrConfig = toml::from_str("dim = 1\n").unwrap();
        assert_eq!(c1.dim, 1);

        let c2: CorrConfig = toml::from_str("dim = \"two\"\n").unwrap();
        assert_eq!(c2.dim, 2);

        let c3: CorrConfig = toml::from_str("dim = \"three\"\n").unwrap();
        assert_eq!(c3.dim, 3);
    }

    #[test]
    fn corr_cell_spacing_deduplicated_with_peri_atom() {
        let dx = 2.5e-3;
        assert_eq!(cell_spacing_for_dim(dx, 1), soil_peri_atom::cell_spacing_for_dim(dx, 1));
        assert_eq!(
            cell_spacing_for_dim(dx * dx, 2),
            soil_peri_atom::cell_spacing_for_dim(dx * dx, 2)
        );
        assert_eq!(
            cell_spacing_for_dim(dx * dx * dx, 3),
            soil_peri_atom::cell_spacing_for_dim(dx * dx * dx, 3)
        );
        assert_eq!(cell_spacing(dx * dx * dx), soil_peri_atom::cell_spacing(dx * dx * dx));
        assert!((cell_spacing_for_dim(dx, 1) - dx).abs() < 1e-15);
        assert!((cell_spacing_for_dim(dx * dx, 2) - dx).abs() < 1e-15);
        assert!((cell_spacing_for_dim(dx * dx * dx, 3) - dx).abs() < 1e-15);
    }

    #[test]
    fn checkerboard_restoring_force_is_unit_invariant() {
        fn restoring_force(influence: CorrInfluenceFn, dx: f64, bulk: f64) -> f64 {
            let cfg = CorrConfig {
                influence,
                stabilisation_coeff: 0.1,
                ..CorrConfig::default()
            };
            let table = PeriMaterialTable {
                horizon: 1.4 * dx,
                materials: vec![PeriMaterial {
                    name: "mat".to_string(),
                    density: 1.0,
                    youngs_mod: 1.5 * bulk,
                    poisson_ratio: 0.25,
                    bulk_modulus: bulk,
                    shear_modulus: 0.6 * bulk,
                    micromodulus: 0.0,
                    critical_stretch: f64::INFINITY,
                }],
                critical_stretch_overrides: Vec::new(),
                family: None,
                planar: None,
            };
            let mut atoms = Atom::new();
            let registry = AtomDataRegistry::new();
            let mut pd = PeriAtom::new();
            let mut corr = PeriCorrAtom::new();
            let mut bonds = BondStore::new();

            // The six axial neighbours move opposite to the centre. Symmetry
            // gives F = I and zero stress throughout the checkerboard.
            for i in 0..7 {
                let tag = (i + 1) as u32;
                soil_core::ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(tag as u64)
                    .unwrap();
                let mut x = [0.0; 3];
                if i != 0 {
                    x[(i - 1) / 2] = if i % 2 == 0 { dx } else { -dx };
                    bonds.bonds[0].push(BondEntry {
                        partner_tag: tag,
                        bond_type: BOND_INTACT,
                        r0: dx,
                    });
                }
                bonds.bonds.push(Vec::new());
                pd.ref_pos.push(x);
                pd.volume.push(dx.powi(3));
                corr.def_grad.push(mat3_to_flat(&identity()));
                corr.pk_inv.push(mat3_to_flat(&zero()));
                corr.valid.push(1.0);
                atoms.tag[i] = tag;
                atoms.atom_type[i] = 0;
                x[0] += if i == 0 { 0.01 * dx } else { -0.01 * dx };
                atoms.pos[i] = x;
            }
            let force = corr_force_on_point(
                0,
                &atoms,
                &pd,
                &corr,
                &bonds,
                &table,
                &cfg,
                &Domain::new(),
                &tag_index_map(&atoms),
            );
            -force[0] / (bulk * dx * dx)
        }

        for influence in [
            CorrInfluenceFn::InverseLength,
            CorrInfluenceFn::Constant,
            CorrInfluenceFn::LinearDecay,
        ] {
            let si = restoring_force(influence, 1.0e-3, 1.0e9);
            let mm = restoring_force(influence, 1.0, 1.0e3);
            assert!(
                si > 0.0 && mm > 0.0 && (mm - si).abs() <= 1.0e-10 * si,
                "{influence:?}: m/Pa={si:e}, mm/MPa={mm:e}"
            );
        }
    }

    #[test]
    fn corr_partial_volume_linear_is_dim_aware_in_1d_2d_and_unchanged_in_3d() {
        let dx = 1.0e-3;
        let delta = 2.0 * dx;

        for (dim, vol) in [(1usize, dx), (2, dx * dx), (3, dx * dx * dx)] {
            let cfg = CorrConfig {
                partial_volume: PartialVolumeScheme::Linear,
                dim,
                stabilisation_coeff: 0.0,
                ..CorrConfig::default()
            };

            // Search radius must be exact delta + 0.5 * dx for all dim in {1, 2, 3}.
            let search = cfg
                .partial_volume
                .search_radius_for_volume(delta, vol, cfg.dim);
            assert!(
                (search - (delta + 0.5 * dx)).abs() < 1e-15,
                "dim={dim}: search_radius got {search}, expected {}",
                delta + 0.5 * dx
            );

            // Build a 1-D chain along x (centre at index 3) with neighbours at r0 = dx, 2*dx, 3*dx.
            let mut atoms = Atom::new();
            let registry = AtomDataRegistry::new();
            let mut pd = PeriAtom::new();
            let mut corr = PeriCorrAtom::new();
            let mut bond_store = BondStore::new();

            let eps = 0.02;
            for (idx, ix) in (-3i32..=3).enumerate() {
                let x0 = (ix as f64) * dx;
                let x = x0 * (1.0 + eps);
                let tag = (idx + 1) as u32;
                soil_core::ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(tag as u64)
                    .unwrap();
                atoms.tag[idx] = tag;
                atoms.atom_type[idx] = 0;
                atoms.pos[idx] = [x as soil_core::Real, 0.0, 0.0];
                pd.ref_pos.push([x0, 0.0, 0.0]);
                pd.volume.push(vol);
                pd.n0.push(0.0);
                pd.damage.push(0.0);
                corr.ref_pos.push([x0, 0.0, 0.0]);
                // Set K^{-1} = I so def_grad = num directly exposes the exact weighted sum!
                corr.k_inv.push(mat3_to_flat(&identity()));
                corr.def_grad.push(mat3_to_flat(&identity()));
                corr.pk1.push(mat3_to_flat(&zero()));
                corr.pk_inv.push(mat3_to_flat(&zero()));
                corr.shape_trace.push(1.0);
                corr.valid.push(1.0);
                corr.direction.push([1.0, 0.0, 0.0]);
                corr.direction2.push([0.0, 1.0, 0.0]);
                bond_store.bonds.push(Vec::new());
            }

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
                horizon: delta,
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
            let domain = Domain::new();
            let map = tag_index_map(&atoms);

            compute_kinematics_and_stress(
                &atoms,
                &pd,
                &mut corr,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
            );

            // With K^{-1} = I and omega(r0) = 1/r0 (default InverseLength):
            // F_00 = sum_j (1/r0) * frac_j * vol * ((1+eps)*xi_x) * xi_x
            //      = (1 + eps) * vol * sum_j r0 * frac_j
            //      = (1 + eps) * vol * 2 * (dx * 1.0 + 2*dx * 0.5 + 3*dx * 0.0)
            //      = (1 + eps) * 4 * dx * vol.
            let expected_f00 = (1.0 + eps) * 4.0 * dx * vol;
            assert!(
                (corr.def_grad[3][0] - expected_f00).abs() <= 1e-12 * expected_f00,
                "dim={dim}: F_00 got {}, expected {expected_f00}",
                corr.def_grad[3][0]
            );

            // Verify corr_force_on_point also ignores r0 = 3*dx neighbour (frac = 0).
            corr.pk_inv[6] = mat3_to_flat(&[
                [1.0e9, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]);
            let f_a = corr_force_on_point(3, &atoms, &pd, &corr, &bond_store, &table, &cfg, &domain, &map);
            corr.pk_inv[6] = mat3_to_flat(&zero());
            let f_b = corr_force_on_point(3, &atoms, &pd, &corr, &bond_store, &table, &cfg, &domain, &map);
            assert_eq!(
                f_a, f_b,
                "dim={dim}: r0 = 3*dx neighbour must carry zero weight in corr_force_on_point"
            );
        }
    }
}
