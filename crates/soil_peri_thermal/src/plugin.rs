//! GRASS plugin wiring for bond-based peridynamic heat conduction.
//!
//! [`PeriThermalPlugin`] attaches nonlocal bond-based heat conduction to a
//! SOIL/GRASS peridynamics simulation:
//!
//! - [`PeriThermalAtom`] registers per-point SoA columns (`temperature`,
//!   `conductivity`, `heat_capacity`, `heat_source`, `heat_rate`,
//!   `surface_correction`) as SOIL [`AtomData`](soil_core::AtomData).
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

mod rows;

use std::collections::HashSet;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriMaterialTable, StepTimestep};
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::Deserialize;
use soil_core::{
    register_atom_data, Atom, AtomDataRegistry, BondEntry, BondStore, CommBuffers, CommResource,
    CommState, CommTopology, Config, Domain, Neighbor, ParticleSimScheduleSet, RunConfig,
    ScheduleSetupSet,
};

use crate::boundary::{
    bond_correction, correction_factors, ConvectiveLayer, FixedLayer, FixedLayerTable, FluxLayer,
    RadialFixedLayer,
};
use crate::kernel::{
    harmonic_conductivity, micro_conductivity, pair_rate, stable_dt, ConductivityLaw, Dim,
};
use crate::ortho::{
    ortho_bond_correction_in_frame, ortho_correction_factors_in_frame,
    ortho_pair_micro_conductivity_in_frame, update_ortho_conductivity_from_temperature_by_type,
    validate_ortho_k, OrthoFrame, OrthotropicConductivity, OrthotropicConductivityLaw,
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
/// Matches `soil_peri_bond::BOND_INTACT` and `soil_peri_state::BOND_INTACT`.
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

/// Per-material temperature-dependent thermal conductivity law override
/// (`[[peri_thermal.material_conductivity_laws]]`).
///
/// Matches a material declared in `[[dev_soil_peri.materials]]` by name and
/// overrides `[peri_thermal.conductivity_law]` / `[peri_thermal].conductivity`
/// for points of that material type.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct MaterialConductivityLaw {
    /// Material name matching a `[[dev_soil_peri.materials]]` entry.
    pub material: String,
    /// Temperature-dependent thermal conductivity law `k(T)` [W/(m*K)] for
    /// this material (`law = "constant" | "linear" | "tabulated"`).
    #[serde(flatten)]
    pub law: ConductivityLaw,
}

/// Per-material 3-D orthotropic temperature-dependent thermal conductivity law
/// and rotated material frame override
/// (`[[peri_thermal.material_conductivity_ortho_laws]]`).
///
/// Matches a material declared in `[[dev_soil_peri.materials]]` by name and
/// overrides `[peri_thermal.conductivity_ortho_law]` /
/// `[peri_thermal.conductivity_ortho]` and/or `[peri_thermal.ortho_frame]` for
/// points of that material type.
///
/// Deserializes from TOML with:
/// - `material = "<name>"` (required)
/// - optional per-axis conductivity laws supplied either as
///   `law = [law1, law2, law3]` (aliases `laws`, `conductivity_ortho_law`),
///   or as `law = { k1 = ..., k2 = ..., k3 = ... }` / `{ kx, ky, kz }`,
///   or as top-level `k1`/`k2`/`k3` (or `kx`/`ky`/`kz`) subtables,
///   or as static `conductivity_ortho = [k1, k2, k3]` / `{ kx, ky, kz }`
/// - optional `ortho_frame = { d1 = [...], d2 = [...] }`
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialOrthotropicConductivityLaw {
    /// Material name matching a `[[dev_soil_peri.materials]]` entry.
    pub material: String,
    /// Optional per-axis temperature-dependent orthotropic conductivity laws
    /// `[k_1(T), k_2(T), k_3(T)]` [W/(m*K)] along this material's principal
    /// axes. When `None`, falls back to `[peri_thermal.conductivity_ortho_law]`
    /// / `[peri_thermal.conductivity_ortho]`.
    pub law: Option<OrthotropicConductivityLaw>,
    /// Optional 3-D orthonormal material frame `(d1, d2)` for this material.
    /// When `None`, falls back to `[peri_thermal.ortho_frame]` (or
    /// [`OrthoFrame::IDENTITY`]).
    pub ortho_frame: Option<OrthoFrame>,
}

impl MaterialOrthotropicConductivityLaw {
    /// Constructs a per-material orthotropic conductivity law override without
    /// a custom material frame (inheriting `[peri_thermal.ortho_frame]` or
    /// [`OrthoFrame::IDENTITY`]).
    pub fn new(material: impl Into<String>, law: OrthotropicConductivityLaw) -> Self {
        Self {
            material: material.into(),
            law: Some(law),
            ortho_frame: None,
        }
    }

    /// Constructs a per-material orthotropic conductivity law override with an
    /// explicit rotated material frame.
    pub fn with_frame(
        material: impl Into<String>,
        law: OrthotropicConductivityLaw,
        ortho_frame: OrthoFrame,
    ) -> Self {
        Self {
            material: material.into(),
            law: Some(law),
            ortho_frame: Some(ortho_frame),
        }
    }

    /// Constructs a frame-only per-material override that inherits the global
    /// `[peri_thermal.conductivity_ortho_law]` / `[peri_thermal.conductivity_ortho]`.
    pub fn frame_only(material: impl Into<String>, ortho_frame: OrthoFrame) -> Self {
        Self {
            material: material.into(),
            law: None,
            ortho_frame: Some(ortho_frame),
        }
    }
}

impl<'de> Deserialize<'de> for MaterialOrthotropicConductivityLaw {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct MatOrthoVisitor;

        impl<'de> Visitor<'de> for MatOrthoVisitor {
            type Value = MaterialOrthotropicConductivityLaw;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str(
                    "a table with 'material', optional orthotropic conductivity law \
                     ('law'/'laws'/'conductivity_ortho_law', 'k1'/'k2'/'k3', 'kx'/'ky'/'kz', \
                     or 'conductivity_ortho'), and optional 'ortho_frame'",
                )
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut material: Option<String> = None;
                let mut law: Option<OrthotropicConductivityLaw> = None;
                let mut static_k: Option<OrthotropicConductivity> = None;
                let mut l0: Option<ConductivityLaw> = None;
                let mut l1: Option<ConductivityLaw> = None;
                let mut l2: Option<ConductivityLaw> = None;
                let mut ortho_frame: Option<OrthoFrame> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "material" => {
                            if material.is_some() {
                                return Err(de::Error::duplicate_field("material"));
                            }
                            material = Some(map.next_value::<String>()?);
                        }
                        "law" | "laws" | "conductivity_ortho_law" => {
                            if law.is_some() {
                                return Err(de::Error::duplicate_field("law"));
                            }
                            law = Some(map.next_value::<OrthotropicConductivityLaw>()?);
                        }
                        "conductivity_ortho" => {
                            if static_k.is_some() {
                                return Err(de::Error::duplicate_field("conductivity_ortho"));
                            }
                            static_k = Some(map.next_value::<OrthotropicConductivity>()?);
                        }
                        "kx" | "k1" => {
                            if l0.is_some() {
                                return Err(de::Error::duplicate_field("kx/k1"));
                            }
                            l0 = Some(map.next_value::<ConductivityLaw>()?);
                        }
                        "ky" | "k2" => {
                            if l1.is_some() {
                                return Err(de::Error::duplicate_field("ky/k2"));
                            }
                            l1 = Some(map.next_value::<ConductivityLaw>()?);
                        }
                        "kz" | "k3" => {
                            if l2.is_some() {
                                return Err(de::Error::duplicate_field("kz/k3"));
                            }
                            l2 = Some(map.next_value::<ConductivityLaw>()?);
                        }
                        "ortho_frame" => {
                            if ortho_frame.is_some() {
                                return Err(de::Error::duplicate_field("ortho_frame"));
                            }
                            ortho_frame = Some(map.next_value::<OrthoFrame>()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(
                                other,
                                &[
                                    "material",
                                    "law",
                                    "laws",
                                    "conductivity_ortho_law",
                                    "conductivity_ortho",
                                    "kx",
                                    "ky",
                                    "kz",
                                    "k1",
                                    "k2",
                                    "k3",
                                    "ortho_frame",
                                ],
                            ));
                        }
                    }
                }

                let material = material.ok_or_else(|| de::Error::missing_field("material"))?;
                let has_axis_fields = l0.is_some() || l1.is_some() || l2.is_some();
                let specified_forms =
                    usize::from(law.is_some()) + usize::from(static_k.is_some()) + usize::from(has_axis_fields);
                if specified_forms > 1 {
                    return Err(de::Error::custom(
                        "material_conductivity_ortho_laws entry may specify at most one of \
                         'law', 'conductivity_ortho', or per-axis 'k1'/'k2'/'k3' ('kx'/'ky'/'kz')",
                    ));
                }

                let resolved_law = if let Some(ortho_law) = law {
                    Some(ortho_law)
                } else if let Some(k) = static_k {
                    Some(OrthotropicConductivityLaw::new([
                        ConductivityLaw::Constant { k0: k.kx },
                        ConductivityLaw::Constant { k0: k.ky },
                        ConductivityLaw::Constant { k0: k.kz },
                    ]))
                } else if has_axis_fields {
                    let c0 = l0.ok_or_else(|| de::Error::missing_field("kx/k1"))?;
                    let c1 = l1.ok_or_else(|| de::Error::missing_field("ky/k2"))?;
                    let c2 = l2.ok_or_else(|| de::Error::missing_field("kz/k3"))?;
                    Some(OrthotropicConductivityLaw::new([c0, c1, c2]))
                } else {
                    None
                };

                Ok(MaterialOrthotropicConductivityLaw {
                    material,
                    law: resolved_law,
                    ortho_frame,
                })
            }
        }

        deserializer.deserialize_map(MatOrthoVisitor)
    }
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
    /// Optional 3-D orthotropic principal thermal conductivities `[k_1, k_2, k_3]` [W/(m*K)]
    /// (`conductivity_ortho = [k1, k2, k3]` or `[peri_thermal.conductivity_ortho]`).
    /// When `Some`, activates the 3-D directional orthotropic micro-conductivity
    /// kernel and local-principal-axis orthotropic surface correction in
    /// [`crate::ortho`] (requires `dim = 3`).
    #[serde(default)]
    pub conductivity_ortho: Option<OrthotropicConductivity>,
    /// Optional per-axis temperature-dependent orthotropic conductivity laws
    /// `[k_1(T), k_2(T), k_3(T)]` (`[[peri_thermal.conductivity_ortho_law]]` or
    /// `[peri_thermal.conductivity_ortho_law]` with `k1`/`k2`/`k3` or
    /// `kx`/`ky`/`kz` subtables).
    ///
    /// When `Some`, activates 3-D orthotropic heat conduction (requires
    /// `dim = 3`) and updates `PeriThermalAtom::conductivity_ortho` from each
    /// point's local temperature in `PreForce` before ghost synchronization.
    /// Takes precedence over static [`Self::conductivity_ortho`].
    #[serde(default)]
    pub conductivity_ortho_law: Option<OrthotropicConductivityLaw>,
    /// Optional uniform 3-D orthonormal material frame `(d1, d2)`
    /// (`[peri_thermal.ortho_frame]` with `d1 = [...]`, `d2 = [...]`) defining
    /// the local principal axes `(e1, e2, e3 = e1 x e2)` for orthotropic
    /// conduction. Defaults to [`OrthoFrame::IDENTITY`] (global `(x, y, z)`)
    /// when `None`. Per-point spatially varying frames can be prescribed after
    /// setup via [`set_thermal_point_frame`] or [`set_thermal_frame_field`].
    #[serde(default)]
    pub ortho_frame: Option<OrthoFrame>,
    /// Optional per-material 3-D orthotropic conductivity law and rotated
    /// material frame overrides
    /// (`[[peri_thermal.material_conductivity_ortho_laws]]`).
    ///
    /// Each entry names a material declared in `[[dev_soil_peri.materials]]`
    /// and may override [`Self::conductivity_ortho_law`] /
    /// [`Self::conductivity_ortho`] and/or [`Self::ortho_frame`] for points of
    /// that material type. When non-empty, activates 3-D orthotropic heat
    /// conduction (requires `dim = 3`). Materials not listed here fall back to
    /// [`Self::conductivity_ortho_law`], [`Self::conductivity_ortho`], or
    /// isotropic conductivity laws / defaults, and inherit
    /// [`Self::ortho_frame`] (or [`OrthoFrame::IDENTITY`]).
    #[serde(default)]
    pub material_conductivity_ortho_laws: Vec<MaterialOrthotropicConductivityLaw>,
    /// Optional temperature-dependent conductivity law `k(T)` (`[peri_thermal.conductivity_law]`).
    /// When `Some`, evaluated at every point's local temperature in `PreForce`
    /// before ghost synchronization (unless overridden for that point's material
    /// in [`Self::material_conductivity_laws`]). When `None` and no per-material
    /// override applies, per-point `conductivity` initialized from
    /// [`Self::conductivity`] (or set by user setup systems) is kept.
    #[serde(default)]
    pub conductivity_law: Option<ConductivityLaw>,
    /// Optional per-material temperature-dependent conductivity law overrides
    /// (`[[peri_thermal.material_conductivity_laws]]`).
    ///
    /// Each entry names a material declared in `[[dev_soil_peri.materials]]`
    /// and overrides [`Self::conductivity_law`] / [`Self::conductivity`] for
    /// points of that material type. Materials not listed here fall back to
    /// [`Self::conductivity_law`] (if `Some`) or preserve their initialized
    /// `conductivity` (when [`Self::conductivity_law`] is `None`).
    #[serde(default)]
    pub material_conductivity_laws: Vec<MaterialConductivityLaw>,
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
    /// Explicit thermal timestep override \[s\]; `None` follows the mechanics (see [`Self::step_dt`]).
    #[serde(default)]
    pub dt: Option<f64>,
    /// Volumetric fixed-temperature boundary layers (`[[peri_thermal.fixed_layers]]`).
    #[serde(default)]
    pub fixed_layers: Vec<FixedLayer>,
    /// Radial/cylindrical volumetric fixed-temperature boundary layers
    /// (`[[peri_thermal.radial_fixed_layers]]`).
    #[serde(default)]
    pub radial_fixed_layers: Vec<RadialFixedLayer>,
    /// Volumetric inward heat-flux boundary layers (`[[peri_thermal.flux_layers]]`).
    #[serde(default)]
    pub flux_layers: Vec<FluxLayer>,
    /// Volumetric Newton-cooling (Robin) convective boundary layers
    /// (`[[peri_thermal.convective_layers]]`).
    #[serde(default)]
    pub convective_layers: Vec<ConvectiveLayer>,
    /// Whether broken mechanical bonds (`bond_type != BOND_INTACT`) continue to
    /// conduct heat (default `false`: broken bonds are adiabatic).
    ///
    /// Set `true` for decoupled heat conduction on the intact reference domain
    /// (e.g., water-quench thermal shock where quenching fluid wets open cracks
    /// rather than forming adiabatic vacuum barriers, matching Jiang et al. 2012
    /// and Bourdin et al. 2014).
    #[serde(default)]
    pub conduct_across_broken_bonds: bool,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            dim: default_dim(),
            conductivity: default_conductivity(),
            conductivity_ortho: None,
            conductivity_ortho_law: None,
            ortho_frame: None,
            material_conductivity_ortho_laws: Vec::new(),
            conductivity_law: None,
            material_conductivity_laws: Vec::new(),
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
            radial_fixed_layers: Vec::new(),
            flux_layers: Vec::new(),
            convective_layers: Vec::new(),
            conduct_across_broken_bonds: false,
        }
    }
}

impl ThermalConfig {
    /// Returns `true` if any planar (`fixed_layers`) or cylindrical
    /// (`radial_fixed_layers`) fixed-temperature boundary collar is configured.
    #[inline]
    pub fn has_fixed_layers(&self) -> bool {
        !self.fixed_layers.is_empty() || !self.radial_fixed_layers.is_empty()
    }

    /// Returns `true` if 3-D orthotropic heat conduction is enabled (via
    /// static [`Self::conductivity_ortho`], global per-axis temperature-dependent
    /// [`Self::conductivity_ortho_law`], or per-material
    /// [`Self::material_conductivity_ortho_laws`]).
    #[inline]
    pub fn is_orthotropic(&self) -> bool {
        self.conductivity_ortho.is_some()
            || self.conductivity_ortho_law.is_some()
            || !self.material_conductivity_ortho_laws.is_empty()
    }

    /// Returns the active [`OrthotropicConductivityLaw`] for material
    /// `material_name`, preferring any matching entry with `law: Some(..)` in
    /// [`Self::material_conductivity_ortho_laws`] before falling back to
    /// [`Self::conductivity_ortho_law`].
    #[inline]
    pub fn conductivity_ortho_law_for_material(
        &self,
        material_name: &str,
    ) -> Option<&OrthotropicConductivityLaw> {
        if let Some(entry) = self
            .material_conductivity_ortho_laws
            .iter()
            .find(|e| e.material == material_name)
        {
            if let Some(ref law) = entry.law {
                return Some(law);
            }
        }
        self.conductivity_ortho_law.as_ref()
    }

    /// Returns the active [`OrthoFrame`] for material `material_name`,
    /// preferring any matching entry with `ortho_frame: Some(..)` in
    /// [`Self::material_conductivity_ortho_laws`] before falling back to
    /// [`Self::ortho_frame`] or [`OrthoFrame::IDENTITY`].
    #[inline]
    pub fn ortho_frame_for_material(&self, material_name: &str) -> OrthoFrame {
        if let Some(entry) = self
            .material_conductivity_ortho_laws
            .iter()
            .find(|e| e.material == material_name)
        {
            if let Some(frame) = entry.ortho_frame {
                return frame;
            }
        }
        self.ortho_frame.unwrap_or(OrthoFrame::IDENTITY)
    }

    /// Evaluates principal 3-D orthotropic conductivities `[k_1(t), k_2(t), k_3(t)]`
    /// [W/(m*K)] for material `material_name`, preferring
    /// [`Self::conductivity_ortho_law_for_material`], then static
    /// [`Self::conductivity_ortho`], then isotropic
    /// [`Self::conductivity_at_for_material`].
    #[inline]
    pub fn conductivity_ortho_at_for_material(&self, material_name: &str, t: f64) -> [f64; 3] {
        if let Some(law) = self.conductivity_ortho_law_for_material(material_name) {
            law.eval(t)
        } else if let Some(k_ortho) = self.conductivity_ortho {
            k_ortho.validate();
            k_ortho.as_array()
        } else {
            let k = self.conductivity_at_for_material(material_name, t);
            let arr = [k, k, k];
            validate_ortho_k(arr);
            arr
        }
    }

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

    /// Returns the active [`ConductivityLaw`] for material `material_name`,
    /// preferring any matching entry in [`Self::material_conductivity_laws`]
    /// before falling back to [`Self::conductivity_law`].
    #[inline]
    pub fn conductivity_law_for_material(&self, material_name: &str) -> Option<&ConductivityLaw> {
        if let Some(entry) = self
            .material_conductivity_laws
            .iter()
            .find(|e| e.material == material_name)
        {
            Some(&entry.law)
        } else {
            self.conductivity_law.as_ref()
        }
    }

    /// Evaluates thermal conductivity `k(t)` [W/(m*K)] for material
    /// `material_name`, using [`Self::conductivity_law_for_material`] when
    /// configured or falling back to [`Self::conductivity`].
    #[inline]
    pub fn conductivity_at_for_material(&self, material_name: &str, t: f64) -> f64 {
        if let Some(law) = self.conductivity_law_for_material(material_name) {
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

    /// First-stage thermal timestep \[s\]; use [`Self::active_dt_in_stage`] in multi-stage runs.
    #[inline]
    pub fn active_dt(&self, atoms: &Atom, run_config: &RunConfig) -> f64 {
        self.active_dt_in_stage(atoms, run_config, 0)
    }

    /// Configured thermal timestep \[s\] of stage `stage`: `self.dt`, else its `dt`, else `atoms.dt`.
    #[inline]
    pub fn active_dt_in_stage(&self, atoms: &Atom, run_config: &RunConfig, stage: usize) -> f64 {
        self.dt.unwrap_or_else(|| {
            let stage_dt = run_config.current_stage(stage).dt;
            if stage_dt > 0.0 {
                stage_dt
            } else {
                atoms.dt
            }
        })
    }

    /// Timestep \[s\] heat advances by: `self.dt`, else the step's drift `dt`, else the stage's.
    #[inline]
    pub fn step_dt(
        &self,
        step: Option<&StepTimestep>,
        atoms: &Atom,
        run_config: &RunConfig,
        stage: usize,
    ) -> f64 {
        match (self.dt, step) {
            (None, Some(step)) => step.0,
            _ => self.active_dt_in_stage(atoms, run_config, stage),
        }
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
            "soil_peri_thermal volumetric heat capacity must be positive and finite, got {rc}"
        );
        rc
    }
}

// ── Per-point data ────────────────────────────────────────────────────────────

/// Per-point thermal data registered as a SOIL [`AtomData`](soil_core::AtomData) column.
///
/// Forwarded columns are synchronized to ghost rows by
/// [`thermal_ghost_sync`] before each heat-rate evaluation so cross-rank bonds
/// see up-to-date partner temperatures, conductivities, and surface correction
/// factors.
#[derive(Clone)]
pub struct PeriThermalAtom {
    /// Point temperature `T` \[K\].
    pub temperature: Vec<f64>,
    /// Point thermal conductivity `k` [W/(m*K)].
    pub conductivity: Vec<f64>,
    /// Per-point principal 3-D orthotropic thermal conductivities `[k_1, k_2, k_3]`
    /// [W/(m*K)], forwarded to ghost rows for cross-rank orthotropic bonds.
    pub conductivity_ortho: Vec<[f64; 3]>,
    /// Per-point first orthonormal principal material axis `e1` (normalized `d1`),
    /// forwarded to ghost rows for rotated-frame orthotropic bonds.
    pub ortho_frame_d1: Vec<[f64; 3]>,
    /// Per-point second orthonormal principal material axis `e2` (Gram-Schmidt
    /// orthogonalized `d2`), forwarded to ghost rows for rotated-frame
    /// orthotropic bonds.
    pub ortho_frame_d2: Vec<[f64; 3]>,
    /// Point volumetric heat capacity `rho * c` [J/(m^3*K)].
    pub heat_capacity: Vec<f64>,
    /// Volumetric heat source `q` [W/m^3].
    pub heat_source: Vec<f64>,
    /// Volumetric conductive heat rate density `q_dot` [W/m^3] evaluated at
    /// the current step.
    pub heat_rate: Vec<f64>,
    /// Axis-wise surface correction factors `[f_x, f_y, f_z]`, zero until the family is built.
    pub surface_correction: Vec<[f64; 3]>,
    /// Off-diagonal local-frame surface correction factors `[f_12, f_13, f_23]`.
    pub surface_correction_shear: Vec<[f64; 3]>,
    /// Per-point prescribed isotropic eigenstrain (negative for shrinkage,
    /// positive for swelling; dimensionless).
    pub eigenstrain: Vec<f64>,
    /// Per-point inelastic dilatation `theta_inel` computed for ordinary
    /// state-based thermo-mechanical coupling.
    pub inelastic_theta: Vec<f64>,
    /// Rule the surface correction was computed with ([`correction_rule`]), zero if unrecorded.
    pub correction_rule: Vec<f64>,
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
            ortho_frame_d1: Vec::new(),
            ortho_frame_d2: Vec::new(),
            heat_capacity: Vec::new(),
            heat_source: Vec::new(),
            heat_rate: Vec::new(),
            surface_correction: Vec::new(),
            surface_correction_shear: Vec::new(),
            eigenstrain: Vec::new(),
            inelastic_theta: Vec::new(),
            correction_rule: Vec::new(),
        }
    }

    /// Returns the orthonormal [`OrthoFrame`] at point `i` constructed from
    /// `(self.ortho_frame_d1[i], self.ortho_frame_d2[i])`.
    #[inline]
    pub fn ortho_frame(&self, i: usize) -> OrthoFrame {
        OrthoFrame::from_axes(self.ortho_frame_d1[i], self.ortho_frame_d2[i])
    }

    /// Sets the orthonormal material frame at point `i` from `(d1, d2)`,
    /// storing the orthonormalized `(e1, e2)` axes.
    #[inline]
    pub fn set_ortho_frame(&mut self, i: usize, d1: [f64; 3], d2: [f64; 3]) {
        let frame = OrthoFrame::from_axes(d1, d2);
        self.ortho_frame_d1[i] = frame.e1;
        self.ortho_frame_d2[i] = frame.e2;
    }

    /// Returns the 6-component symmetric local-frame surface correction tensor
    /// `[f_11, f_22, f_33, f_12, f_13, f_23]` at point `i`.
    #[inline]
    pub fn surface_correction_tensor(&self, i: usize) -> [f64; 6] {
        let d = self.surface_correction[i];
        let s = self.surface_correction_shear[i];
        [d[0], d[1], d[2], s[0], s[1], s[2]]
    }
}

/// Prescribes an orthonormal material frame `(d1, d2)` at local point `i` on
/// [`PeriThermalAtom::ortho_frame_d1`] and [`PeriThermalAtom::ortho_frame_d2`].
pub fn set_thermal_point_frame(
    th: &mut PeriThermalAtom,
    i: usize,
    d1: [f64; 3],
    d2: [f64; 3],
) {
    th.set_ortho_frame(i, d1, d2);
}

/// Prescribes a spatially varying per-point orthonormal material frame field
/// `(d1(X), d2(X))` over all local points using `PeriAtom::ref_pos`.
pub fn set_thermal_frame_field<F>(
    atoms: &Atom,
    pd: &PeriAtom,
    th: &mut PeriThermalAtom,
    mut field: F,
) where
    F: FnMut([f64; 3]) -> ([f64; 3], [f64; 3]),
{
    let nlocal = atoms.nlocal() as usize;
    for (i, &rp) in pd.ref_pos[..nlocal].iter().enumerate() {
        let (d1, d2) = field(rp);
        th.set_ortho_frame(i, d1, d2);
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
    /// Timestep \[s\] of the current temperature update, set by [`thermal_select_timestep`].
    pub step_dt: f64,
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
    /// Resolved per-material conductivity laws indexed by `atom_type`
    /// (matching [`PeriMaterialTable::materials`]). Entry `t` is `Some(law)`
    /// when material `t` has an explicit override in
    /// [`ThermalConfig::material_conductivity_laws`] or when
    /// [`ThermalConfig::conductivity_law`] is `Some`; `None` otherwise.
    pub resolved_conductivity_laws: Vec<Option<ConductivityLaw>>,
    /// Whether [`Self::resolved_conductivity_laws`] has been populated from
    /// [`ThermalConfig`] and [`PeriMaterialTable`].
    pub conductivity_laws_resolved: bool,
    /// Whether any material (or the global fallback) has an active
    /// [`ConductivityLaw`].
    pub has_any_conductivity_law: bool,
    /// Resolved per-material 3-D orthotropic conductivity laws indexed by
    /// `atom_type` (matching [`PeriMaterialTable::materials`]). Entry `t` is
    /// `Some(law)` when material `t` has an explicit law override in
    /// [`ThermalConfig::material_conductivity_ortho_laws`] or when
    /// [`ThermalConfig::conductivity_ortho_law`] is `Some`; `None` otherwise.
    pub resolved_ortho_conductivity_laws: Vec<Option<OrthotropicConductivityLaw>>,
    /// Resolved per-material 3-D orthonormal material frames indexed by
    /// `atom_type` (matching [`PeriMaterialTable::materials`]).
    pub resolved_ortho_frames: Vec<OrthoFrame>,
    /// Whether [`Self::resolved_ortho_conductivity_laws`] and
    /// [`Self::resolved_ortho_frames`] have been populated from
    /// [`ThermalConfig`] and [`PeriMaterialTable`].
    pub ortho_conductivity_laws_resolved: bool,
    /// Whether any material (or the global fallback) has an active
    /// [`OrthotropicConductivityLaw`].
    pub has_any_ortho_conductivity_law: bool,
}

// ── Tag lookup ────────────────────────────────────────────────────────────────

/// Direct-address `tag -> row index` table over local and ghost rows.
///
/// Matches the SoA-friendly lookup design used in `soil_peri_state`: peridynamic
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
/// Uses [`micro_conductivity`], [`harmonic_conductivity`], [`pair_rate`], the
/// family's partial-volume weights ([`PeriMaterialTable::pair_fraction`]), and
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

    if cfg.is_orthotropic() {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "soil_peri_thermal orthotropic conduction requires dim = 3"
        );
        for i in 0..nlocal {
            let t_i = th.temperature[i];
            let k_i = th.conductivity_ortho[i];
            let frame_i = th.ortho_frame(i);
            let f_i = th.surface_correction_tensor(i);
            let pos_i = pd.ref_pos[i];
            let vol_i = pd.volume[i];

            let mut q_dot = 0.0f64;
            for bond in &bond_store.bonds[i] {
                if !cfg.conduct_across_broken_bonds && bond.bond_type != BOND_INTACT {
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
                let frame_j = th.ortho_frame(j);
                let mut kappa_eff = ortho_pair_micro_conductivity_in_frame(
                    k_i,
                    &frame_i,
                    th.conductivity_ortho[j],
                    &frame_j,
                    delta,
                    xi,
                );
                if cfg.surface_correction {
                    kappa_eff *= ortho_bond_correction_in_frame(
                        f_i,
                        &frame_i,
                        th.surface_correction_tensor(j),
                        &frame_j,
                        xi,
                    );
                }
                let t_j = th.temperature[j];
                let vol_j = pd.volume[j] * table.pair_fraction(r0, vol_i, pd.volume[j]);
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
        let vol_i = pd.volume[i];

        let mut q_dot = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if !cfg.conduct_across_broken_bonds && bond.bond_type != BOND_INTACT {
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
            let vol_j = pd.volume[j] * table.pair_fraction(r0, vol_i, pd.volume[j]);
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
    if cfg.has_fixed_layers() {
        let total = atoms.len().min(pd.ref_pos.len());
        state.fixed_layer_table = FixedLayerTable::build_all_with_ghosts(
            &cfg.fixed_layers,
            &cfg.radial_fixed_layers,
            &pd.ref_pos[..total],
            nlocal,
        );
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
    integrate_temperature_with_table_and_convection(
        th,
        pd,
        nlocal,
        dt,
        fixed_table,
        flux_layers,
        &[],
    );
}

/// Applies one explicit forward-Euler temperature step over `0..nlocal`,
/// adding volumetric heat sources from [`FluxLayer`] and [`ConvectiveLayer`]
/// boundaries and enforcing precomputed [`FixedLayerTable`] boundary
/// conditions in a single allocation-free SoA pass.
pub fn integrate_temperature_with_table_and_convection(
    th: &mut PeriThermalAtom,
    pd: &PeriAtom,
    nlocal: usize,
    dt: f64,
    fixed_table: &FixedLayerTable,
    flux_layers: &[FluxLayer],
    convective_layers: &[ConvectiveLayer],
) {
    assert!(
        dt >= 0.0 && dt.is_finite(),
        "thermal timestep dt must be non-negative and finite, got {dt}"
    );
    for i in 0..nlocal {
        let rc = th.heat_capacity[i];
        if rc > 0.0 {
            let pos_i = pd.ref_pos[i];
            let t_i = th.temperature[i];
            let mut q_bc = 0.0f64;
            for layer in flux_layers {
                if layer.contains(pos_i) {
                    q_bc += layer.volumetric_source();
                }
            }
            for layer in convective_layers {
                let w = layer.weight(pos_i);
                if w > 0.0 {
                    q_bc += w * layer.volumetric_source(t_i);
                }
            }
            th.temperature[i] = t_i + dt * (th.heat_rate[i] + th.heat_source[i] + q_bc) / rc;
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
    let use_ortho = cfg.is_orthotropic();
    if use_ortho {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "soil_peri_thermal orthotropic conduction requires dim = 3"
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
        let frame_i = if use_ortho {
            th.ortho_frame(i)
        } else {
            OrthoFrame::IDENTITY
        };
        let f_i = th.surface_correction[i];
        let f_i_tensor = if use_ortho {
            th.surface_correction_tensor(i)
        } else {
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        };
        let pos_i = pd.ref_pos[i];

        scratch.clear();
        for bond in &bond_store.bonds[i] {
            if (!cfg.conduct_across_broken_bonds && bond.bond_type != BOND_INTACT)
                || bond.r0 <= 0.0
            {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let kappa_eff = if use_ortho {
                let pos_j = pd.ref_pos[j];
                let xi = bond_displacement(pos_i, pos_j, pflags, box_size);
                let frame_j = th.ortho_frame(j);
                let mut k_eff = ortho_pair_micro_conductivity_in_frame(
                    k_i_ortho,
                    &frame_i,
                    th.conductivity_ortho[j],
                    &frame_j,
                    delta,
                    xi,
                );
                if cfg.surface_correction {
                    k_eff *= ortho_bond_correction_in_frame(
                        f_i_tensor,
                        &frame_i,
                        th.surface_correction_tensor(j),
                        &frame_j,
                        xi,
                    );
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
            let vol_j = pd.volume[j] * table.pair_fraction(bond.r0, pd.volume[i], pd.volume[j]);
            scratch.push((kappa_eff, bond.r0, vol_j));
        }
        let mut conv_rate = 0.0f64;
        for layer in &cfg.convective_layers {
            let w = layer.weight(pos_i);
            if w > 0.0 {
                conv_rate += w * layer.volumetric_rate_coeff();
            }
        }
        let dt_bond = stable_dt(rc, &scratch);
        let denom_i = if dt_bond.is_finite() {
            rc / dt_bond + conv_rate
        } else {
            conv_rate
        };
        let dt_i = if denom_i > 0.0 {
            rc / denom_i
        } else {
            f64::INFINITY
        };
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

/// Resolves per-material [`ConductivityLaw`] overrides from `cfg` against
/// `table`, returning a `Vec<Option<ConductivityLaw>>` indexed by `atom_type`.
///
/// Materials listed in [`ThermalConfig::material_conductivity_laws`] receive
/// their override law; all other materials in `table.materials` inherit
/// [`ThermalConfig::conductivity_law`] (which may be `None`).
///
/// # Panics
///
/// Panics if [`ThermalConfig::material_conductivity_laws`] contains a duplicate
/// material name or references a material name absent from `table.materials`.
pub fn resolve_material_conductivity_laws(
    cfg: &ThermalConfig,
    table: &PeriMaterialTable,
) -> Vec<Option<ConductivityLaw>> {
    let mut laws = vec![cfg.conductivity_law.clone(); table.materials.len()];
    let mut seen: HashSet<&str> = HashSet::with_capacity(cfg.material_conductivity_laws.len());
    for entry in &cfg.material_conductivity_laws {
        assert!(
            seen.insert(entry.material.as_str()),
            "peri_thermal.material_conductivity_laws: duplicate entry for material '{}'",
            entry.material
        );
        let idx = table.index_of(&entry.material).unwrap_or_else(|| {
            panic!(
                "peri_thermal.material_conductivity_laws references unknown material '{}'",
                entry.material
            )
        });
        laws[idx] = Some(entry.law.clone());
    }
    laws
}

/// Updates per-point thermal conductivity `conductivities[0..nlocal]` in place
/// from `temperatures[0..nlocal]` using per-material conductivity laws indexed
/// by `atom_types[i]`, falling back to `fallback` when `atom_types[i]` is out
/// of range of `laws`.
///
/// Points whose resolved material entry is `None` are left untouched,
/// preserving manually initialized heterogeneous conductivities.
///
/// Uses a flat, allocation-free SoA loop suitable for future GPU porting.
pub fn update_conductivity_from_temperature_by_type(
    atom_types: &[u32],
    temperatures: &[f64],
    conductivities: &mut [f64],
    nlocal: usize,
    laws: &[Option<ConductivityLaw>],
    fallback: Option<&ConductivityLaw>,
) {
    assert!(
        atom_types.len() >= nlocal
            && temperatures.len() >= nlocal
            && conductivities.len() >= nlocal,
        "slice lengths ({}, {}, {}) must be >= nlocal ({nlocal})",
        atom_types.len(),
        temperatures.len(),
        conductivities.len()
    );
    for i in 0..nlocal {
        let mat_idx = atom_types[i] as usize;
        let law_opt = if mat_idx < laws.len() {
            laws[mat_idx].as_ref()
        } else {
            fallback
        };
        if let Some(law) = law_opt {
            conductivities[i] = law.eval(temperatures[i]);
        }
    }
}

/// Resolves per-material [`OrthotropicConductivityLaw`] overrides from `cfg`
/// against `table`, returning a `Vec<Option<OrthotropicConductivityLaw>>`
/// indexed by `atom_type`.
///
/// Materials listed in [`ThermalConfig::material_conductivity_ortho_laws`] with
/// `law: Some(..)` receive their override law; all other materials in
/// `table.materials` (including frame-only entries with `law: None`) inherit
/// [`ThermalConfig::conductivity_ortho_law`] (which may be `None`).
///
/// # Panics
///
/// Panics if [`ThermalConfig::material_conductivity_ortho_laws`] contains a
/// duplicate material name or references a material name absent from
/// `table.materials`.
pub fn resolve_material_ortho_conductivity_laws(
    cfg: &ThermalConfig,
    table: &PeriMaterialTable,
) -> Vec<Option<OrthotropicConductivityLaw>> {
    let mut laws = vec![cfg.conductivity_ortho_law.clone(); table.materials.len()];
    let mut seen: HashSet<&str> =
        HashSet::with_capacity(cfg.material_conductivity_ortho_laws.len());
    for entry in &cfg.material_conductivity_ortho_laws {
        assert!(
            seen.insert(entry.material.as_str()),
            "peri_thermal.material_conductivity_ortho_laws: duplicate entry for material '{}'",
            entry.material
        );
        let idx = table.index_of(&entry.material).unwrap_or_else(|| {
            panic!(
                "peri_thermal.material_conductivity_ortho_laws references unknown material '{}'",
                entry.material
            )
        });
        if let Some(ref law) = entry.law {
            laws[idx] = Some(law.clone());
        }
    }
    laws
}

/// Resolves per-material [`OrthoFrame`] overrides from `cfg` against `table`,
/// returning a `Vec<OrthoFrame>` indexed by `atom_type`.
///
/// Materials listed in [`ThermalConfig::material_conductivity_ortho_laws`] with
/// `ortho_frame: Some(..)` receive their override frame; all other materials in
/// `table.materials` inherit [`ThermalConfig::ortho_frame`] (or
/// [`OrthoFrame::IDENTITY`]).
///
/// # Panics
///
/// Panics if [`ThermalConfig::material_conductivity_ortho_laws`] contains a
/// duplicate material name or references a material name absent from
/// `table.materials`.
pub fn resolve_material_ortho_frames(
    cfg: &ThermalConfig,
    table: &PeriMaterialTable,
) -> Vec<OrthoFrame> {
    let default_frame = cfg.ortho_frame.unwrap_or(OrthoFrame::IDENTITY);
    let mut frames = vec![default_frame; table.materials.len()];
    let mut seen: HashSet<&str> =
        HashSet::with_capacity(cfg.material_conductivity_ortho_laws.len());
    for entry in &cfg.material_conductivity_ortho_laws {
        assert!(
            seen.insert(entry.material.as_str()),
            "peri_thermal.material_conductivity_ortho_laws: duplicate entry for material '{}'",
            entry.material
        );
        let idx = table.index_of(&entry.material).unwrap_or_else(|| {
            panic!(
                "peri_thermal.material_conductivity_ortho_laws references unknown material '{}'",
                entry.material
            )
        });
        if let Some(frame) = entry.ortho_frame {
            frames[idx] = frame;
        }
    }
    frames
}

/// Lazily resolves both isotropic and orthotropic per-material conductivity
/// tables into `state`.
fn ensure_conductivity_laws_resolved(
    cfg: &ThermalConfig,
    table: &PeriMaterialTable,
    state: &mut PeriThermalState,
) {
    if !state.conductivity_laws_resolved {
        let resolved_laws = resolve_material_conductivity_laws(cfg, table);
        state.has_any_conductivity_law =
            cfg.conductivity_law.is_some() || resolved_laws.iter().any(Option::is_some);
        state.resolved_conductivity_laws = resolved_laws;
        state.conductivity_laws_resolved = true;
    }
    if !state.ortho_conductivity_laws_resolved {
        let resolved_ortho_laws = resolve_material_ortho_conductivity_laws(cfg, table);
        let resolved_ortho_frames = resolve_material_ortho_frames(cfg, table);
        state.has_any_ortho_conductivity_law =
            cfg.conductivity_ortho_law.is_some() || resolved_ortho_laws.iter().any(Option::is_some);
        state.resolved_ortho_conductivity_laws = resolved_ortho_laws;
        state.resolved_ortho_frames = resolved_ortho_frames;
        state.ortho_conductivity_laws_resolved = true;
    }
}

/// Refreshes per-point `conductivity_ortho` (and mean scalar `conductivity`)
/// from `th.temperature[0..nlocal]` in orthotropic mode using resolved
/// per-material orthotropic laws (with optional isotropic per-material fallback
/// for materials without an orthotropic law when static
/// `cfg.conductivity_ortho` is `None`).
fn refresh_ortho_conductivities_from_temperature(
    atom_types: &[u32],
    th: &mut PeriThermalAtom,
    nlocal: usize,
    cfg: &ThermalConfig,
    state: &PeriThermalState,
) {
    if state.has_any_ortho_conductivity_law {
        update_ortho_conductivity_from_temperature_by_type(
            atom_types,
            &th.temperature,
            &mut th.conductivity_ortho,
            nlocal,
            &state.resolved_ortho_conductivity_laws,
            cfg.conductivity_ortho_law.as_ref(),
        );
    }
    let use_iso_fallback = state.has_any_conductivity_law && cfg.conductivity_ortho.is_none();
    if use_iso_fallback {
        let ortho_laws = &state.resolved_ortho_conductivity_laws;
        let iso_laws = &state.resolved_conductivity_laws;
        for (i, &atype) in atom_types.iter().enumerate().take(nlocal) {
            let mat_idx = atype as usize;
            let has_ortho_law = if mat_idx < ortho_laws.len() {
                ortho_laws[mat_idx].is_some()
            } else {
                cfg.conductivity_ortho_law.is_some()
            };
            if has_ortho_law {
                continue;
            }
            let iso_law = if mat_idx < iso_laws.len() {
                iso_laws[mat_idx].as_ref()
            } else {
                cfg.conductivity_law.as_ref()
            };
            if let Some(law) = iso_law {
                let k = law.eval(th.temperature[i]);
                let arr = [k, k, k];
                validate_ortho_k(arr);
                th.conductivity_ortho[i] = arr;
            }
        }
    }
    if state.has_any_ortho_conductivity_law || use_iso_fallback {
        for i in 0..nlocal {
            let k = th.conductivity_ortho[i];
            th.conductivity[i] = (k[0] + k[1] + k[2]) / 3.0;
        }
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
/// `Q_pd(cut) = sum_{x_i < cut} sum_{j in H_i, x_j > cut} V_i * w_ij * V_j * kappa_eff(i, j) * (T_i - T_j) / r0`,
/// with `w_ij` the family's partial-volume weight ([`PeriMaterialTable::pair_fraction`]).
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
    let use_ortho = cfg.is_orthotropic();
    if use_ortho {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "soil_peri_thermal orthotropic conduction requires dim = 3"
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
        let frame_i = if use_ortho {
            th.ortho_frame(i)
        } else {
            OrthoFrame::IDENTITY
        };
        let f_i = th.surface_correction[i];
        let f_i_tensor = if use_ortho {
            th.surface_correction_tensor(i)
        } else {
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        };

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
                let frame_j = th.ortho_frame(j);
                let mut k_eff = ortho_pair_micro_conductivity_in_frame(
                    k_i_ortho,
                    &frame_i,
                    th.conductivity_ortho[j],
                    &frame_j,
                    delta,
                    xi,
                );
                if cfg.surface_correction {
                    k_eff *= ortho_bond_correction_in_frame(
                        f_i_tensor,
                        &frame_i,
                        th.surface_correction_tensor(j),
                        &frame_j,
                        xi,
                    );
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
            let vol_j = pd.volume[j] * table.pair_fraction(bond.r0, vol_i, pd.volume[j]);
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
    if cfg.is_orthotropic() {
        assert_eq!(
            cfg.dim,
            Dim::Three,
            "soil_peri_thermal orthotropic conduction requires dim = 3"
        );
    }
    if let Some(k_ortho) = cfg.conductivity_ortho {
        k_ortho.validate();
    }
    let default_frame = cfg.ortho_frame.unwrap_or(OrthoFrame::IDENTITY);
    state.conductivity_laws_resolved = false;
    state.ortho_conductivity_laws_resolved = false;
    ensure_conductivity_laws_resolved(&cfg, &table, &mut state);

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
        let frame = state
            .resolved_ortho_frames
            .get(mat_idx)
            .copied()
            .unwrap_or(default_frame);
        th.temperature[i] = cfg.initial_temperature;
        th.ortho_frame_d1[i] = frame.e1;
        th.ortho_frame_d2[i] = frame.e2;
        if cfg.is_orthotropic() {
            let ortho_law = if mat_idx < state.resolved_ortho_conductivity_laws.len() {
                state.resolved_ortho_conductivity_laws[mat_idx].as_ref()
            } else {
                cfg.conductivity_ortho_law.as_ref()
            };
            if let Some(law) = ortho_law {
                let k_arr = law.eval(cfg.initial_temperature);
                th.conductivity[i] = (k_arr[0] + k_arr[1] + k_arr[2]) / 3.0;
                th.conductivity_ortho[i] = k_arr;
            } else if let Some(k_ortho) = cfg.conductivity_ortho {
                th.conductivity[i] = k_ortho.mean();
                th.conductivity_ortho[i] = k_ortho.as_array();
            } else {
                let k0 = match state
                    .resolved_conductivity_laws
                    .get(mat_idx)
                    .and_then(|opt| opt.as_ref())
                {
                    Some(law) => law.eval(cfg.initial_temperature),
                    None => cfg.conductivity_at(cfg.initial_temperature),
                };
                let k_arr = [k0, k0, k0];
                validate_ortho_k(k_arr);
                th.conductivity[i] = k0;
                th.conductivity_ortho[i] = k_arr;
            }
        } else {
            let k0 = match state
                .resolved_conductivity_laws
                .get(mat_idx)
                .and_then(|opt| opt.as_ref())
            {
                Some(law) => law.eval(cfg.initial_temperature),
                None => cfg.conductivity_at(cfg.initial_temperature),
            };
            th.conductivity[i] = k0;
            th.conductivity_ortho[i] = [k0, k0, k0];
        }
        th.heat_capacity[i] = cfg.volumetric_heat_capacity(density);
        th.heat_source[i] = 0.0;
        th.heat_rate[i] = 0.0;
        th.surface_correction[i] = [0.0; 3];
        th.surface_correction_shear[i] = [0.0; 3];
        th.correction_rule[i] = 0.0;
        th.eigenstrain[i] = cfg.eigenstrain;
        th.inelastic_theta[i] = 0.0;
    }

    if cfg.has_fixed_layers() {
        state.fixed_layer_table = FixedLayerTable::build_all_with_ghosts(
            &cfg.fixed_layers,
            &cfg.radial_fixed_layers,
            &pd.ref_pos[..nlocal],
            nlocal,
        );
        state.any_rank_has_ghost_mirror = false;
        state.fixed_layer_table_ready = true;
        state.fixed_layer_table.apply(&mut th.temperature[..nlocal]);
    } else {
        state.fixed_layer_table = FixedLayerTable::new();
        state.any_rank_has_ghost_mirror = false;
        state.fixed_layer_table_ready = true;
    }
    if cfg.is_orthotropic() {
        let th_mut: &mut PeriThermalAtom = &mut th;
        refresh_ortho_conductivities_from_temperature(
            &atoms.atom_type,
            th_mut,
            nlocal,
            &cfg,
            &state,
        );
    } else if state.has_any_conductivity_law {
        let th_mut: &mut PeriThermalAtom = &mut th;
        update_conductivity_from_temperature_by_type(
            &atoms.atom_type,
            &th_mut.temperature,
            &mut th_mut.conductivity,
            nlocal,
            &state.resolved_conductivity_laws,
            cfg.conductivity_law.as_ref(),
        );
    }
}

/// Update system (`PreForce`, before [`thermal_ghost_sync`]): evaluates any
/// configured temperature-dependent [`ConductivityLaw`] or
/// [`OrthotropicConductivityLaw`] (global or per-material override) and invokes
/// any registered [`EigenstrainHook`] callback on local points.
pub fn thermal_update_properties(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    hook: Res<EigenstrainHook>,
    mut state: ResMut<PeriThermalState>,
) {
    ensure_conductivity_laws_resolved(&cfg, &table, &mut state);
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("thermal_update_properties");
    let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_update_properties");

    if cfg.is_orthotropic() {
        let th_mut: &mut PeriThermalAtom = &mut th;
        refresh_ortho_conductivities_from_temperature(
            &atoms.atom_type,
            th_mut,
            nlocal,
            &cfg,
            &state,
        );
    } else if state.has_any_conductivity_law {
        let th_mut: &mut PeriThermalAtom = &mut th;
        update_conductivity_from_temperature_by_type(
            &atoms.atom_type,
            &th_mut.temperature,
            &mut th_mut.conductivity,
            nlocal,
            &state.resolved_conductivity_laws,
            cfg.conductivity_law.as_ref(),
        );
    }
    if let Some(cb) = &hook.callback {
        for i in 0..nlocal {
            th.eigenstrain[i] = cb(i, pd.ref_pos[i], th.temperature[i]);
        }
    }
}

/// Factors of a point whose conduction is not corrected.
const NO_CORRECTION: ([f64; 3], [f64; 3]) = ([1.0; 3], [0.0; 3]);

/// Largest relative difference at which a stored factor still counts as the recomputed one.
const SAME_CORRECTION: f64 = 1.0e-6;

/// Code of the quadrature rule and correction setting behind stored surface-correction factors.
pub fn correction_rule(
    surface_correction: bool,
    partial_volume: soil_peri_bond::PartialVolumeScheme,
) -> f64 {
    let weighted = partial_volume != soil_peri_bond::PartialVolumeScheme::None;
    1.0 + f64::from(u8::from(weighted)) + 2.0 * f64::from(u8::from(surface_correction))
}

/// Axis-wise and shear correction factors of point `i` for the weighted family `geom`.
fn point_correction(
    cfg: &ThermalConfig,
    th: &PeriThermalAtom,
    i: usize,
    delta: f64,
    geom: &[([f64; 3], f64)],
) -> ([f64; 3], [f64; 3]) {
    if !cfg.is_orthotropic() {
        let kappa_unit = micro_conductivity(1.0, delta, cfg.dim);
        return (correction_factors(1.0, kappa_unit, geom), [0.0; 3]);
    }
    assert_eq!(
        cfg.dim,
        Dim::Three,
        "soil_peri_thermal orthotropic conduction requires dim = 3"
    );
    let frame = th.ortho_frame(i);
    let f = ortho_correction_factors_in_frame(th.conductivity_ortho[i], &frame, delta, geom);
    ([f[0], f[1], f[2]], [f[3], f[4], f[5]])
}

/// Gives points inside fixed-temperature collars the correction of the interior bulk.
struct CollarCorrection {
    active: bool,
    in_layer: Vec<bool>,
    family_volume: Vec<f64>,
}

impl CollarCorrection {
    fn new(cfg: &ThermalConfig, pd: &PeriAtom, nlocal: usize) -> Self {
        let active = cfg.surface_correction && cfg.has_fixed_layers();
        let rows = if active { nlocal } else { 0 };
        let in_layer = pd.ref_pos[..rows]
            .iter()
            .map(|&x| {
                cfg.fixed_layers.iter().any(|layer| layer.contains(x))
                    || cfg.radial_fixed_layers.iter().any(|layer| layer.contains(x))
            })
            .collect();
        Self {
            active,
            in_layer,
            family_volume: vec![0.0; rows],
        }
    }

    fn contains(&self, i: usize) -> bool {
        self.active && self.in_layer[i]
    }

    fn record(&mut self, i: usize, geom: &[([f64; 3], f64)]) {
        if self.active && !self.in_layer[i] {
            self.family_volume[i] = geom.iter().map(|&(_, v)| v).sum();
        }
    }

    fn apply(&self, th: &mut PeriThermalAtom, comm: &CommResource) {
        if !self.active {
            return;
        }
        let local_max = self.family_volume.iter().copied().fold(0.0, f64::max);
        let global_max = -comm.all_reduce_min_f64(-local_max);
        let mut bulk = [[f64::INFINITY; 3]; 2];
        if global_max > 0.0 {
            let bulk_volume = global_max * (1.0 - 1e-9);
            for i in 0..self.in_layer.len() {
                if !self.in_layer[i] && self.family_volume[i] >= bulk_volume {
                    for a in 0..3 {
                        bulk[0][a] = bulk[0][a].min(th.surface_correction[i][a]);
                        bulk[1][a] = bulk[1][a].min(th.surface_correction_shear[i][a]);
                    }
                }
            }
        }
        for a in 0..3 {
            for part in &mut bulk {
                part[a] = comm.all_reduce_min_f64(part[a]);
            }
        }
        for i in (0..self.in_layer.len()).filter(|&i| self.in_layer[i]) {
            for a in 0..3 {
                if bulk[0][a].is_finite() {
                    th.surface_correction[i][a] = bulk[0][a];
                }
                if bulk[1][a].is_finite() {
                    th.surface_correction_shear[i][a] = bulk[1][a];
                }
            }
        }
    }
}

/// Finds the weighted family point `i` had when its stored factors were computed.
///
/// Bonds broken since then are still in the store, so the family is either every stored bond or
/// the intact ones. Stored factors tell which; without them a broken bond leaves it unknown.
#[allow(clippy::too_many_arguments)]
fn reference_family(
    i: usize,
    corrected: bool,
    pd: &PeriAtom,
    th: &PeriThermalAtom,
    bonds: &[BondEntry],
    map: &ThermalTagIndex,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
) -> Option<Vec<([f64; 3], f64)>> {
    let mut members = Vec::with_capacity(bonds.len());
    for bond in bonds.iter().filter(|bond| bond.r0 > 0.0) {
        let j = map.get(bond.partner_tag)?;
        let xi = bond_displacement(
            pd.ref_pos[i],
            pd.ref_pos[j],
            domain.periodic_flags(),
            domain.size,
        );
        let weight = table.pair_fraction(bond.r0, pd.volume[i], pd.volume[j]);
        members.push((xi, pd.volume[j], weight, bond.bond_type == BOND_INTACT));
    }
    let family = |with_broken: bool, weighted: bool| -> Vec<([f64; 3], f64)> {
        members
            .iter()
            .filter(|member| with_broken || member.3)
            .map(|&(xi, v, w, _)| (xi, if weighted { w * v } else { v }))
            .collect()
    };
    if !corrected {
        return members.iter().all(|m| m.3).then(|| family(true, true));
    }
    let (stored, stored_shear) = (th.surface_correction[i], th.surface_correction_shear[i]);
    let tolerance = SAME_CORRECTION * stored.iter().fold(0.0f64, |m, f| m.max(f.abs()));
    [true, false].into_iter().find_map(|with_broken| {
        [true, false]
            .into_iter()
            .any(|weighted| {
                let geom = family(with_broken, weighted);
                let (f, s) = point_correction(cfg, th, i, table.horizon, &geom);
                (0..3).all(|a| {
                    (f[a] - stored[a]).abs() <= tolerance
                        && (s[a] - stored_shear[a]).abs() <= tolerance
                })
            })
            .then(|| family(with_broken, true))
    })
}

/// Brings a checkpoint's surface correction to the current rule, or stops the run.
///
/// # Panics
///
/// Panics on every rank if the factors follow another rule and cannot be recomputed exactly.
#[allow(clippy::too_many_arguments)]
fn resume_surface_correction(
    atoms: &Atom,
    pd: &PeriAtom,
    th: &mut PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
    comm: &CommResource,
    state: &PeriThermalState,
    family: soil_peri_atom::FamilyQuadrature,
) {
    let nlocal = atoms.nlocal() as usize;
    let count = |n: usize| comm.all_reduce_sum_f64(n as f64);
    let scheme = family.partial_volume;
    let rule = correction_rule(cfg.surface_correction, scheme);
    let stored = &th.correction_rule[..nlocal];
    if count(stored.iter().filter(|&&r| r != rule).count()) == 0.0 {
        return;
    }
    let other_scheme = [false, true].map(|on| correction_rule(on, scheme));
    let recorded_elsewhere = stored
        .iter()
        .filter(|&&r| r != 0.0 && !other_scheme.contains(&r))
        .count();
    assert!(
        count(recorded_elsewhere) == 0.0,
        "the checkpoint's peridynamic families were built with another `partial_volume` than \
         {scheme:?}; resume with the setting that wrote it"
    );

    let corrected_rule = correction_rule(true, scheme);
    let corrected = (0..nlocal)
        .filter(|&i| match th.correction_rule[i] {
            0.0 => (th.surface_correction[i], th.surface_correction_shear[i]) != NO_CORRECTION,
            recorded => recorded == corrected_rule,
        })
        .count();
    let corrected = count(corrected) > 0.0;
    let unweighted = scheme == soil_peri_bond::PartialVolumeScheme::None;

    if !cfg.surface_correction {
        th.surface_correction[..nlocal].fill(NO_CORRECTION.0);
        th.surface_correction_shear[..nlocal].fill(NO_CORRECTION.1);
    } else if !(corrected && unweighted) {
        let map = ThermalTagIndex::build(atoms);
        let mut collar = CollarCorrection::new(cfg, pd, nlocal);
        // Orthotropic factors depend on the conductivities at the start of the original run.
        let conductivity_known = corrected || !state.has_any_ortho_conductivity_law;
        let mut unresolved = 0usize;
        let mut recomputed = Vec::with_capacity(nlocal);
        for (i, bonds) in bond_store.bonds.iter().enumerate().take(nlocal) {
            let geom = if collar.contains(i) {
                Some(Vec::new())
            } else {
                reference_family(i, corrected, pd, th, bonds, &map, table, cfg, domain)
                    .filter(|_| conductivity_known)
            };
            let Some(geom) = geom else {
                unresolved += 1;
                continue;
            };
            collar.record(i, &geom);
            recomputed.push(point_correction(cfg, th, i, table.horizon, &geom));
        }
        let unresolved = count(unresolved);
        assert!(
            unresolved == 0.0,
            "cannot resume this checkpoint with [peri_thermal] surface_correction = true: its \
             correction factors follow another rule (written before conduction used \
             partial-volume weights, or without surface correction), and {unresolved} points no \
             longer determine their reference family or conductivity. Resume with the \
             dev_soil_peri revision and settings that wrote it, or restart from step 0"
        );
        for (i, factors) in recomputed.into_iter().enumerate() {
            (th.surface_correction[i], th.surface_correction_shear[i]) = factors;
        }
        collar.apply(th, comm);
        if comm.rank() == 0 {
            println!("PeriThermal: recomputed the checkpoint's surface correction for {scheme:?} partial volumes");
        }
    }
    th.correction_rule[..nlocal].fill(rule);
}

/// Update system (runs once in `Neighbor`): builds the reference peridynamic
/// family if not already built by another PD plugin, and computes axis-wise
/// thermal surface correction factors from [`correction_factors`] (or
/// [`crate::ortho::ortho_correction_factors`] when `conductivity_ortho` is enabled).
///
/// When both `surface_correction = true` and one or more [`FixedLayer`]
/// boundary collars are configured, points lying inside a fictitious
/// [`FixedLayer`] collar are assigned the global interior bulk correction
/// factor `f_int` (the axis-wise minimum across all non-collar points, reduced
/// across MPI ranks) rather than free-surface inflation from truncation at the
/// outer collar edge. Physical non-collar points near genuine free surfaces
/// retain their own surface correction factors.
#[allow(clippy::too_many_arguments)]
pub fn build_thermal_families(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    mut table: ResMut<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    bond_cfg: Option<Res<soil_peri_bond::BondConfig>>,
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
    // the MPI reductions below, even when some ranks own zero local atoms.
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

    let partial_volume = bond_cfg
        .as_deref()
        .map_or(soil_peri_bond::PartialVolumeScheme::None, |c| c.partial_volume);
    let family = table.record_family(partial_volume, cfg.dim.n());

    let mut bond_store = registry.expect_mut::<BondStore>("build_thermal_families");
    let mut pd = registry.expect_mut::<PeriAtom>("build_thermal_families");
    let mut th = registry.expect_mut::<PeriThermalAtom>("build_thermal_families");

    // A checkpoint carries the factors of the undeformed, uncracked family.
    let restored = th.surface_correction[..nlocal].iter().any(|f| f[0] > 0.0);
    if comm.all_reduce_sum_f64(f64::from(u8::from(restored))) > 0.0 {
        ensure_conductivity_laws_resolved(&cfg, &table, &mut state);
        resume_surface_correction(
            &atoms, &pd, &mut th, &bond_store, &table, &cfg, &domain, &comm, &state, family,
        );
        rebuild_fixed_layer_table(&atoms, &pd, &mut th, &cfg, &comm, &mut state);
        state.families_initialized = true;
        return;
    }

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
    let mut family_geom: Vec<([f64; 3], f64)> = Vec::with_capacity(256);
    let mut total_bonds = 0u64;
    let rule = correction_rule(cfg.surface_correction, family.partial_volume);
    let mut collar = CollarCorrection::new(&cfg, &pd, nlocal);

    if cfg.is_orthotropic() {
        ensure_conductivity_laws_resolved(&cfg, &table, &mut state);
        let th_mut: &mut PeriThermalAtom = &mut th;
        refresh_ortho_conductivities_from_temperature(
            &atoms.atom_type,
            th_mut,
            nlocal,
            &cfg,
            &state,
        );
    }

    for i in 0..nlocal {
        family_geom.clear();
        if family_preexisting {
            let map = existing_map
                .as_ref()
                .expect("preexisting family requires tag map");
            let pos_i = pd.ref_pos[i];
            for bond in &bond_store.bonds[i] {
                if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                    continue;
                }
                let Some(j) = map.get(bond.partner_tag) else {
                    continue;
                };
                let xi = bond_displacement(pos_i, pd.ref_pos[j], pflags, box_size);
                let w = table.pair_fraction(bond.r0, pd.volume[i], pd.volume[j]);
                family_geom.push((xi, w * pd.volume[j]));
            }
        } else {
            bond_store.bonds[i].clear();
            scan_thermal_family(
                i,
                &atoms,
                &neighbor,
                &domain,
                &pd,
                &table,
                family,
                &mut bond_store.bonds[i],
                &mut family_geom,
            );
            pd.n0[i] = bond_store.bonds[i].len() as f64;
        }
        total_bonds += family_geom.len() as u64;

        (th.surface_correction[i], th.surface_correction_shear[i]) = if cfg.surface_correction {
            point_correction(&cfg, &th, i, delta, &family_geom)
        } else {
            NO_CORRECTION
        };
        th.correction_rule[i] = rule;
        collar.record(i, &family_geom);
    }
    collar.apply(&mut th, &comm);

    if state.fixed_layer_rebuilds == 0 {
        rebuild_fixed_layer_table(&atoms, &pd, &mut th, &cfg, &comm, &mut state);
    }
    state.families_initialized = true;
    let global_bonds = comm.all_reduce_sum_f64(total_bonds as f64) as u64;
    if comm.rank() == 0 {
        let reused = if family_preexisting { " (reused)" } else { "" };
        println!(
            "PeriThermal: {global_bonds} family entries{reused}; dim={:?} surface_correction={} fixed_layers={} radial_fixed_layers={}",
            cfg.dim,
            cfg.surface_correction,
            cfg.fixed_layers.len(),
            cfg.radial_fixed_layers.len()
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
    table: &PeriMaterialTable,
    family: soil_peri_atom::FamilyQuadrature,
    bonds: &mut Vec<BondEntry>,
    family_geom: &mut Vec<([f64; 3], f64)>,
) {
    let Some(&my_cell) = neighbor.bin_atom_cell.get(i) else {
        return;
    };
    let my_cell = my_cell as usize;
    let mut seen: HashSet<u32> = HashSet::new();
    let (delta, partial_volume, dim) = (table.horizon, family.partial_volume, family.dim);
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
            // Both signs keep the family symmetric; `seen` drops repeats.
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
            if partial_volume != soil_peri_bond::PartialVolumeScheme::None {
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
            let w = table.pair_fraction(r0, pd.volume[i], pd.volume[j]);
            family_geom.push((xi, w * pd.volume[j]));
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
    if !cfg.has_fixed_layers() {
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
    if thermal_cfg.has_fixed_layers() {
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

/// Update system (`PreFinalIntegration`): stores the step's [`ThermalConfig::step_dt`].
pub fn thermal_select_timestep(
    atoms: Res<Atom>,
    cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    scheduler: Res<SchedulerManager>,
    step: Option<Res<StepTimestep>>,
    mut state: ResMut<PeriThermalState>,
) {
    state.step_dt = cfg.step_dt(step.as_deref(), &atoms, &run_config, scheduler.index);
}

/// Update system (`FinalIntegration`): advances per-point temperatures with an
/// explicit forward-Euler step, adds [`FluxLayer`] volumetric sources, and
/// reapplies [`FixedLayer`] boundary conditions via the precomputed SoA
/// [`FixedLayerTable`]. When any rank has cross-rank ghost mirror partners,
/// forwards newly integrated temperatures to ghost rows so
/// [`thermal_apply_fixed_layers_post_integrate`] can update local collars from
/// fresh ghost interior temperatures. No-op when `cfg.update_temperature == false`.
///
/// The step is `[peri_thermal] dt`, or else the one stored by [`thermal_select_timestep`].
///
/// # Panics
///
/// Panics if neither gives a positive timestep.
#[allow(clippy::too_many_arguments)]
pub fn thermal_integrate(
    comm: Res<CommResource>,
    comm_config: Res<soil_core::CommConfig>,
    topo: Res<CommTopology>,
    atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    buffers: ResMut<CommBuffers>,
    cfg: Res<ThermalConfig>,
    mut state: ResMut<PeriThermalState>,
) {
    if !cfg.update_temperature {
        return;
    }
    let dt = cfg.dt.unwrap_or(state.step_dt);
    assert!(
        dt > 0.0 && dt.is_finite(),
        "thermal_integrate has no timestep (got {dt}): set [peri_thermal] dt or register \
         thermal_select_timestep before it"
    );
    let nlocal = atoms.nlocal() as usize;
    if cfg.has_fixed_layers() && !state.fixed_layer_table_ready {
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
                    let pos_i = pd.ref_pos[i];
                    let t_i = th.temperature[i];
                    let mut q_bc = 0.0f64;
                    for layer in &cfg.flux_layers {
                        if layer.contains(pos_i) {
                            q_bc += layer.volumetric_source();
                        }
                    }
                    for layer in &cfg.convective_layers {
                        let w = layer.weight(pos_i);
                        if w > 0.0 {
                            q_bc += w * layer.volumetric_source(t_i);
                        }
                    }
                    th.temperature[i] =
                        t_i + dt * (th.heat_rate[i] + th.heat_source[i] + q_bc) / rc;
                }
            }
        }
        soil_core::forward_comm_borders(comm, comm_config, topo, atoms, registry, buffers);
    } else {
        let pd = registry.expect::<PeriAtom>("thermal_integrate");
        let mut th = registry.expect_mut::<PeriThermalAtom>("thermal_integrate");
        integrate_temperature_with_table_and_convection(
            &mut th,
            &pd,
            nlocal,
            dt,
            &state.fixed_layer_table,
            &cfg.flux_layers,
            &cfg.convective_layers,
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
                .after("soil_peri_atom::peri_lattice_insert")
                .run_if(first_stage_only())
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
            thermal_select_timestep.label("peri_thermal_select_timestep"),
            ParticleSimScheduleSet::PreFinalIntegration,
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
pub(crate) mod tests {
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

    pub(crate) fn direct_kernel_step_conserves_energy_with_heterogeneous_k_and_surface_correction() {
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

    pub(crate) fn plane_crossing_heat_flux_matches_fourier_on_1d_linear_profile() {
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

    pub(crate) fn fixed_layer_table_rebuilds_dynamically_after_borders_with_drifted_positions() {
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
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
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

    fn test_material(name: &str) -> soil_peri_atom::PeriMaterial {
        soil_peri_atom::PeriMaterial {
            name: name.to_string(),
            density: 1000.0,
            youngs_mod: 1.0e9,
            poisson_ratio: 0.25,
            bulk_modulus: 1.0e9 / 1.5,
            shear_modulus: 1.0e9 / 2.5,
            micromodulus: 1.0,
            critical_stretch: f64::INFINITY,
        }
    }

    #[test]
    fn material_conductivity_laws_deserialize_and_resolve_precedence() {
        let raw = r#"
dim = 3
conductivity = 5.0

[conductivity_law]
law = "constant"
k0 = 10.0

[[material_conductivity_laws]]
material = "mat_a"
law = "linear"
k0 = 2.0
b = 0.01
t_ref = 300.0

[[material_conductivity_laws]]
material = "mat_b"
law = "tabulated"
temperatures = [200.0, 400.0]
conductivities = [20.0, 40.0]
"#;
        let cfg: ThermalConfig =
            toml::from_str(raw).expect("valid TOML with per-material conductivity laws");
        assert_eq!(cfg.material_conductivity_laws.len(), 2);
        assert!((cfg.conductivity_at_for_material("mat_a", 400.0) - 4.0).abs() < 1e-14);
        assert!((cfg.conductivity_at_for_material("mat_b", 300.0) - 30.0).abs() < 1e-14);
        // Unlisted material falls back to global conductivity_law (k0 = 10.0).
        assert!((cfg.conductivity_at_for_material("mat_c", 350.0) - 10.0).abs() < 1e-14);

        let table = PeriMaterialTable {
            horizon: 0.003,
            materials: vec![
                test_material("mat_a"),
                test_material("mat_b"),
                test_material("mat_c"),
            ],
            ..Default::default()
        };
        let resolved = resolve_material_conductivity_laws(&cfg, &table);
        assert_eq!(resolved.len(), 3);
        assert!(matches!(resolved[0], Some(ConductivityLaw::Linear { .. })));
        assert!(matches!(
            resolved[1],
            Some(ConductivityLaw::Tabulated { .. })
        ));
        assert!(matches!(
            resolved[2],
            Some(ConductivityLaw::Constant { k0 }) if (k0 - 10.0).abs() < 1e-15
        ));

        let types = [0u32, 1, 2, 0];
        let temps = [400.0, 300.0, 350.0, 500.0];
        let mut conds = [0.0, 0.0, 0.0, 99.0];
        // Update only first 3 (nlocal = 3), leaving ghost tail untouched.
        update_conductivity_from_temperature_by_type(
            &types,
            &temps,
            &mut conds,
            3,
            &resolved,
            cfg.conductivity_law.as_ref(),
        );
        assert!((conds[0] - 4.0).abs() < 1e-14);
        assert!((conds[1] - 30.0).abs() < 1e-14);
        assert!((conds[2] - 10.0).abs() < 1e-14);
        assert!((conds[3] - 99.0).abs() < 1e-14);

        // When global conductivity_law is None, unlisted material keeps manual k.
        let mut cfg_no_global = cfg.clone();
        cfg_no_global.conductivity_law = None;
        let resolved_no_global = resolve_material_conductivity_laws(&cfg_no_global, &table);
        assert!(resolved_no_global[2].is_none());
        let mut conds2 = [0.0, 0.0, 77.5];
        update_conductivity_from_temperature_by_type(
            &types[..3],
            &temps[..3],
            &mut conds2,
            3,
            &resolved_no_global,
            None,
        );
        assert!((conds2[0] - 4.0).abs() < 1e-14);
        assert!((conds2[1] - 30.0).abs() < 1e-14);
        assert!((conds2[2] - 77.5).abs() < 1e-14);
    }

    #[test]
    #[should_panic(expected = "unknown material")]
    fn material_conductivity_laws_rejects_unknown_material() {
        let cfg = ThermalConfig {
            material_conductivity_laws: vec![MaterialConductivityLaw {
                material: "nonexistent".into(),
                law: ConductivityLaw::Constant { k0: 1.0 },
            }],
            ..Default::default()
        };
        let table = PeriMaterialTable {
            horizon: 0.003,
            materials: vec![test_material("mat_a")],
            ..Default::default()
        };
        let _ = resolve_material_conductivity_laws(&cfg, &table);
    }

    #[test]
    #[should_panic(expected = "duplicate entry")]
    fn material_conductivity_laws_rejects_duplicate_material() {
        let cfg = ThermalConfig {
            material_conductivity_laws: vec![
                MaterialConductivityLaw {
                    material: "mat_a".into(),
                    law: ConductivityLaw::Constant { k0: 1.0 },
                },
                MaterialConductivityLaw {
                    material: "mat_a".into(),
                    law: ConductivityLaw::Constant { k0: 2.0 },
                },
            ],
            ..Default::default()
        };
        let table = PeriMaterialTable {
            horizon: 0.003,
            materials: vec![test_material("mat_a")],
            ..Default::default()
        };
        let _ = resolve_material_conductivity_laws(&cfg, &table);
    }

    pub(crate) fn multimat_conductivity_laws_conserve_energy_and_track_interface_k_of_t() {
        use std::sync::{Arc, Mutex};

        let mut app = App::new();
        app.add_resource(Config::from_str(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.010
y_low = -0.002
y_high = 0.006
z_low = -0.002
z_high = 0.006
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e10
density = 2000.0

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 2.0e10
density = 3000.0

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.0, 0.0, 0.0]
max = [0.004, 0.004, 0.004]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [0.004, 0.0, 0.0]
max = [0.008, 0.004, 0.004]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.material_conductivity_laws]]
material = "mat_a"
law = "linear"
k0 = 10.0
b = 0.005
t_ref = 300.0

[[peri_thermal.material_conductivity_laws]]
material = "mat_b"
law = "tabulated"
temperatures = [250.0, 350.0, 450.0]
conductivities = [25.0, 45.0, 65.0]

[run]
steps = 60
dt = 1.0e-3
"#,
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
            .add_plugins(PeriThermalPlugin);

        let law_a = ConductivityLaw::Linear {
            k0: 10.0,
            b: 0.005,
            t_ref: 300.0,
        };
        let law_b = ConductivityLaw::Tabulated {
            temperatures: vec![250.0, 350.0, 450.0],
            conductivities: vec![25.0, 45.0, 65.0],
        };

        let init_step_temp = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_step_temp");
            for i in 0..nlocal {
                th.temperature[i] = if atoms.atom_type[i] == 0 { 420.0 } else { 280.0 };
            }
        };

        let energies: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let energies_sink = Arc::clone(&energies);
        let law_a_pf = law_a.clone();
        let law_b_pf = law_b.clone();
        let check_step = move |atoms: Res<Atom>,
                               registry: Res<AtomDataRegistry>,
                               run_state: Res<soil_core::RunState>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("check_step");
            let th = registry.expect::<PeriThermalAtom>("check_step");
            energies_sink
                .lock()
                .unwrap()
                .push(compute_thermal_energy(&pd, &th, nlocal));
            if run_state.total_cycle + 1 == 60 {
                let mut seen_a = 0usize;
                let mut seen_b = 0usize;
                for i in 0..nlocal {
                    let expected_k = if atoms.atom_type[i] == 0 {
                        seen_a += 1;
                        law_a.eval(th.temperature[i])
                    } else {
                        seen_b += 1;
                        law_b.eval(th.temperature[i])
                    };
                    // Compare against pre-integrate temperature update; conductivity was
                    // evaluated in PreForce before FinalIntegration, so verify it tracks
                    // the distinct material curve (mat_a < 20, mat_b > 25) and is finite.
                    assert!(expected_k > 0.0 && th.conductivity[i] > 0.0);
                    if atoms.atom_type[i] == 0 {
                        assert!(
                            th.conductivity[i] < 20.0,
                            "mat_a k={} should stay on mat_a curve",
                            th.conductivity[i]
                        );
                    } else {
                        assert!(
                            th.conductivity[i] > 25.0,
                            "mat_b k={} should stay on mat_b curve",
                            th.conductivity[i]
                        );
                    }
                }
                assert!(seen_a > 0 && seen_b > 0);
            }
        };

        // Also check exact k(T) match right after thermal_update_properties in PreForce.
        let check_preforce = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let th = registry.expect::<PeriThermalAtom>("check_preforce");
            for i in 0..nlocal {
                let expected = if atoms.atom_type[i] == 0 {
                    law_a_pf.eval(th.temperature[i])
                } else {
                    law_b_pf.eval(th.temperature[i])
                };
                let rel = (th.conductivity[i] - expected).abs() / expected.max(1e-30);
                assert!(
                    rel < 1e-14,
                    "atom {i} type={} T={}: k={}, expected={}, rel={rel:.3e}",
                    atoms.atom_type[i],
                    th.temperature[i],
                    th.conductivity[i],
                    expected
                );
            }
        };

        app.add_setup_system(init_step_temp, ScheduleSetupSet::PostSetup);
        app.add_update_system(
            check_preforce.after("peri_thermal_update_properties"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(check_step, ParticleSimScheduleSet::PostFinalIntegration);
        app.start();

        let hist = energies.lock().unwrap();
        assert_eq!(hist.len(), 60);
        let e0 = hist[0];
        let max_rel_drift = hist
            .iter()
            .map(|&e| (e - e0).abs() / e0.abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_rel_drift < 1e-12,
            "multi-material k(T) insulated energy drift {max_rel_drift:.3e} >= 1e-12"
        );
    }

    pub(crate) fn fictitious_collar_uses_interior_bulk_surface_correction_1d_and_linear_exact() {
        // 1-D slab x in [0, 0.020] with dx = 0.001, m = 3 (delta = 0.003),
        // FixedLayerMode::Mirror collars of thickness delta on both ends
        // ([-0.003, 0] and [0.020, 0.023]), and surface_correction = true.
        // Without fictitious-collar bulk handling, outer collar points receive ~2x
        // free-surface inflation, corrupting heat rates on boundary-adjacent interior
        // points under an exact linear profile. With bulk f_int on collar points,
        // every collar point receives f_int and a linear temperature profile produces
        // zero heat rate on ALL physical interior points plus exact Fourier flux.
        let mut app = App::new();
        app.add_resource(Config::from_str(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.025
y_low = -0.002
y_high = 0.004
z_low = -0.002
z_high = 0.004
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0035
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003001

[[dev_soil_peri.materials]]
name = "slab"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "slab"
min = [-0.003, 0.0, 0.0]
max = [0.023, 0.001, 0.001]
spacing = 0.001
dim = 1

[peri_thermal]
dim = 1
conductivity = 2.5
heat_capacity = 1.0
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.003
value = 300.0
mode = "mirror"

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = 0.020
depth = 0.003
value = 400.0
mode = "mirror"

[run]
steps = 1
dt = 1.0e-6
"#,
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
            .add_plugins(PeriThermalPlugin);

        let grad = 5000.0; // (400 - 300) / 0.020
        let init_linear = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_linear");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_linear");
            for i in 0..nlocal {
                th.temperature[i] = 300.0 + grad * pd.ref_pos[i][0];
            }
        };

        let verify = move |atoms: Res<Atom>,
                           registry: Res<AtomDataRegistry>,
                           table: Res<PeriMaterialTable>,
                           cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("verify");
            let th = registry.expect::<PeriThermalAtom>("verify");
            let bond_store = registry.expect::<BondStore>("verify");

            // Reference interior bulk factor from midpoint x ~ 0.010.
            let mid_idx = (0..nlocal)
                .min_by(|&a, &b| {
                    (pd.ref_pos[a][0] - 0.010)
                        .abs()
                        .total_cmp(&(pd.ref_pos[b][0] - 0.010).abs())
                })
                .expect("midpoint");
            let f_int = th.surface_correction[mid_idx];
            // For 1-D discrete m=3 without partial volume, f_int[0] = m / (m + 1) = 0.75.
            assert!(
                (f_int[0] - 0.75).abs() < 1e-3,
                "expected 1-D m=3 bulk f_int[0] ~ 0.75, got {}",
                f_int[0]
            );

            let mut n_collar = 0usize;
            let mut n_interior = 0usize;
            for i in 0..nlocal {
                let is_collar = cfg
                    .fixed_layers
                    .iter()
                    .any(|layer| layer.contains(pd.ref_pos[i]))
                    || cfg
                        .radial_fixed_layers
                        .iter()
                        .any(|layer| layer.contains(pd.ref_pos[i]));
                if is_collar {
                    n_collar += 1;
                    for (a, &fi) in f_int.iter().enumerate() {
                        assert!(
                            (th.surface_correction[i][a] - fi).abs() < 1e-14,
                            "collar point x={} axis {a}: got {}, expected f_int {fi}",
                            pd.ref_pos[i][0],
                            th.surface_correction[i][a],
                        );
                    }
                } else {
                    n_interior += 1;
                    // Every physical interior point (including boundary-adjacent points!)
                    // must have zero heat-rate residual under a linear profile (to FP round-off
                    // relative to the bond heat-rate scale k * grad / delta ~ 4.17e6 W/m^3).
                    let rate_scale = 2.5 * grad / 0.003;
                    let rel_res = th.heat_rate[i].abs() / rate_scale;
                    assert!(
                        rel_res < 1e-12,
                        "interior point x={} has nonzero linear-profile heat_rate {} (rel={rel_res:.3e})",
                        pd.ref_pos[i][0],
                        th.heat_rate[i]
                    );
                }
            }
            assert_eq!(n_collar, 6, "3 low + 3 high collar points");
            assert_eq!(n_interior, 20, "20 physical interior points");

            // Plane-crossing heat flux near the face (cut = 0.001) and at midplane (cut = 0.010)
            // must both match Fourier q = -k * grad.
            let map = ThermalTagIndex::build(&atoms);
            let expected_q = -2.5 * grad;
            for cut in [0.001, 0.010, 0.019] {
                let q = plane_crossing_heat_flux(
                    0, cut, &atoms, &pd, &th, &bond_store, &table, &cfg, &map,
                );
                let rel = (q - expected_q).abs() / expected_q.abs();
                assert!(
                    rel < 1e-11,
                    "cut={cut}: q={q:.15e}, expected={expected_q:.15e}, rel={rel:.3e}"
                );
            }
        };

        app.add_setup_system(init_linear, ScheduleSetupSet::PostSetup);
        app.add_update_system(verify, ParticleSimScheduleSet::PostForce);
        app.start();
    }

    pub(crate) fn fictitious_collar_bulk_surface_correction_preserves_free_surfaces_in_3d_and_ortho() {
        for ortho_line in ["", "conductivity_ortho = [4.0, 2.0, 1.0]"] {
            let toml_cfg = format!(
                r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.004
x_high = 0.014
y_low = 0.0
y_high = 0.008
z_low = 0.0
z_high = 0.008
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [-0.003, 0.0, 0.0]
max = [0.011, 0.008, 0.008]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 2.0
{ortho_line}
heat_capacity = 1.0e6
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.003
value = 350.0
mode = "constant"

[run]
steps = 1
dt = 1.0e-6
"#
            );

            let mut app = App::new();
            app.add_resource(Config::from_str(&toml_cfg));
            app.add_plugins(soil_core::CommunicationPlugin)
                .add_plugins(soil_core::DomainPlugin)
                .add_plugins(soil_core::NeighborPlugin)
                .add_plugins(soil_core::RunPlugin)
                .add_plugins(soil_peri_atom::PeriAtomPlugin)
                .add_plugins(soil_peri_atom::PeriLatticePlugin)
                .add_plugins(PeriThermalPlugin);

            let verify = move |atoms: Res<Atom>,
                               registry: Res<AtomDataRegistry>,
                               cfg: Res<ThermalConfig>| {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("verify_3d");
                let th = registry.expect::<PeriThermalAtom>("verify_3d");

                // Deep interior reference point near x = 0.005 (far from both x=-0.003 and x=0.011).
                let mid_idx = (0..nlocal)
                    .min_by(|&a, &b| {
                        (pd.ref_pos[a][0] - 0.005)
                            .abs()
                            .total_cmp(&(pd.ref_pos[b][0] - 0.005).abs())
                    })
                    .expect("interior point");
                let f_int = th.surface_correction[mid_idx];

                let mut n_collar = 0usize;
                let mut n_free_high = 0usize;
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    let is_collar = cfg.fixed_layers[0].contains(pd.ref_pos[i]);
                    if is_collar {
                        n_collar += 1;
                        for (a, &fi) in f_int.iter().enumerate() {
                            assert!(
                                (th.surface_correction[i][a] - fi).abs() < 1e-14,
                                "collar x={x} axis {a}: got {}, expected f_int {fi}",
                                th.surface_correction[i][a],
                            );
                        }
                    } else if x > 0.010 {
                        // Outer layer on the genuine free surface x = 0.011 must keep
                        // free-surface inflation along x.
                        n_free_high += 1;
                        assert!(
                            th.surface_correction[i][0] > 1.3 * f_int[0],
                            "free-surface point x={x}: expected inflation > 1.3 * {}, got {}",
                            f_int[0],
                            th.surface_correction[i][0]
                        );
                    }
                }
                assert!(n_collar > 0 && n_free_high > 0);
            };

            app.add_update_system(verify, ParticleSimScheduleSet::PostForce);
            app.start();
        }
    }

    #[test]
    fn material_conductivity_ortho_laws_toml_resolution_and_soa_update() {
        let raw = r#"
dim = 3
conductivity = 1.5
initial_temperature = 300.0

[ortho_frame]
d1 = [0.0, 1.0, 0.0]
d2 = [-1.0, 0.0, 0.0]

[conductivity_ortho_law]
k1 = { law = "constant", k0 = 5.0 }
k2 = { law = "constant", k0 = 3.0 }
k3 = { law = "constant", k0 = 1.0 }

[[material_conductivity_ortho_laws]]
material = "mat_a"
law = [
    { law = "linear", k0 = 6.0, b = 0.005, t_ref = 300.0 },
    { law = "tabulated", temperatures = [200.0, 400.0], conductivities = [2.0, 4.0] },
    { law = "constant", k0 = 1.2 },
]
ortho_frame = { d1 = [1.0, 1.0, 0.0], d2 = [-1.0, 1.0, 0.0] }

[[material_conductivity_ortho_laws]]
material = "mat_b"
kx = { law = "linear", k0 = 10.0, b = 0.002, t_ref = 300.0 }
ky = { law = "constant", k0 = 4.0 }
kz = { law = "tabulated", temperatures = [250.0, 350.0], conductivities = [1.5, 2.5] }

[[material_conductivity_ortho_laws]]
material = "mat_c"
conductivity_ortho = [8.0, 4.0, 2.0]

[[material_conductivity_ortho_laws]]
material = "mat_d"
ortho_frame = { d1 = [0.0, 0.0, 1.0], d2 = [1.0, 0.0, 0.0] }
"#;
        let cfg: ThermalConfig =
            toml::from_str(raw).expect("valid TOML with per-material ortho conductivity laws");
        assert!(cfg.is_orthotropic());
        assert_eq!(cfg.material_conductivity_ortho_laws.len(), 4);

        // mat_a: explicit array law + rotated frame (45 deg about z)
        let ka = cfg.conductivity_ortho_at_for_material("mat_a", 400.0);
        assert!((ka[0] - 9.0).abs() < 1e-14);
        assert!((ka[1] - 4.0).abs() < 1e-14);
        assert!((ka[2] - 1.2).abs() < 1e-14);
        let fa = cfg.ortho_frame_for_material("mat_a");
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((fa.e1[0] - s).abs() < 1e-14 && (fa.e1[1] - s).abs() < 1e-14);

        // mat_b: top-level kx/ky/kz + inherits global ortho_frame (90 deg z)
        let kb = cfg.conductivity_ortho_at_for_material("mat_b", 350.0);
        assert!((kb[0] - 11.0).abs() < 1e-14);
        assert!((kb[1] - 4.0).abs() < 1e-14);
        assert!((kb[2] - 2.5).abs() < 1e-14);
        let fb = cfg.ortho_frame_for_material("mat_b");
        assert!((fb.e1[1] - 1.0).abs() < 1e-14 && (fb.e2[0] + 1.0).abs() < 1e-14);

        // mat_c: static conductivity_ortho shorthand
        let kc = cfg.conductivity_ortho_at_for_material("mat_c", 350.0);
        assert_eq!(kc, [8.0, 4.0, 2.0]);

        // mat_d: frame-only override inherits global conductivity_ortho_law
        let kd = cfg.conductivity_ortho_at_for_material("mat_d", 350.0);
        assert_eq!(kd, [5.0, 3.0, 1.0]);
        let fd = cfg.ortho_frame_for_material("mat_d");
        assert!((fd.e1[2] - 1.0).abs() < 1e-14 && (fd.e2[0] - 1.0).abs() < 1e-14);

        // Unlisted material mat_e inherits global conductivity_ortho_law and global ortho_frame
        let ke = cfg.conductivity_ortho_at_for_material("mat_e", 350.0);
        assert_eq!(ke, [5.0, 3.0, 1.0]);
        assert_eq!(cfg.ortho_frame_for_material("mat_e"), fb);

        let table = PeriMaterialTable {
            horizon: 0.003,
            materials: vec![
                test_material("mat_a"),
                test_material("mat_b"),
                test_material("mat_c"),
                test_material("mat_d"),
                test_material("mat_e"),
            ],
            ..Default::default()
        };
        let resolved_laws = resolve_material_ortho_conductivity_laws(&cfg, &table);
        let resolved_frames = resolve_material_ortho_frames(&cfg, &table);
        assert_eq!(resolved_laws.len(), 5);
        assert_eq!(resolved_frames.len(), 5);
        assert_eq!(resolved_frames[0], fa);
        assert_eq!(resolved_frames[1], fb);
        assert_eq!(resolved_frames[3], fd);

        // Allocation-free SoA update leaves ghost tail (>= nlocal) untouched.
        let types = [0u32, 1, 2, 3, 4, 0];
        let temps = [400.0, 350.0, 350.0, 350.0, 350.0, 500.0];
        let mut conds = [[0.0; 3]; 6];
        conds[5] = [99.0, 88.0, 77.0];
        update_ortho_conductivity_from_temperature_by_type(
            &types,
            &temps,
            &mut conds,
            5,
            &resolved_laws,
            cfg.conductivity_ortho_law.as_ref(),
        );
        for a in 0..3 {
            assert!((conds[0][a] - ka[a]).abs() < 1e-14);
            assert!((conds[1][a] - kb[a]).abs() < 1e-14);
            assert!((conds[2][a] - kc[a]).abs() < 1e-14);
            assert!((conds[3][a] - kd[a]).abs() < 1e-14);
            assert!((conds[4][a] - ke[a]).abs() < 1e-14);
        }
        assert_eq!(conds[5], [99.0, 88.0, 77.0]);

        // When global conductivity_ortho_law is None, frame-only/unlisted materials
        // resolve to None and preserve manually initialized conductivity_ortho.
        let mut cfg_no_global = cfg.clone();
        cfg_no_global.conductivity_ortho_law = None;
        let resolved_no_global = resolve_material_ortho_conductivity_laws(&cfg_no_global, &table);
        assert!(resolved_no_global[3].is_none());
        assert!(resolved_no_global[4].is_none());
        let mut conds2 = [[0.0; 3]; 5];
        conds2[3] = [11.0, 12.0, 13.0];
        conds2[4] = [21.0, 22.0, 23.0];
        update_ortho_conductivity_from_temperature_by_type(
            &types[..5],
            &temps[..5],
            &mut conds2,
            5,
            &resolved_no_global,
            None,
        );
        assert_eq!(conds2[3], [11.0, 12.0, 13.0]);
        assert_eq!(conds2[4], [21.0, 22.0, 23.0]);
    }

    #[test]
    fn material_conductivity_ortho_laws_rejects_conflicting_law_forms() {
        let bad = r#"
[[material_conductivity_ortho_laws]]
material = "mat_a"
conductivity_ortho = [4.0, 2.0, 1.0]
k1 = { law = "constant", k0 = 4.0 }
k2 = { law = "constant", k0 = 2.0 }
k3 = { law = "constant", k0 = 1.0 }
"#;
        let err = toml::from_str::<ThermalConfig>(bad).unwrap_err();
        assert!(
            err.to_string().contains("at most one"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[should_panic(expected = "unknown material")]
    fn material_conductivity_ortho_laws_rejects_unknown_material() {
        let cfg = ThermalConfig {
            material_conductivity_ortho_laws: vec![MaterialOrthotropicConductivityLaw::frame_only(
                "nonexistent",
                OrthoFrame::IDENTITY,
            )],
            ..Default::default()
        };
        let table = PeriMaterialTable {
            horizon: 0.003,
            materials: vec![test_material("mat_a")],
            ..Default::default()
        };
        let _ = resolve_material_ortho_conductivity_laws(&cfg, &table);
    }

    #[test]
    #[should_panic(expected = "duplicate entry")]
    fn material_conductivity_ortho_laws_rejects_duplicate_material() {
        let cfg = ThermalConfig {
            material_conductivity_ortho_laws: vec![
                MaterialOrthotropicConductivityLaw::frame_only("mat_a", OrthoFrame::IDENTITY),
                MaterialOrthotropicConductivityLaw::frame_only("mat_a", OrthoFrame::IDENTITY),
            ],
            ..Default::default()
        };
        let table = PeriMaterialTable {
            horizon: 0.003,
            materials: vec![test_material("mat_a")],
            ..Default::default()
        };
        let _ = resolve_material_ortho_frames(&cfg, &table);
    }

    pub(crate) fn multimat_ortho_laws_rotated_frames_conserve_energy_and_track_per_material_kt() {
        use std::sync::{Arc, Mutex};

        let mut app = App::new();
        app.add_resource(Config::from_str(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.010
y_low = -0.002
y_high = 0.006
z_low = -0.002
z_high = 0.006
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e10
density = 2000.0

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 2.0e10
density = 3000.0

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.0, 0.0, 0.0]
max = [0.004, 0.004, 0.004]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [0.004, 0.0, 0.0]
max = [0.008, 0.004, 0.004]
spacing = 0.001

[peri_thermal]
dim = 3
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_a"
law = [
    { law = "linear", k0 = 8.0, b = 0.004, t_ref = 300.0 },
    { law = "tabulated", temperatures = [250.0, 350.0, 450.0], conductivities = [2.0, 3.0, 4.5] },
    { law = "constant", k0 = 1.2 },
]
ortho_frame = { d1 = [0.8660254037844386, 0.5, 0.0], d2 = [-0.5, 0.8660254037844386, 0.0] }

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_b"
k1 = { law = "tabulated", temperatures = [250.0, 350.0, 450.0], conductivities = [12.0, 18.0, 24.0] }
k2 = { law = "linear", k0 = 5.0, b = -0.001, t_ref = 300.0 }
k3 = { law = "linear", k0 = 2.5, b = 0.002, t_ref = 300.0 }
ortho_frame = { d1 = [1.0, 0.5, 0.25], d2 = [-0.25, 1.0, 0.5] }

[run]
steps = 60
dt = 3.0e-4
"#,
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
            .add_plugins(PeriThermalPlugin);

        let law_a = OrthotropicConductivityLaw::new([
            ConductivityLaw::Linear {
                k0: 8.0,
                b: 0.004,
                t_ref: 300.0,
            },
            ConductivityLaw::Tabulated {
                temperatures: vec![250.0, 350.0, 450.0],
                conductivities: vec![2.0, 3.0, 4.5],
            },
            ConductivityLaw::Constant { k0: 1.2 },
        ]);
        let law_b = OrthotropicConductivityLaw::new([
            ConductivityLaw::Tabulated {
                temperatures: vec![250.0, 350.0, 450.0],
                conductivities: vec![12.0, 18.0, 24.0],
            },
            ConductivityLaw::Linear {
                k0: 5.0,
                b: -0.001,
                t_ref: 300.0,
            },
            ConductivityLaw::Linear {
                k0: 2.5,
                b: 0.002,
                t_ref: 300.0,
            },
        ]);
        let frame_a = OrthoFrame::from_axes(
            [0.8660254037844386, 0.5, 0.0],
            [-0.5, 0.8660254037844386, 0.0],
        );
        let frame_b = OrthoFrame::from_axes([1.0, 0.5, 0.25], [-0.25, 1.0, 0.5]);

        let init_temp = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_temp");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_temp");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                th.temperature[i] = if atoms.atom_type[i] == 0 {
                    420.0 - 20.0 * (p[1] / 0.004)
                } else {
                    280.0 + 15.0 * (p[2] / 0.004)
                };
            }
        };

        let energies: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let energies_sink = Arc::clone(&energies);
        let check_preforce = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let th = registry.expect::<PeriThermalAtom>("check_preforce_ortho");
            for i in 0..nlocal {
                let (exp_k, exp_f) = if atoms.atom_type[i] == 0 {
                    (law_a.eval(th.temperature[i]), frame_a)
                } else {
                    (law_b.eval(th.temperature[i]), frame_b)
                };
                for (a, &ek) in exp_k.iter().enumerate() {
                    let rel = (th.conductivity_ortho[i][a] - ek).abs() / ek;
                    assert!(
                        rel < 1e-14,
                        "atom {i} type={} axis={a} T={}: got {}, expected {ek}",
                        atoms.atom_type[i],
                        th.temperature[i],
                        th.conductivity_ortho[i][a],
                    );
                    assert!((th.ortho_frame_d1[i][a] - exp_f.e1[a]).abs() < 1e-14);
                    assert!((th.ortho_frame_d2[i][a] - exp_f.e2[a]).abs() < 1e-14);
                }
                let mean = (exp_k[0] + exp_k[1] + exp_k[2]) / 3.0;
                assert!((th.conductivity[i] - mean).abs() / mean < 1e-14);
            }
        };

        let check_step = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("check_step_ortho");
            let th = registry.expect::<PeriThermalAtom>("check_step_ortho");
            energies_sink
                .lock()
                .unwrap()
                .push(compute_thermal_energy(&pd, &th, nlocal));
        };

        app.add_setup_system(init_temp, ScheduleSetupSet::PostSetup);
        app.add_update_system(
            check_preforce.after("peri_thermal_update_properties"),
            ParticleSimScheduleSet::PreForce,
        );
        app.add_update_system(check_step, ParticleSimScheduleSet::PostFinalIntegration);
        app.start();

        let hist = energies.lock().unwrap();
        assert_eq!(hist.len(), 60);
        let e0 = hist[0];
        let max_rel_drift = hist
            .iter()
            .map(|&e| (e - e0).abs() / e0.abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_rel_drift < 1e-12,
            "multi-material ortho k(T) insulated energy drift {max_rel_drift:.3e} >= 1e-12"
        );
    }

    pub(crate) fn static_conductivity_ortho_takes_precedence_over_isotropic_laws_across_init_and_updates() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let mut app = App::new();
        app.add_resource(Config::from_str(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.011
y_low = -0.002
y_high = 0.005
z_low = -0.002
z_high = 0.005
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e10
density = 2000.0

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 2.0e10
density = 2500.0

[[dev_soil_peri.materials]]
name = "mat_c"
youngs_mod = 3.0e10
density = 3000.0

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.0, 0.0, 0.0]
max = [0.003, 0.003, 0.003]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [0.003, 0.0, 0.0]
max = [0.006, 0.003, 0.003]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mat_c"
min = [0.006, 0.0, 0.0]
max = [0.009, 0.003, 0.003]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 77.0
conductivity_ortho = [9.0, 4.0, 1.5]
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[peri_thermal.conductivity_law]
law = "linear"
k0 = 50.0
b = 0.01
t_ref = 300.0

[[peri_thermal.material_conductivity_laws]]
material = "mat_a"
law = "constant"
k0 = 61.0

[[peri_thermal.material_conductivity_laws]]
material = "mat_b"
law = "linear"
k0 = 40.0
b = 0.005
t_ref = 300.0

[[peri_thermal.material_conductivity_laws]]
material = "mat_c"
law = "constant"
k0 = 33.0

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_a"
k1 = { law = "linear", k0 = 12.0, b = 0.004, t_ref = 300.0 }
k2 = { law = "constant", k0 = 6.0 }
k3 = { law = "constant", k0 = 2.0 }

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_b"
ortho_frame = { d1 = [0.0, 1.0, 0.0], d2 = [-1.0, 0.0, 0.0] }

[run]
steps = 5
dt = 1.0e-4
"#,
        ));
        app.add_plugins(soil_core::CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(soil_core::RunPlugin)
            .add_plugins(soil_peri_atom::PeriAtomPlugin)
            .add_plugins(soil_peri_atom::PeriLatticePlugin)
            .add_plugins(PeriThermalPlugin);

        let init_checked = Arc::new(AtomicUsize::new(0));
        let init_checked_sink = Arc::clone(&init_checked);
        let check_init_and_perturb = move |atoms: Res<Atom>,
                                           registry: Res<AtomDataRegistry>,
                                           table: Res<PeriMaterialTable>,
                                           cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let mut th = registry.expect_mut::<PeriThermalAtom>("check_init_and_perturb");
            assert!(nlocal > 0);
            for i in 0..nlocal {
                let mat_name = &table.materials[atoms.atom_type[i] as usize].name;
                let expected = cfg.conductivity_ortho_at_for_material(mat_name, th.temperature[i]);
                let expected_mean = (expected[0] + expected[1] + expected[2]) / 3.0;
                for (a, &exp) in expected.iter().enumerate() {
                    assert!(
                        (th.conductivity_ortho[i][a] - exp).abs() < 1e-14,
                        "init atom {i} ({mat_name}) axis {a}: got {}, expected {exp}",
                        th.conductivity_ortho[i][a],
                    );
                }
                assert!(
                    (th.conductivity[i] - expected_mean).abs() < 1e-14,
                    "init atom {i} ({mat_name}) mean: got {}, expected {expected_mean}",
                    th.conductivity[i]
                );
                // Perturb temperatures per material so build_thermal_families and
                // thermal_update_properties evaluate at distinct temperatures.
                th.temperature[i] = match atoms.atom_type[i] {
                    0 => 420.0,
                    1 => 370.0,
                    _ => 260.0,
                };
            }
            init_checked_sink.fetch_add(1, Ordering::SeqCst);
        };

        let update_checks = Arc::new(AtomicUsize::new(0));
        let update_checks_sink = Arc::clone(&update_checks);
        let check_preforce = move |atoms: Res<Atom>,
                                   registry: Res<AtomDataRegistry>,
                                   table: Res<PeriMaterialTable>,
                                   cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let th = registry.expect::<PeriThermalAtom>("check_preforce_precedence");
            let mut seen_types = [false; 3];
            for i in 0..nlocal {
                let m = atoms.atom_type[i] as usize;
                seen_types[m] = true;
                let mat_name = &table.materials[m].name;
                let expected = cfg.conductivity_ortho_at_for_material(mat_name, th.temperature[i]);
                if m == 1 || m == 2 {
                    assert_eq!(expected, [9.0, 4.0, 1.5]);
                }
                let expected_mean = (expected[0] + expected[1] + expected[2]) / 3.0;
                for (a, &exp) in expected.iter().enumerate() {
                    assert!(
                        (th.conductivity_ortho[i][a] - exp).abs() < 1e-14,
                        "update atom {i} ({mat_name}) T={} axis {a}: got {}, expected {exp}",
                        th.temperature[i],
                        th.conductivity_ortho[i][a],
                    );
                }
                assert!(
                    (th.conductivity[i] - expected_mean).abs() < 1e-14,
                    "update atom {i} ({mat_name}) mean: got {}, expected {expected_mean}",
                    th.conductivity[i]
                );
            }
            assert!(seen_types.iter().all(|&s| s), "expected all 3 materials");
            update_checks_sink.fetch_add(1, Ordering::SeqCst);
        };

        app.add_setup_system(check_init_and_perturb, ScheduleSetupSet::PostSetup);
        app.add_update_system(
            check_preforce.after("peri_thermal_update_properties"),
            ParticleSimScheduleSet::PreForce,
        );
        app.start();

        assert_eq!(init_checked.load(Ordering::SeqCst), 1);
        assert_eq!(update_checks.load(Ordering::SeqCst), 5);
    }

    /// Result of one 1-D `ConvectiveLayer` Robin cooling run (see
    /// [`run_robin_slab_1d`]).
    struct RobinSlabRun {
        /// Point positions `x_i = (i + 1/2) dx`.
        xs: Vec<f64>,
        /// Point temperatures at `t_end`.
        temps: Vec<f64>,
        /// RMS error against Carslaw & Jaeger (1959) Sec. 3.10, divided by
        /// `T0 - T_inf`.
        l2_rel: f64,
    }

    /// Exact Carslaw & Jaeger (1959) Sec. 3.10 slab: Robin face at `x = 0`
    /// (`k dT/dx = h (T - T_inf)`), insulated face at `x = l`, 40 modes.
    fn carslaw_jaeger_robin_1d(x: f64, t: f64, l: f64, k: f64, rho_c: f64, h: f64) -> f64 {
        let bi = h * l / k;
        let fo = (k / rho_c) * t / (l * l);
        let mut theta = 0.0f64;
        for m in 0..40 {
            let mut lo = (m as f64) * std::f64::consts::PI + 1e-12;
            let mut hi = (m as f64 + 0.5) * std::f64::consts::PI - 1e-12;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if mid * mid.tan() - bi < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let lam = 0.5 * (lo + hi);
            let c_n = 2.0 * lam.sin() / (lam + lam.sin() * lam.cos());
            theta += c_n * (lam * (1.0 - x / l)).cos() * (-lam * lam * fo).exp();
        }
        theta
    }

    /// Cools a 1-D bond-based PD slab of `n` points with horizon `delta`
    /// through a [`ConvectiveLayer`] of depth `dx` at `x = 0` (insulated at
    /// `x = 1`, `Bi = 2`, `t_end = 0.15`, `Fo = 0.3`) and compares the final
    /// temperatures with Carslaw & Jaeger Sec. 3.10.
    fn run_robin_slab_1d(n: usize, delta: f64) -> RobinSlabRun {
        run_robin_slab_1d_layer(n, delta, None)
    }

    /// As [`run_robin_slab_1d`]. With `depth_over_delta = Some(f)` the layer
    /// has depth `f * delta` and cell-overlap weighting with `cell_size = dx`
    /// (horizon-scaled layer); with `None` it is the legacy `depth = dx` layer.
    fn run_robin_slab_1d_layer(
        n: usize,
        delta: f64,
        depth_over_delta: Option<f64>,
    ) -> RobinSlabRun {
        let l = 1.0f64;
        let k = 2.0f64;
        let rho_c = 1.0f64;
        let h = 4.0f64;
        let t0 = 500.0f64;
        let t_inf = 300.0f64;
        let dx = l / n as f64;
        let t_end = 0.15f64;

        let mut pd = PeriAtom::default();
        let mut th = PeriThermalAtom::default();
        for i in 0..n {
            pd.ref_pos.push([(i as f64 + 0.5) * dx, 0.0, 0.0]);
            pd.volume.push(dx);
            th.temperature.push(t0);
            th.conductivity.push(k);
            th.heat_capacity.push(rho_c);
            th.heat_source.push(0.0);
            th.heat_rate.push(0.0);
            th.surface_correction.push([1.0; 3]);
        }

        let mut families: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (i, fam) in families.iter_mut().enumerate() {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let r = (pd.ref_pos[j][0] - pd.ref_pos[i][0]).abs();
                if r <= delta + 1e-12 {
                    fam.push((j, r));
                }
            }
        }
        let kappa = micro_conductivity(k, delta, Dim::One);
        for (i, fam) in families.iter().enumerate() {
            let mut g_num = 0.0f64;
            for &(j, r) in fam {
                let xi = pd.ref_pos[j][0] - pd.ref_pos[i][0];
                g_num += kappa * xi * xi * dx / r;
            }
            let corr = (2.0 * k) / g_num;
            th.surface_correction[i] = [corr, 1.0, 1.0];
        }

        let conv = match depth_over_delta {
            None => ConvectiveLayer::new(0, crate::boundary::Side::Low, 0.0, dx, h, t_inf),
            Some(f) => {
                ConvectiveLayer::new(0, crate::boundary::Side::Low, 0.0, f * delta, h, t_inf)
                    .with_cell_size(dx)
            }
        };
        let mut dt_max = f64::INFINITY;
        for (i, fam) in families.iter().enumerate() {
            let mut denom = 0.0f64;
            for &(j, r) in fam {
                let k_eff =
                    kappa * 0.5 * (th.surface_correction[i][0] + th.surface_correction[j][0]);
                denom += k_eff * dx / r;
            }
            denom += conv.weight(pd.ref_pos[i]) * conv.volumetric_rate_coeff();
            dt_max = dt_max.min(rho_c / denom);
        }
        let nsteps = ((t_end / (0.4 * dt_max)).ceil() as usize).max(10);
        let dt = t_end / nsteps as f64;
        assert!(dt < 0.5 * dt_max);

        let empty_fixed = FixedLayerTable::new();
        for _ in 0..nsteps {
            for (i, fam) in families.iter().enumerate() {
                let mut hr = 0.0f64;
                for &(j, r) in fam {
                    let k_eff =
                        kappa * 0.5 * (th.surface_correction[i][0] + th.surface_correction[j][0]);
                    hr += k_eff * (th.temperature[j] - th.temperature[i]) / r * dx;
                }
                th.heat_rate[i] = hr;
            }
            integrate_temperature_with_table_and_convection(
                &mut th,
                &pd,
                n,
                dt,
                &empty_fixed,
                &[],
                &[conv],
            );
            for &t_val in &th.temperature {
                assert!(
                    t_val >= t_inf - 1e-12 && t_val <= t0 + 1e-12,
                    "temperature {t_val} violated maximum principle [{t_inf}, {t0}]"
                );
            }
        }

        let xs: Vec<f64> = pd.ref_pos.iter().map(|p| p[0]).collect();
        let mut err_sq = 0.0f64;
        for (i, &x) in xs.iter().enumerate() {
            let t_exact = t_inf + (t0 - t_inf) * carslaw_jaeger_robin_1d(x, t_end, l, k, rho_c, h);
            let diff = th.temperature[i] - t_exact;
            err_sq += diff * diff;
        }
        let l2_rel = (err_sq / n as f64).sqrt() / (t0 - t_inf);
        RobinSlabRun {
            xs,
            temps: th.temperature.clone(),
            l2_rel,
        }
    }

    #[test]
    fn convective_layer_cools_slab_and_matches_carslaw_jaeger_robin() {
        let n = 50usize;
        let run = run_robin_slab_1d(n, 3.0 / n as f64);
        assert!(
            run.l2_rel < 0.025,
            "1-D convective cooling L2 rel error = {:.4} (expected < 0.025)",
            run.l2_rel
        );
    }

    /// delta-convergence of the `ConvectiveLayer` Robin BC at fixed `m = 3`:
    /// both the horizon and the layer depth (`= dx`) shrink with `n`, so the
    /// error against the local Carslaw & Jaeger solution should fall at first
    /// order. Band (set before running): strictly decreasing error and an
    /// observed order `>= 0.7` on every halving of `delta`.
    #[test]
    fn convective_layer_robin_converges_under_delta_refinement() {
        let ns = [25usize, 50, 100, 200];
        let errs: Vec<f64> = ns
            .iter()
            .map(|&n| run_robin_slab_1d(n, 3.0 / n as f64).l2_rel)
            .collect();
        for w in 0..ns.len() - 1 {
            let order = (errs[w] / errs[w + 1]).ln() / 2.0f64.ln();
            eprintln!(
                "ROBIN_DELTA_CONV m=3 n={} -> {}: L2 {:.4e} -> {:.4e}, order {order:.3}",
                ns[w],
                ns[w + 1],
                errs[w],
                errs[w + 1]
            );
            assert!(
                errs[w + 1] < errs[w] && order >= 0.7,
                "Robin delta-refinement n={} -> {}: L2 {:.4e} -> {:.4e} (order {order:.3}, need >= 0.7)",
                ns[w],
                ns[w + 1],
                errs[w],
                errs[w + 1]
            );
        }
    }

    /// m-convergence of the `ConvectiveLayer` Robin BC at fixed horizon
    /// `delta = 0.06`: `m = 3, 6, 12` against an `m = 24` reference, the
    /// reference linearly interpolated to the coarse points. At fixed `delta`
    /// the discrete PD solution converges to the *nonlocal* solution, not the
    /// local one, so this is a self-convergence check. Band (set before
    /// running): the RMS difference to `m = 24` strictly decreases with `m`,
    /// and every run stays within the 2.5% Carslaw & Jaeger band of the
    /// single-resolution test.
    #[test]
    fn convective_layer_robin_converges_under_m_refinement() {
        let delta = 0.06f64;
        let ms = [3usize, 6, 12];
        let fine = run_robin_slab_1d(24 * 50 / 3, delta);
        eprintln!("ROBIN_M_CONV delta={delta} m=24: L2 vs CJ {:.4e} (reference)", fine.l2_rel);
        let interp = |x: f64| -> f64 {
            let xs = &fine.xs;
            if x <= xs[0] {
                return fine.temps[0];
            }
            let j = xs.partition_point(|&xf| xf < x).min(xs.len() - 1);
            let w = (x - xs[j - 1]) / (xs[j] - xs[j - 1]);
            (1.0 - w) * fine.temps[j - 1] + w * fine.temps[j]
        };
        let mut prev = f64::INFINITY;
        for &m in &ms {
            let run = run_robin_slab_1d(m * 50 / 3, delta);
            let mut d_sq = 0.0f64;
            for (i, &x) in run.xs.iter().enumerate() {
                let d = run.temps[i] - interp(x);
                d_sq += d * d;
            }
            let self_diff = (d_sq / run.xs.len() as f64).sqrt() / 200.0;
            eprintln!(
                "ROBIN_M_CONV delta={delta} m={m}: L2 vs CJ {:.4e}, RMS diff vs m=24 {self_diff:.4e}",
                run.l2_rel
            );
            assert!(
                run.l2_rel < 0.025,
                "m={m}: L2 vs Carslaw-Jaeger {:.4e} (expected < 0.025)",
                run.l2_rel
            );
            assert!(
                self_diff < prev,
                "m={m}: diff vs m=24 {self_diff:.4e} did not decrease (previous {prev:.4e})"
            );
            prev = self_diff;
        }
    }

    /// Horizon-scaled `ConvectiveLayer` (`depth = delta / 3`, cell-overlap
    /// weighting, so `depth = dx` at `m = 3`) is `m`-consistent at fixed
    /// `delta = 0.06`, where the legacy `depth = dx` layer is not (its error
    /// against Carslaw & Jaeger grows to 2.6% at `m = 24`).
    ///
    /// Bands (chosen from a NumPy prototype of this same 1-D scheme, before
    /// this Rust test was run): every `m in {3, 4, 6, 12, 24}` stays within
    /// 1% L2 of Carslaw & Jaeger (the legacy layer fails this at `m = 12, 24`);
    /// and the RMS difference to the `m = 24` solution strictly decreases over
    /// `m = 3, 6, 12`.
    #[test]
    fn convective_layer_horizon_scaled_depth_is_m_consistent() {
        let delta = 0.06f64;
        let fine = run_robin_slab_1d_layer(24 * 50 / 3, delta, Some(1.0 / 3.0));
        eprintln!(
            "ROBIN_M_CONV_HS delta={delta} m=24: L2 vs CJ {:.4e}",
            fine.l2_rel
        );
        assert!(fine.l2_rel < 0.01, "m=24 L2 vs CJ {:.4e} (expected < 0.01)", fine.l2_rel);
        let interp = |x: f64| -> f64 {
            let xs = &fine.xs;
            if x <= xs[0] {
                return fine.temps[0];
            }
            let j = xs.partition_point(|&xf| xf < x).min(xs.len() - 1);
            let w = (x - xs[j - 1]) / (xs[j] - xs[j - 1]);
            (1.0 - w) * fine.temps[j - 1] + w * fine.temps[j]
        };
        let mut prev = f64::INFINITY;
        for &m in &[3usize, 4, 6, 12] {
            let run = run_robin_slab_1d_layer(m * 50 / 3, delta, Some(1.0 / 3.0));
            let mut d_sq = 0.0f64;
            for (i, &x) in run.xs.iter().enumerate() {
                let d = run.temps[i] - interp(x);
                d_sq += d * d;
            }
            let self_diff = (d_sq / run.xs.len() as f64).sqrt() / 200.0;
            eprintln!(
                "ROBIN_M_CONV_HS delta={delta} m={m}: L2 vs CJ {:.4e}, RMS diff vs m=24 {self_diff:.4e}",
                run.l2_rel
            );
            assert!(
                run.l2_rel < 0.01,
                "m={m}: L2 vs Carslaw-Jaeger {:.4e} (expected < 0.01)",
                run.l2_rel
            );
            if m != 4 {
                assert!(
                    self_diff < prev,
                    "m={m}: diff vs m=24 {self_diff:.4e} did not decrease (previous {prev:.4e})"
                );
                prev = self_diff;
            }
        }
    }

    /// delta-convergence of the horizon-scaled layer (`depth = delta / 3`) at
    /// fixed `m = 4`, where `depth = 4 dx / 3` is not a whole number of planes
    /// and only the cell-overlap weighting keeps the sink conservative. Band:
    /// strictly decreasing error and observed order `>= 0.7` per halving.
    #[test]
    fn convective_layer_horizon_scaled_depth_converges_under_delta_refinement() {
        let ns = [25usize, 50, 100, 200];
        let errs: Vec<f64> = ns
            .iter()
            .map(|&n| run_robin_slab_1d_layer(n, 4.0 / n as f64, Some(1.0 / 3.0)).l2_rel)
            .collect();
        for w in 0..ns.len() - 1 {
            let order = (errs[w] / errs[w + 1]).ln() / 2.0f64.ln();
            eprintln!(
                "ROBIN_DELTA_CONV_HS m=4 n={} -> {}: L2 {:.4e} -> {:.4e}, order {order:.3}",
                ns[w],
                ns[w + 1],
                errs[w],
                errs[w + 1]
            );
            assert!(
                errs[w + 1] < errs[w] && order >= 0.7,
                "horizon-scaled Robin delta-refinement n={} -> {}: order {order:.3}",
                ns[w],
                ns[w + 1]
            );
        }
    }
}
