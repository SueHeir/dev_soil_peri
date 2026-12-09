//! Bond-based peridynamic heat conduction with thermo-mechanical and eigenstrain coupling.
//!
//! This crate provides an application-neutral implementation of nonlocal
//! bond-based peridynamic heat conduction coupled to isotropic thermal strain
//! and prescribed eigenstrain, together with GRASS plugins wired onto the SOIL
//! substrate:
//!
//! - **Heat conduction**:
//!   `rho * c * (dT/dt) = integral_{H_x} kappa(xi) * (T(x') - T(x)) / |xi| dV_{x'} + q(x)`
//!   with temperature-dependent per-point conductivity ([`kernel::ConductivityLaw`])
//!   combined pairwise via harmonic mean ([`kernel::harmonic_conductivity`]).
//!   Primary sources: Bobaru, F. & Duangpanya, M. (2010), "The peridynamic formulation
//!   for transient heat conduction", *Int. J. Heat Mass Transf.* 53(19-20), 4047-4059,
//!   doi:10.1016/j.ijheatmasstransfer.2010.05.024, and Bobaru, F. & Duangpanya, M.
//!   (2012), "A peridynamic formulation for transient heat conduction in bodies with
//!   evolving discontinuities", *J. Comput. Phys.* 231(7), 2764-2785,
//!   doi:10.1016/j.jcp.2011.12.017 (`1/|xi|^2` formulation); Oterkus, S., Madenci, E.
//!   & Agwai, A. (2014), "Peridynamic thermal diffusion", *J. Comput. Phys.* 265,
//!   71-96, doi:10.1016/j.jcp.2014.01.027 (`1/|xi|` formulation implemented in
//!   [`kernel`]).
//! - **Boundary conditions**: nonlocal volumetric fixed-temperature layers
//!   ([`boundary::FixedLayer`]), volumetric inward heat-flux layers
//!   ([`boundary::FluxLayer`]), and axis-wise surface correction
//!   ([`boundary::correction_factors`], [`boundary::bond_correction`])
//!   (Oterkus, S., Madenci, E. & Agwai, A., 2014, *J. Comput. Phys.* 265, 71-96,
//!   doi:10.1016/j.jcp.2014.01.027).
//! - **Thermo-mechanical and eigenstrain coupling**: isotropic thermal bond stretch
//!   `s_th = alpha * (dT_i + dT_j) / 2` plus prescribed isotropic eigenstrain
//!   `s_eig = (eig_i + eig_j) / 2` (configured statically or via [`EigenstrainHook`]),
//!   wired into ordinary state-based ([`PeriThermoMechPlugin`]) and bond-based
//!   ([`PeriBondThermoMechPlugin`]) mechanics (Oterkus, S., Madenci, E. & Agwai, A.,
//!   2014, "Fully coupled peridynamic thermomechanics", *J. Mech. Phys. Solids* 64,
//!   1-23, doi:10.1016/j.jmps.2013.10.011).
//!
//! Modules:
//! - [`kernel`]: micro-conductivity kernels, `ConductivityLaw`, and pairwise heat flux evaluation.
//! - [`ortho`]: 3-D orthotropic directional bond micro-conductivity, axis-wise orthotropic
//!   surface correction, and orthotropic bond heat-rate evaluation.
//! - [`boundary`]: nonlocal thermal boundary layers (`FixedLayer`, `FluxLayer`) and surface correction.
//! - [`coupling`]: thermal strain, eigenstrain, and thermo-mechanical coupling utilities.
//! - [`plugin`]: heat conduction plugin (`PeriThermalPlugin`), per-point `AtomData`
//!   (`PeriThermalAtom`), `[peri_thermal]` config (`ThermalConfig`), [`EigenstrainHook`],
//!   and explicit forward-Euler heat update systems.
//! - [`thermo_mech`]: thermo-mechanical and eigenstrain force-path wiring
//!   (`PeriThermoMechPlugin`, `PeriBondThermoMechPlugin`), additive and single-pass
//!   force kernels, and virial Cauchy stress helpers.

#![forbid(unsafe_code)]

pub mod boundary;
pub mod coupling;
pub mod kernel;
pub mod ortho;
pub mod plugin;
pub mod thermo_mech;

pub use boundary::{
    ConvectiveLayer, FixedLayer, FixedLayerMode, FixedLayerTable, FluxLayer, RadialFixedLayer,
    Side, NO_MIRROR,
};
pub use kernel::{ConductivityLaw, Dim};
pub use ortho::{
    ortho_bond_correction_in_frame, ortho_bond_heat_rate, ortho_bond_heat_rate_in_frame,
    ortho_correction_factors, ortho_correction_factors_in_frame, ortho_effective_conductivity,
    ortho_effective_conductivity_tensor, ortho_heat_rate_density,
    ortho_heat_rate_density_in_frame, ortho_micro_conductivity, ortho_micro_conductivity_in_frame,
    ortho_pair_micro_conductivity, ortho_pair_micro_conductivity_in_frame, ortho_stable_dt,
    ortho_stable_dt_in_frame, update_ortho_conductivity_from_temperature,
    update_ortho_conductivity_from_temperature_by_type, OrthoFrame, OrthoFrameNeighbor,
    OrthoNeighbor, OrthotropicConductivity, OrthotropicConductivityLaw,
};
pub use plugin::{
    build_thermal_families, compute_heat_rates, compute_min_stable_dt, compute_thermal_energy,
    init_thermal_fields, integrate_temperature, integrate_temperature_with_flux,
    integrate_temperature_with_table, integrate_temperature_with_table_and_convection,
    plane_crossing_heat_flux,
    plane_crossing_heat_flux_in_domain, resolve_material_conductivity_laws,
    resolve_material_ortho_conductivity_laws, resolve_material_ortho_frames,
    set_thermal_frame_field, set_thermal_point_frame,
    thermal_apply_fixed_layers_post_integrate, thermal_ghost_sync, thermal_heat_rate,
    thermal_integrate, thermal_rebuild_fixed_layers, thermal_update_properties,
    update_conductivity_from_temperature, update_conductivity_from_temperature_by_type,
    update_thermal_conductivity, EigenstrainCallback, EigenstrainHook, MaterialConductivityLaw,
    MaterialOrthotropicConductivityLaw, PeriThermalAtom, PeriThermalPlugin, PeriThermalState,
    ThermalConfig, ThermalTagIndex, BOND_INTACT,
};
pub use thermo_mech::{
    bond_thermal_force_on_point, bond_thermal_force_on_point_in_domain,
    bond_thermal_mechanical_force, bond_thermo_virial_stress_on_point,
    bond_thermo_virial_stress_on_point_with_partial_volume, compute_inelastic_dilatation,
    compute_inelastic_dilatation_in_domain, compute_thermo_state_dilatation,
    state_thermal_force_on_point, state_thermal_force_on_point_in_domain,
    state_thermal_mechanical_force, state_thermo_virial_stress_on_point,
    state_thermo_virial_stress_on_point_in_domain, sync_state_thermal_stretch,
    thermal_inelastic_dilatation, thermal_inelastic_ghost_sync,
    thermo_bond_force_and_breakage_on_point_in_domain,
    thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume,
    thermo_bond_force_on_point, thermo_state_force_on_point, PeriBondThermoMechPlugin,
    PeriThermoMechPlugin,
};
