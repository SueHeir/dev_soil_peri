//! Bond-based peridynamic heat conduction with thermal strain coupling.
//!
//! This crate provides an application-neutral implementation of nonlocal
//! bond-based peridynamic heat conduction coupled to isotropic thermal strain,
//! together with a GRASS [`PeriThermalPlugin`](plugin::PeriThermalPlugin) wired
//! onto the SOIL substrate:
//!
//! - **Heat conduction**:
//!   `rho * c * (dT/dt) = integral_{H_x} kappa(xi) * (T(x') - T(x)) / |xi|^p dV_{x'} + q(x)`
//!   where `xi = x' - x` is the bond vector, `H_x` is the horizon neighborhood,
//!   `kappa(xi)` is the micro-conductivity kernel, and `q(x)` is a volumetric heat source.
//!   Primary sources: Bobaru, F. & Duangpanya, M. (2010), "The peridynamic formulation
//!   for transient heat conduction", *Int. J. Heat Mass Transf.* 53(19-20), 4047-4059,
//!   doi:10.1016/j.ijheatmasstransfer.2010.05.024 (`p = 2` formulation);
//!   Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic thermal diffusion",
//!   *J. Comput. Phys.* 265, 71-96, doi:10.1016/j.jcp.2014.01.027 (`p = 1` formulation
//!   implemented in [`kernel`]).
//! - **Boundary conditions**: nonlocal volumetric temperature boundary layers
//!   ([`boundary::FixedLayer`]) and axis-wise surface correction
//!   ([`boundary::correction_factors`], [`boundary::bond_correction`]).
//! - **Thermal strain coupling**: isotropic thermal bond stretch
//!   `s_th = alpha * (T_avg - T_ref)` coupling the temperature field to mechanical
//!   bond deformation.
//!   Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Fully coupled
//!   peridynamic thermomechanics", *J. Mech. Phys. Solids* 64, 1-23,
//!   doi:10.1016/j.jmps.2013.10.011.
//!
//! Modules:
//! - [`kernel`]: micro-conductivity kernels and pairwise heat flux evaluation.
//! - [`boundary`]: nonlocal thermal boundary conditions and surface correction.
//! - [`coupling`]: thermal strain and thermo-mechanical coupling utilities.
//! - [`plugin`]: GRASS plugin (`PeriThermalPlugin`, `PeriThermalDataPlugin`),
//!   per-point `AtomData` (`PeriThermalAtom`), `[peri_thermal]` config
//!   (`ThermalConfig`), and explicit forward-Euler heat update systems.
//! - [`thermo_mech`]: thermo-mechanical coupling kernels and plugins
//!   (`PeriThermalBondCouplingPlugin`, `PeriThermalStateCouplingPlugin`) wiring
//!   [`coupling`] into the bond-based and ordinary state-based (LPS) force paths.

#![forbid(unsafe_code)]

pub mod boundary;
pub mod coupling;
pub mod kernel;
pub mod plugin;
pub mod thermo_mech;

pub use plugin::{
    build_thermal_families, compute_heat_rates, compute_min_stable_dt, compute_thermal_energy,
    init_thermal_fields, integrate_temperature, thermal_ghost_sync, thermal_heat_rate,
    thermal_integrate, PeriThermalAtom, PeriThermalDataPlugin, PeriThermalPlugin,
    PeriThermalState, ThermalConfig, ThermalTagIndex, BOND_INTACT,
};
pub use thermo_mech::{
    bond_thermal_force_on_point, bond_thermo_virial_stress_on_point, compute_bond_thermal_forces,
    compute_state_thermal_forces, compute_thermal_dilatation, compute_thermo_state_dilatation,
    state_thermal_force_on_point, state_thermo_virial_stress_on_point, thermal_bond_force,
    thermal_state_dilatation, thermal_state_force, thermo_bond_force_on_point,
    thermo_state_force_on_point, PeriThermalBondCouplingPlugin, PeriThermalStateCouplingPlugin,
};
