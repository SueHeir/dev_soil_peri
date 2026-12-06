//! Bond-based peridynamic heat conduction with thermal strain coupling.
//!
//! This crate provides an application-neutral, pure-Rust (`std`-only, `f64`)
//! implementation of nonlocal bond-based peridynamic heat conduction coupled to
//! isotropic thermal strain:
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
//! - **Boundary conditions**: nonlocal volumetric temperature, flux, and convective
//!   boundary treatments applied over boundary layers.
//! - **Thermal strain coupling**: isotropic thermal bond stretch
//!   `s_th = alpha * (T_avg - T_ref)` coupling the temperature field to mechanical
//!   bond deformation.
//!   Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Fully coupled
//!   peridynamic thermomechanics", *J. Mech. Phys. Solids* 64, 1-23,
//!   doi:10.1016/j.jmps.2013.10.011.
//!
//! Modules:
//! - [`kernel`]: micro-conductivity kernels and pairwise heat flux evaluation.
//! - [`boundary`]: nonlocal thermal boundary conditions.
//! - [`coupling`]: thermal strain and thermo-mechanical coupling utilities.

#![forbid(unsafe_code)]

pub mod kernel;
pub mod boundary;
pub mod coupling;
