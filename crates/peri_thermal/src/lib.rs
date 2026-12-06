//! Bond-based peridynamic heat conduction with thermal strain coupling.
//!
//! This crate provides an application-neutral, pure-Rust (`std`-only, `f64`)
//! implementation of nonlocal bond-based peridynamic heat conduction coupled to
//! isotropic thermal strain:
//!
//! - **Heat conduction**:
//!   `rho * c * (dT/dt) = integral_{H_x} kappa(xi) * (T(x') - T(x)) / |xi|^p dV_{x'} + q(x)`
//!   where `xi = x' - x` is the bond vector, `H_x` is the horizon neighborhood,
//!   `kappa(xi)` is the micro-conductivity kernel, and `q(x)` is a volumetric heat source
//!   (citation: to verify).
//! - **Boundary conditions**: nonlocal volumetric temperature, flux, and convective
//!   boundary treatments applied over boundary layers.
//! - **Thermal strain coupling**: isotropic thermal bond stretch
//!   `s_th = alpha * (T_avg - T_ref)` coupling the temperature field to mechanical
//!   bond deformation (citation: to verify).
//!
//! Modules:
//! - [`kernel`]: micro-conductivity kernels and pairwise heat flux evaluation.
//! - [`boundary`]: nonlocal thermal boundary conditions.
//! - [`coupling`]: thermal strain and thermo-mechanical coupling utilities.

#![forbid(unsafe_code)]

pub mod kernel;
pub mod boundary;
pub mod coupling;
