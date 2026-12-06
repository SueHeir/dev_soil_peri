//! Nonlocal peridynamic poroelasticity for `dev_soil_peri`.
//!
//! This crate models nonlocal pore-pressure diffusion (Darcy flow) coupled to
//! ordinary state-based peridynamic mechanics through Biot effective stress:
//!
//! - **Darcy diffusion** (`darcy`): nonlocal fluid mass balance driven by
//!   pairwise pore-pressure differences over a horizon neighborhood
//!   (citation: to verify).
//! - **Biot effective stress** (`effective_stress`): hydro-mechanical coupling
//!   relating total stress, effective stress, Biot coefficient `alpha`, and
//!   pore pressure `p`, `sigma = sigma' - alpha * p * I`
//!   (Biot, 1941, *General Theory of Three-Dimensional Consolidation*,
//!   J. Appl. Phys. 12(2), 155-164; nonlocal formulation citation: to verify).
//! - **Permeability** (`permeability`): isotropic and deformation-dependent
//!   permeability models for porous media (citation: to verify).

#![forbid(unsafe_code)]

pub mod darcy;
pub mod effective_stress;
pub mod permeability;
