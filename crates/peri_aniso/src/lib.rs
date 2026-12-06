//! Anisotropic bond-based peridynamics with direction-dependent micromodulus
//! laws and effective-stiffness evaluation.
//!
//! In linearised bond-based peridynamics (Silling, 2000, *J. Mech. Phys.
//! Solids*, 48(1), 175-209), a bond with reference vector `xi` (length
//! `|xi| <= delta` and unit direction `n = xi / |xi|`) and relative
//! displacement `eta` exerts a pairwise force density
//!
//! ```text
//! f(xi, eta) = c(n) * s * n,    s = (eta . n) / |xi|
//! ```
//!
//! (small-displacement form; the finite-deformation form uses
//! `s = (|xi + eta| - |xi|) / |xi|` with the deformed direction
//! `(xi + eta) / |xi + eta|`), and `c(n)` is the direction-dependent bond micromodulus. This crate
//! provides:
//!
//! - [`micromodulus`]: fiber/matrix and smooth transversely isotropic
//!   direction-dependent micromodulus laws (citation: to verify).
//! - [`effective`]: evaluation of the homogenised effective elasticity tensor
//!   from a micromodulus law and bond-horizon weighting (citation: to verify).

#![forbid(unsafe_code)]

pub mod effective;
pub mod micromodulus;
pub mod plugin;

pub use peri_state::{PartialVolumeScheme, SurfaceCorrection};
pub use plugin::{
    aniso_bond_force, aniso_force_on_point, aniso_force_on_point_with_options, aniso_ghost_sync,
    aniso_strain_energy_density_on_point, aniso_strain_energy_density_on_point_with_options,
    bond_surface_factor, build_aniso_families, init_aniso_material_table, reference_bond_vector,
    AnisoConfig, AnisoMaterial, AnisoMaterialDef, AnisoMaterialTable, DirectionalLawConfig,
    PeriAnisoAtom, PeriAnisoDataPlugin, PeriAnisoPlugin,
};
