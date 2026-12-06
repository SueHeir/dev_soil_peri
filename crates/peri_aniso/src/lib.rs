//! Anisotropic bond-based peridynamics with direction-dependent micromodulus
//! laws and effective-stiffness evaluation.
//!
//! In linearised bond-based peridynamics (Silling, S. A., 2000, "Reformulation
//! of elasticity theory for discontinuities and long-range forces",
//! *J. Mech. Phys. Solids* 48(1), 175-209, doi:10.1016/S0022-5096(99)00029-0),
//! a bond with reference vector `xi` (length `|xi| <= delta` and unit direction
//! `n = xi / |xi|`) and relative displacement `eta` exerts a pairwise force
//! density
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
//!   direction-dependent micromodulus laws (Oterkus, E. & Madenci, E., 2012,
//!   "Peridynamic analysis of fiber-reinforced composite materials",
//!   *J. Mech. Mater. Struct.* 7(1), 45-84, doi:10.2140/jomms.2012.7.45;
//!   Hu, W., Ha, Y. D. & Bobaru, F., 2012, "Peridynamic model for dynamic
//!   fracture in unidirectional fiber-reinforced composites", *Comput. Methods
//!   Appl. Mech. Eng.* 217-220, 247-261, doi:10.1016/j.cma.2012.01.016).
//! - [`effective`]: evaluation of the homogenised effective elasticity tensor
//!   from a micromodulus law and bond-horizon weighting (Ghajari, M., Iannucci,
//!   L. & Curtis, P., 2014, "A peridynamic material model for the analysis of
//!   dynamic crack propagation in orthotropic media", *Comput. Methods Appl.
//!   Mech. Eng.* 276, 431-452, doi:10.1016/j.cma.2014.04.002).

#![forbid(unsafe_code)]

pub mod effective;
pub mod micromodulus;
pub mod plugin;

pub use plugin::{
    aniso_bond_force, aniso_force_on_point, aniso_strain_energy_density_on_point,
    init_aniso_material_table, reference_bond_vector, AnisoConfig, AnisoMaterial, AnisoMaterialDef,
    AnisoMaterialTable, DirectionalLawConfig, PeriAnisoDataPlugin, PeriAnisoPlugin,
};
