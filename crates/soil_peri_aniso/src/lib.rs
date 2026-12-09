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
//!   direction-dependent micromodulus laws in the spirit of peridynamic
//!   composite-lamina bond-family models (Xu, J., Askari, A., Weckner, O. &
//!   Silling, S., 2008, "Peridynamic Analysis of Impact Damage in Composite
//!   Laminates", *J. Aerospace Eng.* 21(3), 187-194,
//!   doi:10.1061/(ASCE)0893-1321(2008)21:3(187); Oterkus, E. & Madenci, E.,
//!   2012, "Peridynamic analysis of fiber-reinforced composite materials",
//!   *J. Mech. Mater. Struct.* 7(1), 45-84, doi:10.2140/jomms.2012.7.45;
//!   Hu, W., Ha, Y. D. & Bobaru, F., 2012, "Peridynamic model for dynamic
//!   fracture in unidirectional fiber-reinforced composites", *Comput. Methods
//!   Appl. Mech. Eng.* 217-220, 247-261, doi:10.1016/j.cma.2012.01.016).
//! - [`effective`]: evaluation of the homogenised effective elasticity tensor
//!   from a micromodulus law and bond-horizon weighting via strain-energy
//!   equivalence (Silling, S. A., 2000, *J. Mech. Phys. Solids* 48(1), 175-209,
//!   doi:10.1016/S0022-5096(99)00029-0; Silling, S. A. & Askari, E., 2005,
//!   *Comput. Struct.* 83(17-18), 1526-1535,
//!   doi:10.1016/j.compstruc.2004.11.026; Ghajari, M., Iannucci, L. & Curtis,
//!   P., 2014, "A peridynamic material model for the analysis of dynamic crack
//!   propagation in orthotropic media", *Comput. Methods Appl. Mech. Eng.* 276,
//!   431-452, doi:10.1016/j.cma.2014.04.002).
//! - [`plugin`]: GRASS/SOIL plugin wiring with a per-point material direction
//!   field ([`PeriAnisoAtom`]) so the principal axis can vary spatially across
//!   a body.

#![forbid(unsafe_code)]

pub mod diagnostics;
pub mod effective;
pub mod micromodulus;
pub mod plugin;

pub use diagnostics::{
    aniso_virial_stress_on_point, aniso_virial_stress_on_point_with_options,
    aniso_virial_stress_on_point_with_options_for_dim, apply_affine, probe_voigt_stiffness,
    probe_voigt_stiffness_with_options, probe_voigt_stiffness_with_options_for_dim,
    voigt_stiffness_central_diff, voigt_to_tensor, VoigtStiffnessProbe,
};
pub use soil_peri_state::{PartialVolumeScheme, SurfaceCorrection};
pub use plugin::{
    aniso_bond_force, aniso_direction_ghost_sync, aniso_force_on_point,
    aniso_force_on_point_with_directions, aniso_force_on_point_with_options,
    aniso_force_on_point_with_options_for_dim, aniso_ghost_sync,
    aniso_strain_energy_density_on_point, aniso_strain_energy_density_on_point_with_directions,
    aniso_strain_energy_density_on_point_with_options,
    aniso_strain_energy_density_on_point_with_options_for_dim, bond_surface_factor,
    build_aniso_families, init_aniso_directions, init_aniso_material_table, reference_bond_vector,
    set_direction_field, set_point_direction, AnisoConfig, AnisoMaterial, AnisoMaterialDef,
    AnisoMaterialTable, DirectionalLawConfig, PeriAnisoAtom, PeriAnisoDataPlugin, PeriAnisoPlugin,
};

#[cfg(test)]
mod mpi_app_suite {
    /// The single `#[test]` in this binary that builds GRASS `App`s with
    /// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
    /// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
    /// `App`-driven test here as a case, not as its own `#[test]`.
    #[test]
    fn mpi_app_cases() {
        soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
            crate::plugin::tests::aniso_plugin_partial_volume_linear_is_dim_aware_in_1d_and_2d,
        ]);
    }
}
