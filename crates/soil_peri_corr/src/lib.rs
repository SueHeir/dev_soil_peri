//! Non-ordinary state-based (correspondence) peridynamics with zero-energy-mode
//! stabilization.
//!
//! # Model Overview
//!
//! In correspondence peridynamics (Silling, S. A., Epton, M., Weckner, O., Xu, J.,
//! & Askari, E., 2007, "Peridynamic States and Constitutive Modeling",
//! *Journal of Elasticity* 88(2), 151-184, doi:10.1007/s10659-007-9125-1),
//! an approximate deformation gradient `F` is constructed at each material point from
//! the nonlocal shape tensor `K` and the deformed bond state `Y`:
//!
//! ```text
//! K = sum_j w(|xi_j|) (xi_j (x) xi_j) V_j
//! F = [sum_j w(|xi_j|) (Y_j (x) xi_j) V_j] K^{-1}
//! ```
//!
//! A classical continuum constitutive law maps `F` to the first Piola–Kirchhoff stress
//! tensor `P(F)`, which is mapped back to the peridynamic force density state:
//!
//! ```text
//! T_corr<xi_j> = w(|xi_j|) P(F) K^{-1} xi_j
//! ```
//!
//! Because the correspondence map has a nontrivial nullspace of non-uniform deformation
//! modes (zero-energy / hourglass modes), an additional stabilization force state is
//! superposed to penalize deviations from the homogeneous deformation `F xi_j`
//! (Littlewood, D. J., 2010, "Simulation of Dynamic Fracture Using Peridynamics,
//! Finite Element Modeling, and Contact", *Proc. ASME IMECE 2010*, Vol. 9,
//! pp. 209-217, doi:10.1115/IMECE2010-40621; Silling, S. A., 2017, "Stability of
//! peridynamic correspondence material models and their particle discretizations",
//! *Comput. Methods Appl. Mech. Eng.* 322, 42-57, doi:10.1016/j.cma.2017.03.043,
//! Section 4).
//!
//! Supported constitutive models:
//! - [`neo_hookean::NeoHookean`]: isotropic compressible neo-Hookean hyperelasticity
//!   (default when `[peri_corr.transversely_isotropic]` is omitted).
//! - [`transversely_isotropic::TransverselyIsotropic`]: 5-constant transversely
//!   isotropic Saint-Venant–Kirchhoff hyperelasticity evaluated with a per-point
//!   material direction field [`PeriCorrAtom::direction`], and its
//!   [`ConstitutiveLaw`]-implementing adapter [`OrientedTransverselyIsotropic`].
//! - [`orthotropic::Orthotropic`]: general 9-constant orthotropic
//!   Saint-Venant–Kirchhoff hyperelasticity evaluated with a per-point
//!   right-handed orthonormal frame (`PeriCorrAtom::direction`,
//!   `PeriCorrAtom::direction2`), registered in [`ConstitutiveLawRegistry`]
//!   as `"orthotropic"`, and its [`ConstitutiveLaw`]-implementing adapter
//!   [`OrientedOrthotropic`].

#![forbid(unsafe_code)]

pub mod constitutive;
pub mod cundall_relax;
pub mod diagnostics;
pub mod tensor;
pub mod shape;
pub mod neo_hookean;
pub mod orthotropic;
pub mod transversely_isotropic;
pub mod force_state;
pub mod plugin;
pub mod roller_symmetry;
pub mod traction;

pub use constitutive::ConstitutiveLaw;
pub use cundall_relax::{
    cundall_relax_step, cundall_update, kinetic_energy_soa, zero_velocities_soa,
    CundallRelaxConfig, CundallRelaxPlugin, CundallRelaxState, CUNDALL_RELAX_LABEL,
    DEFAULT_CUNDALL_TOML_SECTION,
};
pub use diagnostics::{
    cauchy_from_f_and_pk1, corr_interior_mask, InteriorMask, DEFAULT_INTERIOR_SLACK,
};
pub use neo_hookean::NeoHookean;
pub use orthotropic::{frame_axes, orthonormalize_frame, OrientedOrthotropic, Orthotropic};
pub use plugin::{
    build_corr_families, cell_spacing, cell_spacing_for_dim, compute_kinematics_and_stress,
    compute_kinematics_and_stress_by_point, compute_kinematics_and_stress_by_point_frame,
    compute_kinematics_and_stress_with, compute_kinematics_and_stress_with_laws,
    corr_force_on_point, corr_force_on_point_with_laws, corr_ghost_sync,
    corr_kinematics_and_stress, correspondence_force, flat_to_mat3, init_corr_material_laws,
    mat3_to_flat, set_corr_direction_field, set_corr_frame_field, set_corr_point_direction,
    set_corr_point_frame, tag_index_map, ConstitutiveLawFactory, ConstitutiveLawRegistry,
    CorrConfig, CorrInfluenceFn, CorrMaterialDef, CorrMaterialLaws, InvertedPointsIgnored,
    PartialVolumeScheme, PeriCorrAtom, PeriCorrDataPlugin, PeriCorrPlugin, ResolvedLaw, TagIndex,
    TransverselyIsotropicConfig, BOND_INTACT, DEFAULT_CONSTITUTIVE_LAW,
    DEFAULT_STABILISATION_COEFF, ORTHOTROPIC_CONSTITUTIVE_LAW,
};
pub use roller_symmetry::{
    apply_roller_symmetry_on_plane_soa, apply_roller_symmetry_pairs_soa,
    apply_roller_symmetry_remote_soa, build_local_roller_pairs, pack_partner_positions_soa,
    roller_symmetry_apply_system, roller_symmetry_post_force_system,
    zero_roller_collar_forces_soa, RollerSymmetryCollarConfig, RollerSymmetryCollarPlugin,
    RollerSymmetryCollarState, RollerSymmetryPlane, RollerSymmetrySide,
    DEFAULT_ROLLER_SYMMETRY_TOML_SECTION, ROLLER_SYMMETRY_APPLY_LABEL,
    ROLLER_SYMMETRY_GHOST_SYNC_LABEL, ROLLER_SYMMETRY_POST_FORCE_LABEL,
};
pub use traction::{
    apply_traction_layer, apply_traction_layers, apply_traction_layers_system, TractionLayer,
    TractionLayerConfig, TractionLayerPlugin, TractionLayerState, TractionSide,
    DEFAULT_TRACTION_TOML_SECTION, TRACTION_LAYER_APPLY_LABEL,
};
pub use transversely_isotropic::{
    normalise_direction, OrientedTransverselyIsotropic, TransverselyIsotropic,
    TransverselyIsotropicWaveSpeeds,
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
            crate::roller_symmetry::tests::untruncated_2delta_collar_recovers_exact_f_and_zero_force_at_plane,
            crate::roller_symmetry::tests::half_domain_with_roller_collar_matches_full_symmetric_domain,
        ]);
    }
}
