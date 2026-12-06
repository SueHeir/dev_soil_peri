//! Non-ordinary state-based (correspondence) peridynamics with zero-energy-mode
//! stabilization.
//!
//! # Model Overview
//!
//! In correspondence peridynamics (Silling, Epton, Weckner, Xu, and Askari, 2007,
//! *Peridynamic States and Constitutive Modeling*, Journal of Elasticity 88(2), 151–184),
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
//! (Littlewood, 2010, *Proc. ASME IMECE2010*, IMECE2010-40621, pp. 209–217;
//! Silling, 2017, *Comput. Methods Appl. Mech. Engrg.* 322, 42–57, Sec. 4).
//!
//! Supported constitutive models:
//! - [`neo_hookean::NeoHookean`]: isotropic compressible neo-Hookean hyperelasticity
//!   (default when `[peri_corr.transversely_isotropic]` is omitted).
//! - [`transversely_isotropic::TransverselyIsotropic`]: 5-constant transversely
//!   isotropic Saint-Venant–Kirchhoff hyperelasticity evaluated with a per-point
//!   material direction field [`PeriCorrAtom::direction`], and its
//!   [`ConstitutiveLaw`]-implementing adapter [`OrientedTransverselyIsotropic`].

#![forbid(unsafe_code)]

pub mod constitutive;
pub mod tensor;
pub mod shape;
pub mod neo_hookean;
pub mod transversely_isotropic;
pub mod force_state;
pub mod plugin;

pub use constitutive::ConstitutiveLaw;
pub use neo_hookean::NeoHookean;
pub use plugin::{
    build_corr_families, cell_spacing, compute_kinematics_and_stress,
    compute_kinematics_and_stress_by_point, compute_kinematics_and_stress_with,
    corr_force_on_point, corr_ghost_sync, corr_kinematics_and_stress, correspondence_force,
    flat_to_mat3, mat3_to_flat, set_corr_direction_field, set_corr_point_direction, tag_index_map,
    CorrConfig, CorrInfluenceFn, PartialVolumeScheme, PeriCorrAtom, PeriCorrDataPlugin,
    PeriCorrPlugin, TagIndex, TransverselyIsotropicConfig, BOND_INTACT,
    DEFAULT_STABILISATION_COEFF,
};
pub use transversely_isotropic::{
    normalise_direction, OrientedTransverselyIsotropic, TransverselyIsotropic,
    TransverselyIsotropicWaveSpeeds,
};
