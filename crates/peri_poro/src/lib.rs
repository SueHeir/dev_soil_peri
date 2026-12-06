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
//! - **Boundary conditions** (`boundary`): reusable nonlocal pore-pressure
//!   collar plugins — planar Dirichlet collars ([`PlanarDirichletCollarPlugin`])
//!   and Oterkus–Madenci–Agwai (2014) odd/even reflection mirror collars
//!   ([`MirrorCollarPlugin`]).
//! - **Plugin wiring** (`plugin`): GRASS plugins ([`PeriPoroPlugin`],
//!   [`PeriPoroDarcyOnlyPlugin`], [`PeriPoroDataPlugin`]), per-point SOIL
//!   `AtomData` ([`PeriPoroAtom`]), and `[peri_poro]` configuration
//!   ([`PoroConfig`]) coupled to `peri_state`.

#![forbid(unsafe_code)]

pub mod boundary;
pub mod darcy;
pub mod effective_stress;
pub mod permeability;
pub mod plugin;

pub use boundary::{
    apply_mirror_collar_pairs, apply_planar_dirichlet_collars, build_mirror_collar_pairs,
    enforce_mirror_collar_bc, setup_mirror_collar_bc, setup_planar_dirichlet_collars, CollarSide,
    MirrorCollarConfig, MirrorCollarPlugin, MirrorCollarState, MirrorFaceBc, MirrorPair,
    PlanarDirichletCollar, PlanarDirichletCollarConfig, PlanarDirichletCollarPlugin,
};
pub use darcy::Dim;
pub use permeability::PermeabilityLaw;
pub use plugin::{
    build_poro_mobility_norm, compute_bulk_discrete_moment, compute_poro_forces,
    compute_stable_dt, discrete_moment_on_point, init_poro_fields, init_poro_mobility_norm,
    poro_darcy_update, poro_effective_stress_force, poro_force_on_point, poro_update_mobility,
    step_darcy_pressure, update_poro_mobility, MobilityNormalization, PeriPoroAtom,
    PeriPoroDarcyOnlyPlugin, PeriPoroDataPlugin, PeriPoroPlugin, PeriPoroState, PoroConfig,
};
