//! Nonlocal peridynamic poroelasticity for `dev_soil_peri`.
//!
//! This crate models nonlocal pore-pressure diffusion (Darcy flow) coupled to
//! ordinary state-based peridynamic mechanics through Biot effective stress:
//!
//! - **Darcy diffusion** (`darcy`): nonlocal fluid mass balance and Darcy
//!   specific-discharge flux driven by pairwise pore-pressure differences over
//!   a horizon neighborhood (Katiyar, A., Foster, J. T., Ouchi, H. & Sharma,
//!   M. M., 2014, "A peridynamic formulation of pressure driven convective
//!   fluid transport in porous media", *J. Comput. Phys.* 261, 209-229,
//!   doi:10.1016/j.jcp.2013.12.039; Oterkus, S., Madenci, E. & Agwai, A.,
//!   2014, "Peridynamic thermal diffusion", *J. Comput. Phys.* 265, 71-96,
//!   doi:10.1016/j.jcp.2014.01.027; Jabakhanji, R. & Mohtar, R. H., 2015, "A
//!   peridynamic model of flow in porous media", *Adv. Water Resour.* 78,
//!   22-35, doi:10.1016/j.advwatres.2015.01.014).
//! - **Biot effective stress** (`effective_stress`): hydro-mechanical coupling
//!   relating total stress, effective stress, Biot coefficient `alpha`, and
//!   pore pressure `p`, `sigma = sigma' - alpha * p * I`
//!   (Biot, M. A., 1941, "General Theory of Three-Dimensional Consolidation",
//!   *J. Appl. Phys.* 12(2), 155-164, doi:10.1063/1.1712886; Ouchi, H.,
//!   Katiyar, A., York, J., Foster, J. T. & Sharma, M. M., 2015, *Comput.
//!   Mech.* 55(3), 561-576, doi:10.1007/s00466-015-1123-8; Oterkus, S.,
//!   Madenci, E. & Oterkus, E., 2017, *Eng. Geol.* 225, 19-28,
//!   doi:10.1016/j.enggeo.2017.02.001).
//! - **Permeability** (`permeability`): isotropic and volumetric-strain-dependent
//!   permeability models for porous media (Carman, P. C., 1937, *Trans. Inst.
//!   Chem. Eng.* 15, 150-166, reprint doi:10.1016/S0263-8762(97)80003-2;
//!   David, C., Wong, T.-F., Zhu, W. & Zhang, J., 1994, *Pure Appl. Geophys.*
//!   143(1-3), 425-456, doi:10.1007/BF00874337; Coussy, O., 2004,
//!   *Poromechanics*, Wiley, doi:10.1002/0470092718).
//! - **Boundary conditions** (`boundary`): reusable nonlocal pore-pressure
//!   collar plugins — planar Dirichlet collars ([`PlanarDirichletCollarPlugin`])
//!   and Oterkus–Madenci–Agwai (2014) odd/even reflection mirror collars
//!   ([`MirrorCollarPlugin`]).
//! - **Slice/collar indexing & ghost sync** (`slices`): flat CSR/SoA planar
//!   slice indexing ([`SliceTable`], [`ColumnSlices`], [`SlabSlices`]) and
//!   single-process periodic ghost-synchronization helpers
//!   ([`PeriodicGhostMap`]).
//! - **Fixed-stress mechanical equilibrium** (`fixed_stress`): allocation-free
//!   discrete `soil_peri_state` LPS stiffness solvers ([`SliceStiffnessSolver`],
//!   [`SlabStiffnessSolver`]) and point-wise nonlocal operators.
//! - **1-D oedometer equilibration** (`oedometer`): uniaxial kinematics,
//!   single/double-drained hydraulic BCs, centerline dilatation projection,
//!   and allocation-free QuickMin equilibration
//!   ([`equilibrate_oedometer_quickmin`]).
//! - **Plugin wiring & coupling resources** (`plugin`): GRASS plugins
//!   ([`PeriPoroPlugin`], [`PeriPoroDarcyOnlyPlugin`], [`PeriPoroDataPlugin`]),
//!   per-point SOIL `AtomData` ([`PeriPoroAtom`]), `[peri_poro]` configuration
//!   ([`PoroConfig`]), and coupling-readable GRASS resources
//!   ([`PorePressureField`], [`FluidFluxField`]).

#![forbid(unsafe_code)]

pub mod boundary;
pub mod darcy;
pub mod effective_stress;
pub mod fixed_stress;
pub mod oedometer;
pub mod permeability;
pub mod plugin;
pub mod slices;

pub use boundary::{
    apply_mirror_collar_pairs, apply_planar_dirichlet_collars, build_mirror_collar_pairs,
    build_mirror_collar_pairs_for_dim, enforce_mirror_collar_bc, setup_mirror_collar_bc,
    setup_planar_dirichlet_collars, CollarSide, MirrorCollarConfig, MirrorCollarPlugin,
    MirrorCollarState, MirrorFaceBc, MirrorPair, PlanarDirichletCollar,
    PlanarDirichletCollarConfig, PlanarDirichletCollarPlugin,
};
pub use darcy::Dim;
pub use fixed_stress::{
    dilatation_on_point_in_domain, eval_lps_slice_force, eval_slab_lps_response,
    flux_divergence_on_point, set_slab_kinematics, set_slice_displacement_and_dilatation,
    solve_slab_mechanical_equilibrium, solve_slice_mechanical_equilibrium,
    virial_sigma_zz_on_point, DenseLu, SlabEquilibriumWorkspace, SlabStiffnessSolver,
    SliceEquilibriumWorkspace, SliceStiffnessSolver,
};
pub use oedometer::{
    compute_oedometer_centerline_dilatation, enforce_oedometer_hydraulic_bcs,
    enforce_oedometer_kinematics, equilibrate_oedometer_quickmin, sync_oedometer_theta,
    OedometerDrainage, OedometerEquilibrationConfig, OedometerQuickMinWorkspace,
};
pub use permeability::PermeabilityLaw;
pub use slices::{
    sync_ghost_poro, sync_ghost_positions, sync_ghost_positions_scaled_axis, sync_ghost_theta,
    ColumnSlices, PeriodicGhostMap, SlabSlices, SliceTable,
};
pub use plugin::{
    apply_undrained_pressure, build_poro_mobility_norm, compute_bulk_discrete_moment,
    compute_fluid_flux_in_domain, compute_poro_forces, compute_poro_forces_in_domain,
    compute_stable_dt, compute_stable_dt_for_config, discrete_moment_on_point,
    effective_storage_on_point, fixed_stress_implicit_iteration, init_poro_fields,
    init_poro_mobility_norm, poro_darcy_update, poro_effective_stress_force, poro_force_on_point,
    poro_force_on_point_in_domain, poro_publish_coupling_fields, poro_update_mobility,
    publish_poro_coupling_fields, step_darcy_pressure, step_darcy_pressure_implicit,
    step_darcy_pressure_in_domain, update_poro_mobility, FluidFluxField, MobilityNormalization,
    PeriPoroAtom, PeriPoroDarcyOnlyPlugin, PeriPoroDataPlugin, PeriPoroPlugin, PeriPoroState,
    PorePressureField, PoroConfig, PoroCouplingScheme,
};
