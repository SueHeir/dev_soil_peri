//! # dev_soil_peri — Peridynamic Off-lattice Nonlocal Deformation
//!
//! dev_soil_peri is a plugin-based simulation framework for **peridynamics (PD)** built
//! on the GRASS → SOIL stack. This umbrella crate re-exports every dev_soil_peri plugin
//! crate and provides convenience plugin groups so a complete simulation reads
//! in a few lines.
//!
//! # Quick start
//!
//! ```rust,ignore
//! use soil_peri_core::prelude::*;
//!
//! fn main() {
//!     let mut app = App::new();
//!     app.add_plugins(CorePlugins)
//!        .add_plugins(BondBasedDefaultPlugins);
//!     app.start();
//! }
//! ```
//!
//! The simulation reads its parameters from a TOML config file passed as a
//! command-line argument (e.g. `cargo run -- config.toml`). Every `[run]` stage
//! must set `dt`.
//!
//! # Plugin groups
//!
//! | Group | Purpose |
//! |---|---|
//! | [`CorePlugins`] | Infrastructure: input, communication, domain, neighbour lists, groups, run loop, output |
//! | [`BondBasedDefaultPlugins`] | Bond-based PD: point cloud, velocity-Verlet integration, nonlocal bond force with fracture |
//! | [`StateBasedDefaultPlugins`] | Ordinary state-based PD (linear peridynamic solid): point cloud, velocity-Verlet integration, LPS force at any Poisson's ratio |
//! | [`AnisoBondBasedDefaultPlugins`] | Anisotropic bond-based PD: point cloud, velocity-Verlet integration, direction-dependent micromodulus bond force |
//! | [`ThermalDefaultPlugins`] | Bond-based peridynamic heat conduction: point cloud, per-point thermal fields, explicit heat update, and `FixedLayer` boundaries |
//! | [`CorrespondenceDefaultPlugins`] | Non-ordinary state-based (correspondence) PD: point cloud, velocity-Verlet integration, neo-Hookean correspondence force with zero-energy-mode stabilisation |
//! | [`PoroelasticDefaultPlugins`] | Nonlocal poroelastic PD: point cloud, velocity-Verlet integration, ordinary state-based mechanics coupled with Biot effective stress and Darcy pore-pressure diffusion |
//!
//! Families come from SOIL's bins, so every group except [`CorePlugins`] leaves out its pair list
//! ([`SkipPairListPlugin`](soil_core::SkipPairListPlugin)). An app that also needs pairs declares
//! `"neighbor_list"` in `Plugin::requires` of the plugin that reads them.
//!
//! # Crate organisation
//!
//! | Crate | Description |
//! |---|---|
//! | [`soil_peri_atom`] | per-point PD data (`PeriAtom`), PD materials, lattice point-cloud generation |
//! | [`soil_peri_bond`] | bond-based PD: constant-micromodulus force, critical-stretch breakage, damage |
//! | [`soil_peri_state`] | ordinary state-based PD: linear peridynamic solid, arbitrary ν, partial volumes, surface correction |
//! | [`soil_peri_aniso`] | anisotropic bond-based PD: direction-dependent micromodulus laws and effective stiffness evaluation |
//! | [`soil_peri_thermal`] | bond-based peridynamic heat conduction: `PeriThermalPlugin`, `PeriThermalAtom`, `[peri_thermal]` config, `FixedLayer` boundaries, surface correction |
//! | [`soil_peri_corr`] | non-ordinary state-based (correspondence) PD: shape tensor, deformation gradient, neo-Hookean stress, zero-energy-mode stabilisation |
//! | [`soil_peri_poro`] | nonlocal poroelastic PD: Darcy pore-pressure diffusion, Biot effective stress coupling, strain-dependent permeability |
//! | [`soil_core`] | substrate: atoms, domain decomposition, communication, neighbour lists, bonds |
//! | [`soil_verlet`] | velocity-Verlet integration |
//! | [`soil_print`] | thermo output, dump files, restart |

// --- PD crates ---

/// Per-point PD data, materials, and reference point-cloud generation.
pub use soil_peri_atom;

/// Bond-based peridynamics: nonlocal pairwise force, fracture, damage.
pub use soil_peri_bond;

/// Ordinary state-based peridynamics: linear peridynamic solid at any
/// Poisson's ratio, partial volumes, surface correction.
pub use soil_peri_state;

/// Anisotropic bond-based peridynamics: direction-dependent micromodulus laws
/// and effective stiffness evaluation.
pub use soil_peri_aniso;

/// Bond-based peridynamic heat conduction with thermal strain coupling.
pub use soil_peri_thermal;

/// Non-ordinary state-based (correspondence) peridynamics with neo-Hookean
/// elasticity and zero-energy-mode stabilisation.
pub use soil_peri_corr;

/// Nonlocal peridynamic poroelasticity: Darcy pore-pressure diffusion coupled
/// to ordinary state-based mechanics via Biot effective stress.
pub use soil_peri_poro;

// --- Reusable relaxation & boundary-condition plugins ---

pub mod axial_collar;
pub mod crack_diag;
pub mod fire;
pub mod grip_layer;
pub mod notch;
pub mod quickmin;
pub mod sync_timestep;
pub mod viscous_damping;

// --- Infrastructure crates ---

/// Core simulation types: atoms, config, domain decomposition, communication, bonds.
pub use soil_core;

/// Velocity-Verlet time integration.
pub use soil_verlet;

/// Thermo output, dump files, and restart file I/O.
pub use soil_print;

use grass_app::prelude::*;

/// Core simulation infrastructure plugin group.
///
/// Includes, in registration order:
/// - [`InputPlugin`](soil_core::InputPlugin) — CLI parsing and TOML config loading
/// - [`CommunicationPlugin`](soil_core::CommunicationPlugin) — MPI / single-process backend
/// - [`DomainPlugin`](soil_core::DomainPlugin) — domain decomposition, PBC, shrink-wrap
/// - [`NeighborPlugin`](soil_core::NeighborPlugin) — bin-based neighbour lists
/// - [`GroupPlugin`](soil_core::GroupPlugin) — atom group definitions
/// - [`RunPlugin`](soil_core::RunPlugin) — run / cycle management
/// - [`PrintPlugin`](soil_print::PrintPlugin) — thermo, dump, restart output
///
/// Integration is **not** included here — use
/// [`BondBasedDefaultPlugins`], which adds velocity-Verlet automatically.
pub struct CorePlugins;

impl PluginGroup for CorePlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(|app: &mut App| {
                app.set_warning_fn(soil_core::verlet_schedule_warnings);
            })
            .add(soil_core::InputPlugin)
            .add(soil_core::CommunicationPlugin)
            .add(soil_core::DomainPlugin)
            .add(soil_core::NeighborPlugin)
            .add(soil_core::GroupPlugin)
            .add(soil_core::RunPlugin)
            .add(soil_print::PrintPlugin)
    }
}

/// Bond-based peridynamics plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](soil_peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](soil_peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`SyncTimestepPlugin`](sync_timestep::SyncTimestepPlugin) — each stage's `[run] dt`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`BondBasedPlugin`](soil_peri_bond::BondBasedPlugin) — family construction + nonlocal bond force
pub struct BondBasedDefaultPlugins;

impl PluginGroup for BondBasedDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_bond::BondBasedPlugin)
    }
}

/// Ordinary state-based peridynamics plugin group (linear peridynamic solid).
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](soil_peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](soil_peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`SyncTimestepPlugin`](sync_timestep::SyncTimestepPlugin) — each stage's `[run] dt`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`PeriStatePlugin`](soil_peri_state::PeriStatePlugin) — family + weighted volume + surface
///   correction, dilatation, mid-step ghost sync of the state, and the LPS force
///
/// Unlike [`BondBasedDefaultPlugins`] this is **not** restricted to ν = ¼:
/// `poisson_ratio` on each `[[dev_soil_peri.materials]]` entry is honoured,
/// and critical-stretch bond breakage (including thermal-stretch-aware
/// mechanical stretch) with damage and weighted-volume bookkeeping is active
/// whenever `critical_stretch` or `fracture_energy` is configured.
pub struct StateBasedDefaultPlugins;

impl PluginGroup for StateBasedDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_state::PeriStatePlugin)
    }
}

/// Anisotropic bond-based peridynamics plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](soil_peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](soil_peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`SyncTimestepPlugin`](sync_timestep::SyncTimestepPlugin) — each stage's `[run] dt`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`PeriAnisoPlugin`](soil_peri_aniso::PeriAnisoPlugin) — family construction + direction-dependent bond force
pub struct AnisoBondBasedDefaultPlugins;

impl PluginGroup for AnisoBondBasedDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_aniso::PeriAnisoPlugin)
    }
}

/// Bond-based peridynamic heat conduction plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](soil_peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](soil_peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`SyncTimestepPlugin`](sync_timestep::SyncTimestepPlugin) — each stage's `[run] dt`
/// - [`PeriThermalPlugin`](soil_peri_thermal::PeriThermalPlugin) — per-point thermal fields, family/surface correction, explicit heat update, `ConductivityLaw`, `FixedLayer`/`FluxLayer` boundaries, and `EigenstrainHook`
pub struct ThermalDefaultPlugins;

impl PluginGroup for ThermalDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_peri_thermal::PeriThermalPlugin)
    }
}

/// Coupled thermo-mechanical ordinary state-based peridynamics plugin group.
///
/// Includes `PeriAtomPlugin`, `PeriLatticePlugin`, `SyncTimestepPlugin`, `VelocityVerletPlugin`,
/// `PeriStatePlugin`, `PeriThermalPlugin`, and `PeriThermoMechPlugin`.
pub struct ThermoMechDefaultPlugins;

impl PluginGroup for ThermoMechDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_state::PeriStatePlugin)
            .add(soil_peri_thermal::PeriThermalPlugin)
            .add(soil_peri_thermal::PeriThermoMechPlugin)
    }
}

/// Coupled thermo-mechanical bond-based peridynamics plugin group.
///
/// Includes `PeriAtomPlugin`, `PeriLatticePlugin`, `SyncTimestepPlugin`, `VelocityVerletPlugin`,
/// `BondBasedPlugin`, `PeriThermalPlugin`, and `PeriBondThermoMechPlugin`.
pub struct BondThermoMechDefaultPlugins;

impl PluginGroup for BondThermoMechDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_bond::BondBasedPlugin)
            .add(soil_peri_thermal::PeriThermalPlugin)
            .add(soil_peri_thermal::PeriBondThermoMechPlugin)
    }
}

/// Non-ordinary state-based (correspondence) peridynamics plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](soil_peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](soil_peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`SyncTimestepPlugin`](sync_timestep::SyncTimestepPlugin) — each stage's `[run] dt`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`PeriCorrPlugin`](soil_peri_corr::PeriCorrPlugin) — reference family, shape tensor `K^{-1}`,
///   deformation gradient `F`, neo-Hookean Piola–Kirchhoff stress, mid-step ghost sync,
///   correspondence force, and zero-energy-mode stabilisation
pub struct CorrespondenceDefaultPlugins;

impl PluginGroup for CorrespondenceDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_corr::PeriCorrPlugin)
    }
}

/// Nonlocal poroelastic peridynamics plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](soil_peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](soil_peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`SyncTimestepPlugin`](sync_timestep::SyncTimestepPlugin) — each stage's `[run] dt`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`PeriStatePlugin`](soil_peri_state::PeriStatePlugin) — ordinary state-based mechanics (LPS)
/// - [`PeriPoroPlugin`](soil_peri_poro::PeriPoroPlugin) — Biot effective-stress coupling and explicit
///   nonlocal Darcy pore-pressure diffusion
pub struct PoroelasticDefaultPlugins;

impl PluginGroup for PoroelasticDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(soil_core::SkipPairListPlugin)
            .add(soil_peri_atom::PeriAtomPlugin)
            .add(soil_peri_atom::PeriLatticePlugin)
            .add(sync_timestep::SyncTimestepPlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(soil_peri_state::PeriStatePlugin)
            .add(soil_peri_poro::PeriPoroPlugin)
    }
}

/// The dev_soil_peri prelude — `use soil_peri_core::prelude::*;` for everything a typical
/// simulation needs.
pub mod prelude {
    // Plugin groups defined in this crate.
    pub use crate::{
        AnisoBondBasedDefaultPlugins, BondBasedDefaultPlugins, BondThermoMechDefaultPlugins,
        CorePlugins, CorrespondenceDefaultPlugins, PoroelasticDefaultPlugins,
        StateBasedDefaultPlugins, ThermalDefaultPlugins, ThermoMechDefaultPlugins,
    };

    // Relaxation and nonlocal boundary-condition plugins/helpers.
    pub use crate::axial_collar::{
        apply_axial_collar_bc, apply_axial_collars_system, axial_collar_reactions_system,
        collect_axial_collar_reactions, family_is_ready, free_point_max_force,
        init_axial_displacement, AxialCollarConfig, AxialCollarPlugin, AxialCollarState,
        AXIAL_COLLAR_APPLY_LABEL, AXIAL_COLLAR_REACTIONS_LABEL,
    };
    pub use crate::crack_diag::{
        analyze_cracks, analyze_cracks_mpi, analyze_cracks_soa, CrackDiagConfig,
        CrackDiagWorkspace, CrackMetrics,
    };
    pub use crate::fire::{
        fire_local_sums, fire_steer_velocities_soa, fire_step, fire_update,
        fire_zero_velocities_soa, FireConfig, FirePlugin, FireState, DEFAULT_FIRE_TOML_SECTION,
        FIRE_STEP_LABEL,
    };
    pub use crate::grip_layer::{
        clamp_grip_layers_soa, hold_grip_layers_system, GripLayerConfig, GripLayerPlugin,
        GripLayerState, GRIP_LAYER_APPLY_LABEL,
    };
    pub use crate::notch::{
        introduce_notch, introduce_notch_in_domain, introduce_state_notch_in_domain, PlanarNotch,
    };
    pub use crate::quickmin::{
        kinetic_energy, quickmin_quench, quickmin_zero_opposing_velocities, QuickminPlugin,
        QuickminState, QUICKMIN_QUENCH_LABEL,
    };
    pub use crate::sync_timestep::{
        apply_stage_timestep, check_timestep, record_step_timestep, sync_timestep,
        AdaptiveTimestep, SyncTimestepPlugin,
        SYNC_TIMESTEP_LABEL,
    };
    pub use crate::viscous_damping::{
        apply_viscous_damping_soa, apply_viscous_damping_system, ViscousDampingConfig,
        ViscousDampingPlugin, ViscousDampingState, DEFAULT_VISCOUS_DAMPING_TOML_SECTION,
        VISCOUS_DAMPING_APPLY_LABEL,
    };

    // PD plugins and types.
    pub use soil_peri_atom::{
        cell_spacing_for_dim, lattice_cell_volume, FamilyQuadrature, LatticeDef, PeriAtom,
        PeriAtomPlugin, PeriInterfaceDef, PeriLatticePlugin, PeriMaterial, PeriMaterialTable,
        PlaneCondition, PondConfig,
    };
    pub use soil_peri_bond::{
        bond_based_force, bond_virial_stress_on_point_in_domain,
        bond_virial_stress_on_point_in_domain_for_dim, BondBasedPlugin, BondConfig,
        BondForceCoupledOverride, BondTagIndex, BOND_BROKEN, BOND_INTACT,
    };
    pub use soil_peri_state::{
        break_state_bonds, break_state_bonds_in_domain, build_state_families, cell_spacing,
        compute_dilatation, compute_dilatation_in_domain, compute_energy_densities,
        compute_geometric_response, griffith_energy_check, griffith_energy_check_material,
        griffith_energy_local, lps_critical_stretch, lps_fracture_energy,
        lps_fracture_energy_planar,
        mechanical_bond_stretch, probe_reference_family, refresh_state_damage_and_weighted_volume,
        refresh_state_damage_and_weighted_volume_in_domain,
        state_based_force, state_dilatation, state_force_on_point, state_force_on_point_in_domain,
        state_ghost_sync, state_virial_stress_on_point, state_virial_stress_on_point_in_domain,
        state_virial_stress_on_point_in_domain_with_inelastic,
        state_virial_stress_on_point_with_inelastic, tag_index_map,
        update_state_bonds_and_dilatation_in_domain, DamageWeightedVolume, GriffithEnergyReport,
        GriffithPatch, InfluenceFn, PartialVolumeScheme, PeriStateAtom, PeriStateDataPlugin,
        PeriStatePlugin, ProbeResponse, RefBond, StateConfig, StateWorkspace, SurfaceCorrection,
        TagIndex, WeightedVolumeMode,
    };
    pub use soil_peri_thermal::{
        bond_thermal_force_on_point, bond_thermal_force_on_point_in_domain,
        bond_thermal_mechanical_force, bond_thermo_virial_stress_on_point,
        bond_thermo_virial_stress_on_point_with_partial_volume,
        boundary::{
            ConvectiveLayer, FixedLayer, FixedLayerMode, FixedLayerTable, FluxLayer,
            RadialFixedLayer, Side,
            NO_MIRROR,
        },
        build_thermal_families, compute_heat_rates, compute_inelastic_dilatation,
        compute_inelastic_dilatation_in_domain,
        compute_min_stable_dt, compute_thermal_energy, compute_thermo_state_dilatation,
        coupling::{
            bond_inelastic_stretch, bond_thermal_stretch, constrained_stress_3d,
            constrained_stress_bar, free_strain, mechanical_extension,
            mechanical_extension_with_eigenstrain, mechanical_stretch,
            mechanical_stretch_with_eigenstrain, plane_stress_biaxial,
        },
        init_thermal_fields, integrate_temperature, integrate_temperature_with_flux,
        integrate_temperature_with_table,
        kernel::{ConductivityLaw, Dim as ThermalDim},
        ortho::{
            ortho_bond_correction_in_frame, ortho_bond_heat_rate, ortho_bond_heat_rate_in_frame,
            ortho_correction_factors, ortho_correction_factors_in_frame,
            ortho_effective_conductivity, ortho_effective_conductivity_tensor,
            ortho_heat_rate_density, ortho_heat_rate_density_in_frame, ortho_micro_conductivity,
            ortho_micro_conductivity_in_frame, ortho_pair_micro_conductivity,
            ortho_pair_micro_conductivity_in_frame, ortho_stable_dt, ortho_stable_dt_in_frame,
            update_ortho_conductivity_from_temperature,
            update_ortho_conductivity_from_temperature_by_type, OrthoFrame, OrthoFrameNeighbor,
            OrthoNeighbor, OrthotropicConductivity, OrthotropicConductivityLaw,
        },
        plane_crossing_heat_flux, plane_crossing_heat_flux_in_domain,
        resolve_material_conductivity_laws, resolve_material_ortho_conductivity_laws,
        resolve_material_ortho_frames, set_thermal_frame_field, set_thermal_point_frame,
        state_thermal_force_on_point,
        state_thermal_force_on_point_in_domain, state_thermal_mechanical_force,
        state_thermo_virial_stress_on_point, state_thermo_virial_stress_on_point_in_domain,
        thermal_ghost_sync, thermal_heat_rate, thermal_integrate, thermal_update_properties,
        thermal_inelastic_dilatation, thermal_inelastic_ghost_sync,
        thermo_bond_force_and_breakage_on_point_in_domain,
        thermo_bond_force_and_breakage_on_point_in_domain_with_partial_volume,
        thermo_bond_force_on_point, thermo_state_force_on_point,
        update_conductivity_from_temperature, update_conductivity_from_temperature_by_type,
        update_thermal_conductivity, EigenstrainCallback, EigenstrainHook,
        MaterialConductivityLaw, MaterialOrthotropicConductivityLaw, PeriBondThermoMechPlugin,
        PeriThermalAtom, PeriThermalPlugin, PeriThermalState, PeriThermoMechPlugin, ThermalConfig,
        ThermalTagIndex,
    };

    pub use soil_peri_aniso::{
        aniso_bond_force, aniso_direction_ghost_sync, aniso_force_on_point,
        aniso_force_on_point_with_directions, aniso_force_on_point_with_options,
        aniso_force_on_point_with_options_for_dim, aniso_ghost_sync,
        aniso_strain_energy_density_on_point, aniso_strain_energy_density_on_point_with_directions,
        aniso_strain_energy_density_on_point_with_options,
        aniso_strain_energy_density_on_point_with_options_for_dim, aniso_virial_stress_on_point,
        aniso_virial_stress_on_point_with_options,
        aniso_virial_stress_on_point_with_options_for_dim, apply_affine, bond_surface_factor,
        build_aniso_families, init_aniso_directions, init_aniso_material_table,
        probe_voigt_stiffness, probe_voigt_stiffness_with_options,
        probe_voigt_stiffness_with_options_for_dim, reference_bond_vector, set_direction_field,
        set_point_direction, voigt_stiffness_central_diff, voigt_to_tensor, AnisoConfig,
        AnisoMaterial, AnisoMaterialDef, AnisoMaterialTable, DirectionalLawConfig, PeriAnisoAtom,
        PeriAnisoDataPlugin, PeriAnisoPlugin, VoigtStiffnessProbe,
    };
    pub use soil_peri_aniso::micromodulus::{cos_to_direction, normalise, DirectionalLaw};
    pub use soil_peri_aniso::effective::{
        engineering_constants_transverse, isotropic_micromodulus, stiffness_tensor,
        stiffness_tensor_for_law, stiffness_tensor_split,
    };
    pub use soil_peri_corr::{
        apply_roller_symmetry_on_plane_soa, apply_roller_symmetry_pairs_soa,
        apply_roller_symmetry_remote_soa, apply_traction_layer, apply_traction_layers,
        apply_traction_layers_system, build_corr_families, build_local_roller_pairs,
        cauchy_from_f_and_pk1, compute_kinematics_and_stress,
        compute_kinematics_and_stress_by_point, compute_kinematics_and_stress_by_point_frame,
        compute_kinematics_and_stress_with, compute_kinematics_and_stress_with_laws,
        corr_force_on_point, corr_force_on_point_with_laws, corr_ghost_sync, corr_interior_mask,
        corr_kinematics_and_stress, correspondence_force, cundall_relax_step, cundall_update,
        flat_to_mat3, frame_axes, init_corr_material_laws, kinetic_energy_soa, mat3_to_flat,
        normalise_direction, orthonormalize_frame, pack_partner_positions_soa,
        roller_symmetry_apply_system, roller_symmetry_post_force_system,
        set_corr_direction_field, set_corr_frame_field, set_corr_point_direction,
        set_corr_point_frame, zero_roller_collar_forces_soa, zero_velocities_soa, ConstitutiveLaw,
        ConstitutiveLawFactory, ConstitutiveLawRegistry, CorrConfig, CorrInfluenceFn,
        CorrMaterialDef, CorrMaterialLaws, CundallRelaxConfig, CundallRelaxPlugin,
        CundallRelaxState, InteriorMask, NeoHookean, OrientedOrthotropic,
        OrientedTransverselyIsotropic, Orthotropic, PartialVolumeScheme as CorrPartialVolumeScheme,
        PeriCorrAtom, PeriCorrDataPlugin, PeriCorrPlugin, ResolvedLaw, RollerSymmetryCollarConfig,
        RollerSymmetryCollarPlugin, RollerSymmetryCollarState, RollerSymmetryPlane,
        RollerSymmetrySide, TractionLayer, TractionLayerConfig, TractionLayerPlugin,
        TractionLayerState, TractionSide, TransverselyIsotropic, TransverselyIsotropicConfig,
        TransverselyIsotropicWaveSpeeds, CUNDALL_RELAX_LABEL, DEFAULT_CONSTITUTIVE_LAW,
        DEFAULT_CUNDALL_TOML_SECTION, DEFAULT_INTERIOR_SLACK,
        DEFAULT_ROLLER_SYMMETRY_TOML_SECTION, DEFAULT_STABILISATION_COEFF,
        DEFAULT_TRACTION_TOML_SECTION, ORTHOTROPIC_CONSTITUTIVE_LAW, ROLLER_SYMMETRY_APPLY_LABEL,
        ROLLER_SYMMETRY_GHOST_SYNC_LABEL, ROLLER_SYMMETRY_POST_FORCE_LABEL,
        TRACTION_LAYER_APPLY_LABEL,
    };
    pub use soil_peri_poro::{
        apply_mirror_collar_pairs, apply_planar_dirichlet_collars, apply_undrained_pressure,
        build_mirror_collar_pairs, compute_fluid_flux_in_domain, compute_poro_forces,
        compute_poro_forces_in_domain, compute_stable_dt, compute_stable_dt_for_config,
        effective_storage_on_point, enforce_mirror_collar_bc, fixed_stress_implicit_iteration,
        init_poro_fields, poro_darcy_update, poro_effective_stress_force, poro_force_on_point,
        poro_force_on_point_in_domain, poro_publish_coupling_fields, poro_update_mobility,
        publish_poro_coupling_fields, setup_mirror_collar_bc, setup_planar_dirichlet_collars,
        step_darcy_pressure, step_darcy_pressure_implicit, step_darcy_pressure_in_domain,
        update_poro_mobility, CollarSide, Dim as PoroDim, FluidFluxField, MirrorCollarConfig,
        MirrorCollarPlugin, MirrorCollarState, MirrorFaceBc, MirrorPair, MobilityNormalization,
        PeriPoroAtom, PeriPoroDarcyOnlyPlugin, PeriPoroDataPlugin, PeriPoroPlugin, PeriPoroState,
        PermeabilityLaw, PlanarDirichletCollar, PlanarDirichletCollarConfig,
        PlanarDirichletCollarPlugin, PorePressureField, PoroConfig, PoroCouplingScheme,
    };

    // Shared infrastructure.
    pub use soil_deform::{DeformConfig, DeformPlugin, DeformState};
    pub use soil_fixes::{PinDef, PinRegistry, PinState, SoilFixesPlugin};

    // Derive macros.
    pub use grass_derive::{ScheduleSet, StageEnum};
    pub use soil_derive::AtomData;

    // Core framework re-exports (glob).
    pub use grass_app::prelude::*;
    pub use grass_scheduler::prelude::*;
    pub use soil_core::ParticleSimScheduleSet;
    pub use soil_core::*;
    pub use soil_print::*;
    pub use soil_verlet::*;
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use crate::prelude::*;

    fn test_toml(extra: &str) -> String {
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.003
x_high = 0.008
y_low = -0.003
y_high = 0.008
z_low = -0.003
z_high = 0.008
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1500.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.005, 0.005, 0.005]
spacing = 0.001

[run]
steps = 1
dt = 1.0e-7

{extra}
"#
        )
    }

    fn base_app(toml_str: &str) -> App {
        let mut app = App::new();
        app.add_resource(Config::from_str(toml_str));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin);
        app
    }

    pub(crate) fn correspondence_default_plugins_wire_and_step() {
        let toml_str = test_toml(
            r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1
"#,
        );
        let mut app = base_app(&toml_str);
        app.add_plugins(CorrespondenceDefaultPlugins);
        app.validate_capability_contracts();

        let observed = Arc::new(Mutex::new((0usize, 0usize, 0usize)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let nlocal = atoms.nlocal() as usize;
                let bonds = registry.expect::<BondStore>("test_corr");
                let corr = registry.expect::<PeriCorrAtom>("test_corr");
                let total_bonds: usize = bonds.bonds.iter().take(nlocal).map(Vec::len).sum();
                let valid_shape = corr
                    .shape_trace
                    .iter()
                    .take(nlocal)
                    .filter(|&&t| t > 0.0)
                    .count();
                *sink.lock().unwrap() = (nlocal, total_bonds, valid_shape);
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let (nlocal, total_bonds, valid_shape) = *observed.lock().unwrap();
        assert!(nlocal > 0, "lattice should populate points");
        assert!(total_bonds > 0, "BondStore should contain reference family");
        assert_eq!(
            valid_shape, nlocal,
            "every local point should have positive shape tensor trace"
        );
    }

    pub(crate) fn poroelastic_default_plugins_wire_and_step() {
        let toml_str = test_toml(
            r#"
[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_poro]
biot_alpha = 0.85
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = 1.0e5
dim = "three"

[peri_poro.permeability]
law = "constant"
k0 = 1.0e-12
"#,
        );
        let mut app = base_app(&toml_str);
        app.add_plugins(PoroelasticDefaultPlugins);
        app.validate_capability_contracts();

        let observed = Arc::new(Mutex::new((0usize, 0usize, 0usize, 0usize)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let nlocal = atoms.nlocal() as usize;
                let bonds = registry.expect::<BondStore>("test_poro");
                let st = registry.expect::<PeriStateAtom>("test_poro");
                let poro = registry.expect::<PeriPoroAtom>("test_poro");
                let total_bonds: usize = bonds.bonds.iter().take(nlocal).map(Vec::len).sum();
                let valid_m = st
                    .weighted_volume
                    .iter()
                    .take(nlocal)
                    .filter(|&&m| m > 0.0)
                    .count();
                let valid_p = poro
                    .pore_pressure
                    .iter()
                    .take(nlocal)
                    .filter(|&&p| (p - 1.0e5).abs() < 1.0)
                    .count();
                *sink.lock().unwrap() = (nlocal, total_bonds, valid_m, valid_p);
            },
            ParticleSimScheduleSet::PostForce,
        );

        app.start();
        let (nlocal, total_bonds, valid_m, valid_p) = *observed.lock().unwrap();
        assert!(nlocal > 0, "lattice should populate points");
        assert!(total_bonds > 0, "BondStore should contain reference family");
        assert_eq!(valid_m, nlocal, "every local point should have weighted_volume > 0");
        assert_eq!(valid_p, nlocal, "every local point should have initialized pore pressure");
    }

    pub(crate) fn state_and_corr_data_plugins_coexist_sharing_bond_store() {
        let toml_str = test_toml(
            r#"
[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1
"#,
        );

        let run_order = |state_first: bool| -> (usize, usize, usize, usize) {
            let mut app = base_app(&toml_str);
            app.add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin);
            if state_first {
                app.add_plugins(PeriStateDataPlugin)
                    .add_plugins(PeriCorrDataPlugin);
            } else {
                app.add_plugins(PeriCorrDataPlugin)
                    .add_plugins(PeriStateDataPlugin);
            }
            app.validate_capability_contracts();

            let observed = Arc::new(Mutex::new((0usize, 0usize, 0usize, 0usize)));
            let sink = Arc::clone(&observed);
            app.add_update_system(
                move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                    let nlocal = atoms.nlocal() as usize;
                    let bonds = registry.expect::<BondStore>("test_coexist");
                    let st = registry.expect::<PeriStateAtom>("test_coexist");
                    let corr = registry.expect::<PeriCorrAtom>("test_coexist");
                    let total_bonds: usize = bonds.bonds.iter().take(nlocal).map(Vec::len).sum();
                    let valid_m = st
                        .weighted_volume
                        .iter()
                        .take(nlocal)
                        .filter(|&&m| m > 0.0)
                        .count();
                    let valid_shape = corr
                        .shape_trace
                        .iter()
                        .take(nlocal)
                        .filter(|&&t| t > 0.0)
                        .count();
                    *sink.lock().unwrap() = (nlocal, total_bonds, valid_m, valid_shape);
                },
                ParticleSimScheduleSet::PostForce,
            );

            app.start();
            let result = *observed.lock().unwrap();
            result
        };

        let (n1, bonds1, m1, shape1) = run_order(true);
        let (n2, bonds2, m2, shape2) = run_order(false);

        assert!(n1 > 0);
        assert_eq!(n1, n2);
        assert!(bonds1 > 0);
        assert_eq!(
            bonds1, bonds2,
            "shared BondStore should have identical bond count regardless of registration order"
        );
        assert_eq!(m1, n1);
        assert_eq!(m2, n2);
        assert_eq!(shape1, n1);
        assert_eq!(shape2, n2);
    }

    pub(crate) fn quickmin_and_axial_collar_plugins_wire_and_relax_bar() {
        let toml_str = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.003
x_high = 0.011
y_low = -0.003
y_high = 0.007
z_low = -0.003
z_high = 0.007
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0031
every = 1
sort_every = 0

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1500.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.008, 0.004, 0.004]
spacing = 0.001

[run]
steps = 40
dt = 1.0e-7
"#;

        let mut app = base_app(toml_str);
        app.add_plugins(StateBasedDefaultPlugins)
            .add_plugins(SyncTimestepPlugin)
            .add_plugins(AxialCollarPlugin::new(AxialCollarConfig::new_x(
                0.0, 0.008, 1.0e-3, 0.0025,
            )))
            .add_plugins(QuickminPlugin);
        app.validate_capability_contracts();

        let observed = Arc::new(Mutex::new((false, 0.0f64, 0.0f64, 0usize)));
        let sink = Arc::clone(&observed);
        app.add_update_system(
            (move |collar: Res<AxialCollarState>, qm: Res<QuickminState>| {
                let mut guard = sink.lock().unwrap();
                guard.0 = collar.active;
                guard.1 = collar.reaction_low;
                guard.2 = collar.reaction_high;
                guard.3 += qm.last_quenched;
            })
            .after(QUICKMIN_QUENCH_LABEL),
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        let (active, r_low, r_high, total_quenched) = *observed.lock().unwrap();
        assert!(active, "axial collars should activate once family is built");
        assert!(
            r_low > 0.0 && r_high < 0.0,
            "tension collars should experience inward internal forces: low={r_low}, high={r_high}"
        );
        assert!(
            (r_low + r_high).abs() / r_low.abs() < 1.0e-6,
            "collar reactions should balance: low={r_low}, high={r_high}"
        );
        assert!(
            total_quenched > 0,
            "quickmin should quench opposing velocities during relaxation"
        );
    }

    pub(crate) fn bond_aniso_state_corr_thermal_tiers_coexist_in_any_order() {
        let toml_str = test_toml(
            r#"
[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[peri_aniso]
partial_volume = "linear"
surface_correction = "energy"

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = 300.0
surface_correction = true
"#,
        );

        // Order A: BondBasedPlugin first, then State, Corr, Thermal, Aniso.
        {
            let mut app = base_app(&toml_str);
            app.add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(BondBasedPlugin)
                .add_plugins(PeriStateDataPlugin)
                .add_plugins(PeriCorrDataPlugin)
                .add_plugins(PeriThermalPlugin)
                .add_plugins(PeriAnisoDataPlugin);
            app.validate_capability_contracts();
            app.start();
            let reg = app
                .get_resource_ref::<AtomDataRegistry>()
                .expect("AtomDataRegistry registered");
            assert!(reg.get::<BondStore>().is_some());
            assert!(reg.get::<PeriStateAtom>().is_some());
            assert!(reg.get::<PeriCorrAtom>().is_some());
            assert!(reg.get::<PeriThermalAtom>().is_some());
            assert!(reg.get::<PeriAnisoAtom>().is_some());
        }

        // Order B: PeriStateDataPlugin first, then PeriAnisoDataPlugin, BondBasedPlugin,
        // PeriCorrDataPlugin, PeriThermalPlugin (exercises BondPlugin guard on both
        // PeriAnisoDataPlugin and BondBasedPlugin).
        {
            let mut app = base_app(&toml_str);
            app.add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(PeriStateDataPlugin)
                .add_plugins(PeriAnisoDataPlugin)
                .add_plugins(BondBasedPlugin)
                .add_plugins(PeriCorrDataPlugin)
                .add_plugins(PeriThermalPlugin);
            app.validate_capability_contracts();
            app.start();
            let reg = app
                .get_resource_ref::<AtomDataRegistry>()
                .expect("AtomDataRegistry registered");
            assert!(reg.get::<BondStore>().is_some());
            assert!(reg.get::<PeriStateAtom>().is_some());
            assert!(reg.get::<PeriCorrAtom>().is_some());
            assert!(reg.get::<PeriThermalAtom>().is_some());
            assert!(reg.get::<PeriAnisoAtom>().is_some());
        }
    }
}

#[cfg(test)]
mod mpi_app_suite {
    /// The single `#[test]` in this binary that builds GRASS `App`s with
    /// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
    /// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
    /// `App`-driven test here as a case, not as its own `#[test]`.
    #[test]
    fn mpi_app_cases() {
        soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
            crate::fire::tests::fire_plugin_from_toml_wires_and_runs_in_app,
            crate::grip_layer::tests::grip_layer_plugin_wires_and_clamps_grips_in_app,
            crate::tests::correspondence_default_plugins_wire_and_step,
            crate::tests::poroelastic_default_plugins_wire_and_step,
            crate::tests::state_and_corr_data_plugins_coexist_sharing_bond_store,
            crate::tests::quickmin_and_axial_collar_plugins_wire_and_relax_bar,
            crate::tests::bond_aniso_state_corr_thermal_tiers_coexist_in_any_order,
            crate::sync_timestep::tests::sync_timestep_plugin_copies_run_dt_without_velocity_verlet,
            crate::sync_timestep::tests::sync_timestep_plugin_wires_with_velocity_verlet_present,
            crate::viscous_damping::tests::viscous_damping_plugin_decays_free_particle_velocity_in_app,
            crate::viscous_damping::tests::viscous_damping_plugin_disabled_leaves_velocity_unchanged,
        ]);
    }
}
