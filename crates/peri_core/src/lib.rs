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
//! use peri_core::prelude::*;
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
//! command-line argument (e.g. `cargo run -- config.toml`).
//!
//! # Plugin groups
//!
//! | Group | Purpose |
//! |---|---|
//! | [`CorePlugins`] | Infrastructure: input, communication, domain, neighbour lists, groups, run loop, output |
//! | [`BondBasedDefaultPlugins`] | Bond-based PD: point cloud, velocity-Verlet integration, nonlocal bond force with fracture |
//! | [`StateBasedDefaultPlugins`] | Ordinary state-based PD (linear peridynamic solid): point cloud, velocity-Verlet integration, LPS force at any Poisson's ratio |
//! | [`ThermalDefaultPlugins`] | Bond-based peridynamic heat conduction: point cloud, per-point thermal fields, explicit heat update, and `FixedLayer` boundaries |
//!
//! # Crate organisation
//!
//! | Crate | Description |
//! |---|---|
//! | [`peri_atom`] | per-point PD data (`PeriAtom`), PD materials, lattice point-cloud generation |
//! | [`peri_bond`] | bond-based PD: constant-micromodulus force, critical-stretch breakage, damage |
//! | [`peri_state`] | ordinary state-based PD: linear peridynamic solid, arbitrary ν, partial volumes, surface correction |
//! | [`peri_thermal`] | bond-based peridynamic heat conduction: `PeriThermalPlugin`, `PeriThermalAtom`, `[peri_thermal]` config, `FixedLayer` boundaries, surface correction |
//! | [`soil_core`] | substrate: atoms, domain decomposition, communication, neighbour lists, bonds |
//! | [`soil_verlet`] | velocity-Verlet integration |
//! | [`soil_print`] | thermo output, dump files, restart |

// --- PD crates ---

/// Per-point PD data, materials, and reference point-cloud generation.
pub use peri_atom;

/// Bond-based peridynamics: nonlocal pairwise force, fracture, damage.
pub use peri_bond;

/// Ordinary state-based peridynamics: linear peridynamic solid at any
/// Poisson's ratio, partial volumes, surface correction.
pub use peri_state;

/// Anisotropic bond-based peridynamics: direction-dependent micromodulus laws
/// and effective stiffness evaluation.
pub use peri_aniso;

/// Bond-based peridynamic heat conduction with thermal strain coupling.
pub use peri_thermal;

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
/// - [`PeriAtomPlugin`](peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`BondBasedPlugin`](peri_bond::BondBasedPlugin) — family construction + nonlocal bond force
pub struct BondBasedDefaultPlugins;

impl PluginGroup for BondBasedDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(peri_atom::PeriAtomPlugin)
            .add(peri_atom::PeriLatticePlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(peri_bond::BondBasedPlugin)
    }
}

/// Ordinary state-based peridynamics plugin group (linear peridynamic solid).
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`PeriStatePlugin`](peri_state::PeriStatePlugin) — family + weighted volume + surface
///   correction, dilatation, mid-step ghost sync of the state, and the LPS force
///
/// Unlike [`BondBasedDefaultPlugins`] this is **not** restricted to ν = ¼:
/// `poisson_ratio` on each `[[dev_soil_peri.materials]]` entry is honoured. It
/// is elastic only — no fracture model (see the `peri_state` crate docs).
pub struct StateBasedDefaultPlugins;

impl PluginGroup for StateBasedDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(peri_atom::PeriAtomPlugin)
            .add(peri_atom::PeriLatticePlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(peri_state::PeriStatePlugin)
    }
}

/// Anisotropic bond-based peridynamics plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`VelocityVerletPlugin`](soil_verlet::VelocityVerletPlugin) — translational integration
/// - [`PeriAnisoPlugin`](peri_aniso::PeriAnisoPlugin) — family construction + direction-dependent bond force
pub struct AnisoBondBasedDefaultPlugins;

impl PluginGroup for AnisoBondBasedDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(peri_atom::PeriAtomPlugin)
            .add(peri_atom::PeriLatticePlugin)
            .add(soil_verlet::VelocityVerletPlugin::new())
            .add(peri_aniso::PeriAnisoPlugin)
    }
}

/// Bond-based peridynamic heat conduction plugin group.
///
/// Includes, in registration order:
/// - [`PeriAtomPlugin`](peri_atom::PeriAtomPlugin) — `PeriAtom` data and `PeriMaterialTable`
/// - [`PeriLatticePlugin`](peri_atom::PeriLatticePlugin) — reference point cloud from `[[dev_soil_peri.lattice]]`
/// - [`PeriThermalPlugin`](peri_thermal::PeriThermalPlugin) — per-point thermal fields, family/surface correction, explicit heat update, and `FixedLayer` boundaries
pub struct ThermalDefaultPlugins;

impl PluginGroup for ThermalDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(peri_atom::PeriAtomPlugin)
            .add(peri_atom::PeriLatticePlugin)
            .add(peri_thermal::PeriThermalPlugin)
    }
}

/// The dev_soil_peri prelude — `use peri_core::prelude::*;` for everything a typical
/// simulation needs.
pub mod prelude {
    // Plugin groups defined in this crate.
    pub use crate::{
        AnisoBondBasedDefaultPlugins, BondBasedDefaultPlugins, CorePlugins,
        StateBasedDefaultPlugins, ThermalDefaultPlugins,
    };

    // PD plugins and types.
    pub use peri_atom::{
        LatticeDef, PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterial, PeriMaterialTable,
        PondConfig,
    };
    pub use peri_bond::{bond_based_force, BondBasedPlugin, BOND_BROKEN, BOND_INTACT};
    pub use peri_state::{
        build_state_families, cell_spacing, compute_dilatation, compute_energy_densities,
        compute_geometric_response, probe_reference_family, state_based_force, state_dilatation,
        state_force_on_point, tag_index_map, InfluenceFn, PartialVolumeScheme, PeriStateAtom,
        PeriStateDataPlugin, PeriStatePlugin, ProbeResponse, RefBond, StateConfig,
        SurfaceCorrection, TagIndex, WeightedVolumeMode,
    };
    pub use peri_thermal::{
        bond_thermal_force_on_point, bond_thermo_virial_stress_on_point,
        boundary::{FixedLayer, Side},
        build_thermal_families, compute_bond_thermal_forces, compute_heat_rates,
        compute_min_stable_dt, compute_state_thermal_forces, compute_thermal_dilatation,
        compute_thermal_energy, compute_thermo_state_dilatation,
        coupling::{
            bond_thermal_stretch, constrained_stress_3d, constrained_stress_bar, free_strain,
            mechanical_extension, mechanical_stretch, plane_stress_biaxial,
        },
        init_thermal_fields, integrate_temperature,
        kernel::Dim as ThermalDim,
        state_thermal_force_on_point, state_thermo_virial_stress_on_point, thermal_bond_force,
        thermal_ghost_sync, thermal_heat_rate, thermal_integrate, thermal_state_dilatation,
        thermal_state_force, thermo_bond_force_on_point, thermo_state_force_on_point,
        PeriThermalAtom, PeriThermalBondCouplingPlugin, PeriThermalDataPlugin, PeriThermalPlugin,
        PeriThermalState, PeriThermalStateCouplingPlugin, ThermalConfig, ThermalTagIndex,
    };

    pub use peri_aniso::{
        aniso_bond_force, aniso_force_on_point, aniso_strain_energy_density_on_point,
        init_aniso_material_table, reference_bond_vector, AnisoConfig, AnisoMaterial,
        AnisoMaterialDef, AnisoMaterialTable, DirectionalLawConfig, PeriAnisoDataPlugin,
        PeriAnisoPlugin,
    };
    pub use peri_aniso::micromodulus::{cos_to_direction, normalise, DirectionalLaw};
    pub use peri_aniso::effective::{
        engineering_constants_transverse, isotropic_micromodulus, stiffness_tensor,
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
