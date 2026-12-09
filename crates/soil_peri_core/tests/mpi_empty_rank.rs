//! Multi-rank empty-rank MPI collective safety tests for `soil_peri_bond`,
//! `soil_peri_thermal`, `soil_peri_corr`, and `soil_peri_aniso`.
//!
//! Under 2+ MPI ranks, places all lattice points strictly inside rank 0's
//! x-subdomain so that at least one rank owns `nlocal == 0` local atoms (and
//! zero ghost atoms, leaving its neighbor bins empty). Every tier's
//! `build_*_families` system must still enter its MPI collective reductions
//! across all ranks without deadlocking, both on initial build (step 0) and on
//! subsequent steps (step 1+).

use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;

fn mpi_world_size_from_env() -> usize {
    for key in ["OMPI_COMM_WORLD_SIZE", "PMIX_SIZE", "PMI_SIZE"] {
        if let Ok(val) = std::env::var(key) {
            if let Ok(n) = val.parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
    }
    1
}

fn empty_rank_toml(extra: &str) -> String {
    let px = mpi_world_size_from_env();
    // Domain x in [0, 0.020], y/z in [-0.002, 0.007].
    // With 2+ MPI ranks split px x 1 x 1 along x:
    //   rank 0: x in [0.000, 0.020 / px)
    //   rank px-1: x in [0.020 * (px-1) / px, 0.020)
    // Lattice points occupy x in [0.001, 0.005] with horizon 0.0025, so for
    // px = 2 rank 1 has x in [0.010, 0.020) -> nlocal == 0 and no ghost atoms
    // within the horizon.
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.020
y_low = -0.002
y_high = 0.007
z_low = -0.002
z_high = 0.007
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
min = [0.001, 0.0, 0.0]
max = [0.005, 0.004, 0.004]
spacing = 0.001

[run]
steps = 2
dt = 1.0e-7

{extra}
"#
    )
}

fn zero_atom_toml(extra: &str) -> String {
    let px = mpi_world_size_from_env();
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.010
y_low = 0.0
y_high = 0.010
z_low = 0.0
z_high = 0.010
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

[run]
steps = 2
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

fn assert_empty_rank_coverage(comm_size: usize, min_nlocal: usize, sum_nlocal: usize, steps_seen: usize) {
    assert!(sum_nlocal > 0, "global system must have positive atom count");
    assert_eq!(steps_seen, 2, "simulation should complete both steps without deadlocking");
    if comm_size > 1 {
        assert_eq!(
            min_nlocal, 0,
            "multi-rank test must have at least one empty rank (nlocal == 0)"
        );
    }
}

fn peri_bond_handles_empty_rank_without_deadlock() {
    let toml_str = empty_rank_toml("");
    let mut app = base_app(&toml_str);
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(BondBasedPlugin);

    let observed = Arc::new(Mutex::new((0usize, usize::MAX, 0usize, 0usize)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        move |atoms: Res<Atom>, comm: Res<CommResource>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_nlocal = comm.all_reduce_sum_f64(nlocal as f64) as usize;
            let pd = registry.expect::<PeriAtom>("test_bond_empty");
            let bond_store = registry.expect::<BondStore>("test_bond_empty");
            for i in 0..nlocal {
                assert!(
                    pd.n0[i] > 0.0,
                    "initial bond count n0 should be positive on non-empty ranks"
                );
                assert_eq!(
                    bond_store.bonds[i].len() as f64,
                    pd.n0[i],
                    "BondStore entry count should match n0 on non-empty ranks"
                );
            }
            let mut g = sink.lock().unwrap();
            g.0 = comm.size() as usize;
            g.1 = min_nlocal;
            g.2 = sum_nlocal;
            g.3 += 1;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    let (comm_size, min_nlocal, sum_nlocal, steps_seen) = *observed.lock().unwrap();
    assert_empty_rank_coverage(comm_size, min_nlocal, sum_nlocal, steps_seen);
}

fn peri_thermal_handles_empty_rank_without_deadlock() {
    let toml_str = empty_rank_toml(
        r#"
[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = 300.0
surface_correction = true
"#,
    );
    let mut app = base_app(&toml_str);
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    let observed = Arc::new(Mutex::new((0usize, usize::MAX, 0usize, 0usize, false)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        move |atoms: Res<Atom>,
              comm: Res<CommResource>,
              state: Res<PeriThermalState>,
              registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_nlocal = comm.all_reduce_sum_f64(nlocal as f64) as usize;
            let th = registry.expect::<PeriThermalAtom>("test_thermal_empty");
            for sc in &th.surface_correction[..nlocal] {
                assert!(
                    sc[0] > 0.0,
                    "thermal surface correction should be initialized on non-empty ranks"
                );
            }
            let mut g = sink.lock().unwrap();
            g.0 = comm.size() as usize;
            g.1 = min_nlocal;
            g.2 = sum_nlocal;
            g.3 += 1;
            g.4 = state.families_initialized;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    let (comm_size, min_nlocal, sum_nlocal, steps_seen, initialized) = *observed.lock().unwrap();
    assert!(initialized, "families_initialized must be true on every rank");
    assert_empty_rank_coverage(comm_size, min_nlocal, sum_nlocal, steps_seen);
}

fn peri_corr_handles_empty_rank_without_deadlock() {
    let toml_str = empty_rank_toml(
        r#"
[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1
"#,
    );
    let mut app = base_app(&toml_str);
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriCorrPlugin);

    let observed = Arc::new(Mutex::new((0usize, usize::MAX, 0usize, 0usize)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        move |atoms: Res<Atom>, comm: Res<CommResource>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_nlocal = comm.all_reduce_sum_f64(nlocal as f64) as usize;
            let corr = registry.expect::<PeriCorrAtom>("test_corr_empty");
            for &tr in &corr.shape_trace[..nlocal] {
                assert!(
                    tr > 0.0,
                    "shape_trace should be positive on non-empty ranks"
                );
            }
            let mut g = sink.lock().unwrap();
            g.0 = comm.size() as usize;
            g.1 = min_nlocal;
            g.2 = sum_nlocal;
            g.3 += 1;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    let (comm_size, min_nlocal, sum_nlocal, steps_seen) = *observed.lock().unwrap();
    assert_empty_rank_coverage(comm_size, min_nlocal, sum_nlocal, steps_seen);
}

fn peri_aniso_handles_empty_rank_without_deadlock() {
    let toml_str = empty_rank_toml(
        r#"
[peri_aniso]
partial_volume = "linear"
surface_correction = "energy"
"#,
    );
    let mut app = base_app(&toml_str);
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriAnisoPlugin);

    let observed = Arc::new(Mutex::new((0usize, usize::MAX, 0usize, 0usize)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        move |atoms: Res<Atom>, comm: Res<CommResource>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_nlocal = comm.all_reduce_sum_f64(nlocal as f64) as usize;
            let aniso = registry.expect::<PeriAnisoAtom>("test_aniso_empty");
            for sc in &aniso.surface_correction[..nlocal] {
                assert!(
                    sc[0] > 0.0,
                    "surface_correction should be positive on non-empty ranks"
                );
            }
            let mut g = sink.lock().unwrap();
            g.0 = comm.size() as usize;
            g.1 = min_nlocal;
            g.2 = sum_nlocal;
            g.3 += 1;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    let (comm_size, min_nlocal, sum_nlocal, steps_seen) = *observed.lock().unwrap();
    assert_empty_rank_coverage(comm_size, min_nlocal, sum_nlocal, steps_seen);
}

fn all_tiers_handle_zero_global_atoms_cleanly() {
    let toml_str = zero_atom_toml(
        r#"
[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = 300.0
surface_correction = true

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[peri_aniso]
partial_volume = "linear"
surface_correction = "energy"
"#,
    );
    let mut app = base_app(&toml_str);
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(BondBasedPlugin)
        .add_plugins(PeriThermalPlugin)
        .add_plugins(PeriCorrDataPlugin)
        .add_plugins(PeriAnisoDataPlugin);

    let steps = Arc::new(Mutex::new(0usize));
    let sink = Arc::clone(&steps);
    app.add_update_system(
        move |atoms: Res<Atom>| {
            assert_eq!(atoms.nlocal(), 0);
            *sink.lock().unwrap() += 1;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    assert_eq!(*steps.lock().unwrap(), 2);
}

fn fire_plugin_handles_empty_rank_without_deadlock() {
    let toml_str = empty_rank_toml("");
    let mut app = base_app(&toml_str);
    app.add_plugins(BondBasedDefaultPlugins)
        .add_plugins(SyncTimestepPlugin)
        .add_plugins(FirePlugin::default());

    let observed = Arc::new(Mutex::new((0usize, usize::MAX, 0usize, 0usize, 0usize)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        (move |atoms: Res<Atom>, comm: Res<CommResource>, state: Res<FireState>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_nlocal = comm.all_reduce_sum_f64(nlocal as f64) as usize;
            let mut g = sink.lock().unwrap();
            g.0 = comm.size() as usize;
            g.1 = min_nlocal;
            g.2 = sum_nlocal;
            g.3 += 1;
            g.4 = state.step;
        })
        .after(FIRE_STEP_LABEL),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
    let (comm_size, min_nlocal, sum_nlocal, steps_seen, fire_steps) = *observed.lock().unwrap();
    assert_empty_rank_coverage(comm_size, min_nlocal, sum_nlocal, steps_seen);
    assert_eq!(fire_steps, 2);
}

fn thermo_mech_fracture_handles_empty_rank_without_deadlock() {
    let px = mpi_world_size_from_env();
    // Place a two-material thermo-mechanical block strictly in x in [0.001, 0.006]
    // inside a domain x in [0, 0.032], so for px = 2 or 4 at least one rank owns
    // nlocal == 0 (and zero ghosts). Quench x <= 0.00201 strongly enough to drive
    // active critical-stretch bond breakage across both materials and their z-interface
    // under DamageWeightedVolume::Current, per-material k(T), and collar bulk
    // surface_correction = true.
    let toml_str = format!(
        r#"
[comm]
processors_x = {px}
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 0.032
y_low = -0.002
y_high = 0.006
z_low = -0.002
z_high = 0.008
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.15
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 72.0e9
poisson_ratio = 0.22
density = 2440.0
critical_stretch = 4.0e-4

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 54.0e9
poisson_ratio = 0.29
density = 2150.0
critical_stretch = 4.5e-4

[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = 3.8e-4

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.001, 0.0, 0.0]
max = [0.006, 0.004, 0.003]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [0.001, 0.0, 0.003]
max = [0.006, 0.004, 0.006]
spacing = 0.001

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"
damage_weighted_volume = "current"
min_weighted_volume_ratio = 0.05

[peri_thermal]
dim = 3
conductivity = 1.0e7
specific_heat = 1000.0
initial_temperature = 300.0
reference_temperature = 300.0
thermal_expansion = 1.0e-5
update_temperature = true
surface_correction = true

[[peri_thermal.material_conductivity_laws]]
material = "mat_a"
law = "linear"
k0 = 2.0e7
b = 0.004
t_ref = 300.0

[[peri_thermal.material_conductivity_laws]]
material = "mat_b"
law = "tabulated"
temperatures = [180.0, 240.0, 300.0, 360.0]
conductivities = [1.0e7, 1.4e7, 1.8e7, 2.2e7]

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.00201
depth = 0.00105
value = 200.0
mode = "constant"

[run]
steps = 4
dt = 4.0e-8
"#
    );

    let mut app = base_app(&toml_str);
    app.add_plugins(ThermoMechDefaultPlugins);

    let observed = Arc::new(Mutex::new((0usize, usize::MAX, 0usize, 0usize, 0usize, false)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        move |atoms: Res<Atom>,
              comm: Res<CommResource>,
              state: Res<PeriThermalState>,
              registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_nlocal = comm.all_reduce_sum_f64(nlocal as f64) as usize;
            let bonds = registry.expect::<BondStore>("test_tm_empty");
            let mut local_broken = 0usize;
            for row in bonds.bonds.iter().take(nlocal) {
                for b in row {
                    if b.bond_type == BOND_BROKEN {
                        local_broken += 1;
                    }
                }
            }
            let global_broken = comm.all_reduce_sum_f64(local_broken as f64) as usize;
            let mut g = sink.lock().unwrap();
            g.0 = comm.size() as usize;
            g.1 = min_nlocal;
            g.2 = sum_nlocal;
            g.3 += 1;
            g.4 = global_broken;
            g.5 = state.families_initialized;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    let (comm_size, min_nlocal, sum_nlocal, steps_seen, global_broken, initialized) =
        *observed.lock().unwrap();
    assert!(initialized, "families_initialized must be true on every rank");
    assert!(sum_nlocal > 0, "global system must have positive atom count");
    assert_eq!(steps_seen, 4, "simulation should complete all 4 steps without deadlocking");
    assert!(
        global_broken > 0,
        "expected active thermo-mechanical bond breakage during quench, got 0"
    );
    if comm_size > 1 {
        assert_eq!(
            min_nlocal, 0,
            "multi-rank test must have at least one empty rank (nlocal == 0)"
        );
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
/// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
/// `App`-driven test here as a case, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        peri_bond_handles_empty_rank_without_deadlock,
        peri_thermal_handles_empty_rank_without_deadlock,
        peri_corr_handles_empty_rank_without_deadlock,
        peri_aniso_handles_empty_rank_without_deadlock,
        all_tiers_handle_zero_global_atoms_cleanly,
        fire_plugin_handles_empty_rank_without_deadlock,
        thermo_mech_fracture_handles_empty_rank_without_deadlock,
    ]);
}
