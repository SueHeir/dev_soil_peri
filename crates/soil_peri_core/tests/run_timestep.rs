//! `[run] dt` handling of the default plugin groups.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Input;
use soil_peri_core::soil_print::PrintPlugin;

const STAGES: &str = "[[run]]\nname = \"a\"\nsteps = 3\ndt = 1.0e-9\n\
                      [[run]]\nname = \"b\"\nsteps = 2\ndt = 4.0e-9\n\
                      [[run]]\nname = \"c\"\nsteps = 2\ndt = 2.5e-10\n";
const STAGE_DTS: [f64; 7] = [1.0e-9, 1.0e-9, 1.0e-9, 4.0e-9, 4.0e-9, 2.5e-10, 2.5e-10];

fn config(extra: &str) -> String {
    format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.004
x_high = 0.008
y_low = -0.004
y_high = 0.008
z_low = -0.004
z_high = 0.008
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.003
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.0025

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.004, 0.004, 0.004]
spacing = 0.001
velocity = [3.0, 0.0, 0.0]

[peri_thermal]
heat_capacity = 1.0e6

{extra}
"#
    )
}

fn base_app(toml: &str) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin);
    app
}

fn add_group(app: &mut App, group: &str) {
    match group {
        "bond" => app.add_plugins(BondBasedDefaultPlugins),
        "state" => app.add_plugins(StateBasedDefaultPlugins),
        "aniso" => app.add_plugins(AnisoBondBasedDefaultPlugins),
        "thermal" => app.add_plugins(ThermalDefaultPlugins),
        "thermo_mech" => app.add_plugins(ThermoMechDefaultPlugins),
        "bond_thermo_mech" => app.add_plugins(BondThermoMechDefaultPlugins),
        "corr" => app.add_plugins(CorrespondenceDefaultPlugins),
        "poro" => app.add_plugins(PoroelasticDefaultPlugins),
        other => panic!("unknown group {other}"),
    };
}

const GROUPS: [&str; 8] = [
    "bond",
    "state",
    "aniso",
    "thermal",
    "thermo_mech",
    "bond_thermo_mech",
    "corr",
    "poro",
];

/// Records `(Atom::dt, natoms, x of tag 1)` after every step.
fn record(app: &mut App) -> Arc<Mutex<Vec<(f64, u64, f64)>>> {
    let rows = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&rows);
    app.add_update_system(
        move |atoms: Res<Atom>| {
            let x = (0..atoms.nlocal() as usize)
                .find(|&i| atoms.tag[i] == 1)
                .map_or(f64::NAN, |i| atoms.pos[i][0]);
            sink.lock().unwrap().push((atoms.dt, atoms.natoms(), x));
        },
        ParticleSimScheduleSet::PostForce,
    );
    rows
}

fn panic_message(run: impl FnOnce()) -> Option<String> {
    let payload = catch_unwind(AssertUnwindSafe(run)).err()?;
    Some(
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default(),
    )
}

/// Every group integrates each stage with that stage's `dt`, over one set of points.
fn every_group_honours_each_stage_dt() {
    let mut failures = Vec::new();
    for group in GROUPS {
        let mut app = base_app(&config(STAGES));
        add_group(&mut app, group);
        let rows = record(&mut app);
        app.start();
        let rows = rows.lock().unwrap();
        let dts: Vec<f64> = rows.iter().map(|r| r.0).collect();
        let mut expected_x = 0.0005;
        let moves = group != "thermal";
        let drift = rows.iter().zip(STAGE_DTS).all(|(row, dt)| {
            expected_x += if moves { 3.0 * dt } else { 0.0 };
            (row.2 - expected_x).abs() <= 1.0e-15
        });
        if dts != STAGE_DTS || !drift || rows.iter().any(|r| r.1 != 64) {
            failures.push(format!("{group}: {:?}", *rows));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Conduction advances with each stage's `dt` and keeps its temperature across stages.
fn thermal_update_uses_each_stage_dt() {
    let mut app = base_app(&config(STAGES));
    add_group(&mut app, "thermal");
    app.add_update_system(
        |registry: Res<AtomDataRegistry>| {
            let mut th = registry.expect_mut::<PeriThermalAtom>("heat");
            th.heat_source.fill(1.0e15);
        },
        ParticleSimScheduleSet::PostForce,
    );
    let last = Arc::new(Mutex::new(0.0));
    let sink = Arc::clone(&last);
    app.add_update_system(
        move |registry: Res<AtomDataRegistry>| {
            *sink.lock().unwrap() = registry.expect::<PeriThermalAtom>("heat").temperature[0];
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    let expected = 300.0 + 1.0e9 * STAGE_DTS.iter().sum::<f64>();
    let actual = *last.lock().unwrap();
    assert!((actual - expected).abs() < 1.0e-9, "{actual} vs {expected}");
}

/// A stage without a usable `dt` stops the run before the first step.
fn missing_dt_is_rejected() {
    for run in [
        "[run]\nsteps = 2\n",
        "[run]\nsteps = 2\ndt = -1.0\n",
        "[[run]]\nsteps = 1\ndt = 1.0e-9\n[[run]]\nname = \"late\"\nsteps = 1\n",
    ] {
        for group in GROUPS {
            let mut app = base_app(&config(run));
            add_group(&mut app, group);
            let rows = record(&mut app);
            let message = panic_message(|| app.start()).unwrap_or_default();
            assert!(
                message.contains("needs a finite, positive `dt`"),
                "{group}: {message:?}"
            );
            assert!(rows.lock().unwrap().is_empty(), "{group} stepped");
        }
    }
}

fn overwrite_dt(app: &mut App) {
    app.add_update_system(
        |mut atoms: ResMut<Atom>| atoms.dt = 7.0e-10,
        ParticleSimScheduleSet::PostFinalIntegration,
    );
}

/// Changing `Atom::dt` behind `[run] dt` stops the run unless a stepper is declared.
fn undeclared_dt_change_is_rejected() {
    let run = "[run]\nsteps = 3\ndt = 1.0e-9\n";
    let mut app = base_app(&config(run));
    add_group(&mut app, "bond");
    overwrite_dt(&mut app);
    let message = panic_message(|| app.start()).unwrap_or_default();
    assert!(message.contains("AdaptiveTimestep"), "{message:?}");

    let mut app = base_app(&config(run));
    add_group(&mut app, "bond");
    app.add_resource(AdaptiveTimestep);
    overwrite_dt(&mut app);
    let rows = record(&mut app);
    app.start();
    let dts: Vec<f64> = rows.lock().unwrap().iter().map(|r| r.0).collect();
    assert_eq!(dts, [1.0e-9, 7.0e-10, 7.0e-10]);
}

/// FIRE adapts `dt` inside a stage, bounded by that stage's `[run] dt`.
fn fire_adapts_within_each_stage() {
    let run = "[[run]]\nsteps = 40\ndt = 1.0e-8\n[[run]]\nsteps = 40\ndt = 1.0e-9\n";
    let mut app = base_app(&config(run));
    add_group(&mut app, "bond");
    app.add_plugins(SyncTimestepPlugin)
        .add_plugins(FirePlugin::new(FireConfig {
            dt_max_factor: 1.5,
            ..FireConfig::default()
        }));
    app.add_update_system(
        |mut atoms: ResMut<Atom>| {
            for i in 0..atoms.nlocal() as usize {
                atoms.force[i] = [1.0e-3, 0.0, 0.0];
            }
        },
        ParticleSimScheduleSet::PostForce,
    );
    let rows = record(&mut app);
    app.start();
    let dts: Vec<f64> = rows.lock().unwrap().iter().map(|r| r.0).collect();
    for (stage, dt) in dts.chunks(40).zip([1.0e-8, 1.0e-9]) {
        assert_eq!(stage[0], dt);
        assert!((stage[39] / dt - 1.5).abs() < 1.0e-12, "{stage:?}");
    }
}

/// Fixed-step relaxation runs at the stage's `dt`.
fn quickmin_runs_at_the_stage_dt() {
    let mut app = base_app(&config(STAGES));
    add_group(&mut app, "state");
    app.add_plugins(QuickminPlugin);
    let rows = record(&mut app);
    app.start();
    let dts: Vec<f64> = rows.lock().unwrap().iter().map(|r| r.0).collect();
    assert_eq!(dts, STAGE_DTS);
}

fn checkpoint_run(dt: f64, restart: &str, dir: &Path) -> Vec<f64> {
    let extra = format!("[restart]\n{restart}\n[run]\nsteps = 2\ndt = {dt:e}\n");
    let mut app = base_app(&config(&extra));
    app.add_resource(Input {
        filename: String::new(),
        output_dir: Some(dir.to_string_lossy().into_owned()),
    });
    app.add_plugins(PrintPlugin);
    add_group(&mut app, "bond");
    let rows = record(&mut app);
    app.start();
    let dts = rows.lock().unwrap().iter().map(|r| r.0).collect();
    dts
}

/// A restarted run uses the new `[run] dt`, not the one stored in the checkpoint.
fn restart_uses_the_configured_dt() {
    let dir = std::env::temp_dir().join(format!("peri_dt_restart_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    checkpoint_run(1.0e-9, "interval = 1", &dir);
    let resumed = checkpoint_run(2.0e-9, "read = true", &dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(resumed, [2.0e-9; 2]);
}

/// Runs heated points and returns `(time drifted, time heated, distinct dt values)`.
fn drifted_and_heated_time(
    group: &str,
    run: &str,
    stepper: impl FnOnce(&mut App),
) -> (f64, f64, usize) {
    let mut app = base_app(&config(run));
    add_group(&mut app, group);
    stepper(&mut app);
    app.add_update_system(
        |registry: Res<AtomDataRegistry>| {
            let mut th = registry.expect_mut::<PeriThermalAtom>("heat");
            th.heat_source.fill(1.0e15);
        },
        ParticleSimScheduleSet::PreForce,
    );
    let drifts = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&drifts);
    app.add_update_system(
        move |atoms: Res<Atom>| sink.lock().unwrap().push(atoms.dt),
        ParticleSimScheduleSet::PostInitialIntegration,
    );
    let last = Arc::new(Mutex::new(0.0));
    let sink = Arc::clone(&last);
    app.add_update_system(
        move |registry: Res<AtomDataRegistry>| {
            *sink.lock().unwrap() = registry.expect::<PeriThermalAtom>("heat").temperature[0];
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    let mut drifts = std::mem::take(&mut *drifts.lock().unwrap());
    let drifted = drifts.iter().sum();
    drifts.sort_by(f64::total_cmp);
    drifts.dedup();
    let heated = (*last.lock().unwrap() - 300.0) / 1.0e9;
    (drifted, heated, drifts.len())
}

const HEATED_GROUPS: [&str; 3] = ["thermal", "thermo_mech", "bond_thermo_mech"];

/// Heat advances by the time points drift, in whichever phase a stepper changes `Atom::dt`.
fn heat_follows_an_adaptive_timestep() {
    use ParticleSimScheduleSet as Set;
    let mut failures = Vec::new();
    for group in HEATED_GROUPS {
        for (phase, name) in [
            (Set::PreInitialIntegration, "PreInitialIntegration"),
            (Set::PostForce, "PostForce"),
            (Set::PostFinalIntegration, "PostFinalIntegration"),
        ] {
            let (drifted, heated, steps) = drifted_and_heated_time(group, STAGES, |app| {
                app.add_resource(AdaptiveTimestep);
                app.add_update_system(|mut atoms: ResMut<Atom>| atoms.dt *= 0.8, phase);
            });
            if (heated / drifted - 1.0).abs() > 1.0e-4 || steps < 5 {
                failures.push(format!(
                    "{group} {name}: drift {drifted:e}, heat {heated:e}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Heat advances by the time points drift while FIRE adapts `Atom::dt`.
fn heat_follows_fire() {
    let run = "[[run]]\nsteps = 40\ndt = 1.0e-8\n[[run]]\nsteps = 40\ndt = 1.0e-9\n";
    for group in HEATED_GROUPS {
        let (drifted, heated, steps) = drifted_and_heated_time(group, run, |app| {
            app.add_plugins(FirePlugin::new(FireConfig {
                dt_max_factor: 1.5,
                ..FireConfig::default()
            }));
            app.add_update_system(
                |mut atoms: ResMut<Atom>| {
                    for i in 0..atoms.nlocal() as usize {
                        atoms.vel[i] = [3.0, 0.0, 0.0];
                        atoms.force[i] = [1.0e-3, 0.0, 0.0];
                    }
                },
                ParticleSimScheduleSet::PostForce,
            );
        });
        assert!(steps > 4, "{group}: FIRE did not adapt dt");
        assert!(
            (heated / drifted - 1.0).abs() < 1.0e-4,
            "{group}: drift {drifted:e}, heat {heated:e}"
        );
    }
}

/// An explicit `[peri_thermal] dt` still overrides the shared clock.
fn thermal_dt_overrides_the_shared_clock() {
    let run = "dt = 2.0e-9\n[run]\nsteps = 5\ndt = 1.0e-9\n";
    let (drifted, heated, _) = drifted_and_heated_time("thermo_mech", run, |_| {});
    assert!(
        (heated / drifted - 2.0).abs() < 1.0e-4,
        "{heated:e} vs {drifted:e}"
    );
}

/// Temperature rise after one step of an app that registers only [`thermal_integrate`].
fn hand_wired_rise(dt: Option<f64>) -> f64 {
    let mut app = base_app(&config("[run]\nsteps = 1\ndt = 1.0e-9"));
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);
    register_atom_data!(&mut app, PeriThermalAtom::new());
    app.add_resource(ThermalConfig {
        dt,
        ..Default::default()
    });
    app.add_resource(PeriThermalState::default());
    app.add_update_system(
        |registry: Res<AtomDataRegistry>| {
            let mut th = registry.expect_mut::<PeriThermalAtom>("test source");
            th.heat_capacity.fill(1.0);
            th.heat_source.fill(1.0);
        },
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(thermal_integrate, ParticleSimScheduleSet::FinalIntegration);
    let rise = Arc::new(Mutex::new(f64::NAN));
    let sink = Arc::clone(&rise);
    app.add_update_system(
        move |registry: Res<AtomDataRegistry>| {
            *sink.lock().unwrap() = registry.expect::<PeriThermalAtom>("test probe").temperature[0];
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
    let rise = *rise.lock().unwrap();
    rise
}

fn a_hand_wired_integrator_uses_its_own_dt_or_stops() {
    assert_eq!(hand_wired_rise(Some(2.0e-3)), 2.0e-3);
    let message = panic_message(|| {
        hand_wired_rise(None);
    })
    .expect("integrating without a timestep must stop");
    assert!(message.contains("no timestep"), "{message}");
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        every_group_honours_each_stage_dt,
        thermal_update_uses_each_stage_dt,
        missing_dt_is_rejected,
        undeclared_dt_change_is_rejected,
        fire_adapts_within_each_stage,
        quickmin_runs_at_the_stage_dt,
        restart_uses_the_configured_dt,
        heat_follows_an_adaptive_timestep,
        heat_follows_fire,
        thermal_dt_overrides_the_shared_clock,
        a_hand_wired_integrator_uses_its_own_dt_or_stops,
    ]);
}
