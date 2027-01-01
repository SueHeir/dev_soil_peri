//! Leaving out the heat pass while nothing reads the heat rate changes no other result.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Input;
use soil_peri_core::soil_print::PrintPlugin;

const DX: f64 = 1.0e-3;
const N: [usize; 2] = [16, 8];
const STEPS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    BondHeat,
    StateHeat,
}

const GROUPS: [Group; 2] = [Group::BondHeat, Group::StateHeat];

/// Position, force, damage and temperature of a point, and its heat rate, as bits.
type Row = ([u64; 8], u64);
/// Rows by tag after every step.
type Steps = Vec<BTreeMap<u32, Row>>;

fn ranks() -> usize {
    std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |v| v.parse().unwrap())
}

fn toml(group: Group, update: bool, restart: &str, stages: &[usize]) -> String {
    let section = match group {
        Group::BondHeat => "[peri_bond]",
        Group::StateHeat => "[peri_state]",
    };
    let stages: String = stages
        .iter()
        .map(|steps| format!("[[run]]\nname = \"s{steps}\"\nsteps = {steps}\ndt = 1.0e-7\n"))
        .collect();
    let [length, side] = N.map(|n| n as f64 * DX);
    let (px, py) = if ranks() == 4 { (2, 2) } else { (ranks(), 1) };
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = 1
[domain]
x_low = 0.0
x_high = {length}
y_low = 0.0
y_high = {side}
z_low = {}
z_high = {}
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "fixed"
[neighbor]
skin_fraction = 1.1
bin_size = {}
every = 1
sort_every = 5
[dev_soil_peri]
horizon = {}
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0
critical_stretch = 0.02
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{length}, {side}, {DX}]
spacing = {DX}
dim = 2
{section}
dim = 2
partial_volume = "linear"
[peri_thermal]
dim = 2
conductivity = 50.0
heat_capacity = 2.0e6
thermal_expansion = 1.0e-5
surface_correction = true
update_temperature = {update}
dt = 1.0e-4
[restart]
{restart}
{stages}"#,
        -6.0 * DX,
        6.0 * DX,
        3.6 * DX,
        3.015 * DX,
    )
}

/// Runs a hot, moving and cracking body. The program leaves out the heat pass in the steps for which
/// `off` holds, and heats the body itself by the rate in the steps for which `heats` holds.
fn run(
    config: &str,
    first: usize,
    off: fn(usize) -> bool,
    heats: fn(usize) -> bool,
    dir: &Path,
) -> Result<Steps, String> {
    let steps = Arc::new(Mutex::new(Steps::new()));
    let sink = Arc::clone(&steps);
    let run = || {
        let mut app = App::new();
        app.add_resource(Config::from_str(config));
        app.add_resource(Input {
            filename: String::new(),
            output_dir: Some(dir.to_string_lossy().into_owned()),
        });
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(GroupPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PrintPlugin);
        if config.contains("[peri_bond]") {
            app.add_plugins(BondThermoMechDefaultPlugins);
        } else {
            app.add_plugins(ThermoMechDefaultPlugins);
        }
        let mut new = !config.contains("read = true");
        app.add_setup_system(
            move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
                if !std::mem::replace(&mut new, false) {
                    return;
                }
                let mut th = registry.expect_mut::<PeriThermalAtom>("start");
                for i in 0..atoms.nlocal() as usize {
                    let tag = f64::from(atoms.tag[i]);
                    th.temperature[i] = 300.0 + 50.0 * (0.37 * tag).sin();
                    atoms.vel[i] = [700.0 + 20.0 * (0.9 * tag).sin(), 600.0 + 20.0 * (1.3 * tag).cos(), 0.0];
                }
            },
            ScheduleSetupSet::PostSetup,
        );
        let mut step = first;
        app.add_update_system(
            move |mut pass: ResMut<HeatPass>| {
                step += 1;
                pass.on = !off(step);
            },
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        let mut step = first;
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                step += 1;
                let pd = registry.expect::<PeriAtom>("rows");
                let mut th = registry.expect_mut::<PeriThermalAtom>("rows");
                let mut rows = BTreeMap::new();
                for i in 0..atoms.nlocal() as usize {
                    if heats(step) {
                        th.temperature[i] += 5.0e-11 * th.heat_rate[i];
                    }
                    let ([x, y, z], [fx, fy, fz]) = (atoms.pos[i], atoms.force[i]);
                    let values = [x, y, z, fx, fy, fz, pd.damage[i], th.temperature[i]];
                    rows.insert(atoms.tag[i], (values.map(f64::to_bits), th.heat_rate[i].to_bits()));
                }
                sink.lock().unwrap().push(rows);
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );
        app.start();
    };
    catch_unwind(AssertUnwindSafe(run)).map_err(|payload| {
        let text = payload.downcast_ref::<&str>().map(|s| (*s).to_owned());
        payload.downcast_ref::<String>().cloned().or(text).unwrap_or_default()
    })?;
    let steps = std::mem::take(&mut *steps.lock().unwrap());
    Ok(steps)
}

/// A directory shared by the ranks of this run.
fn scratch(name: &str) -> PathBuf {
    let id = std::os::unix::process::parent_id();
    let dir = std::env::temp_dir().join(format!("peri_heat_pass_{name}_{id}_{}", ranks()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn never(_: usize) -> bool {
    false
}

/// Steps without the pass, as in a relaxation between two steps of heating.
fn relaxes(step: usize) -> bool {
    (4..=8).contains(&step)
}

fn heats(step: usize) -> bool {
    !relaxes(step)
}

/// Every step must be as in `whole`, but the rates of the steps without the pass are NaN.
fn assert_same(steps: &Steps, whole: &[BTreeMap<u32, Row>], first: usize, what: &str) {
    assert_eq!(steps.len(), whole.len(), "{what}");
    for (k, (rows, expected)) in steps.iter().zip(whole).enumerate() {
        let step = first + k + 1;
        assert!(rows.keys().eq(expected.keys()), "{what}: other points in step {step}");
        for (tag, (row, expected)) in rows.iter().map(|(tag, row)| (tag, (row, &expected[tag]))) {
            assert_eq!(row.0, expected.0, "{what}: point {tag} in step {step}");
            if relaxes(step) {
                assert!(f64::from_bits(row.1).is_nan(), "{what}: an old rate in step {step}");
            } else {
                assert_eq!(row.1, expected.1, "{what}: rate of point {tag} in step {step}");
            }
        }
    }
}

/// The body moves, cracks and changes ranks meanwhile, also across two stages.
fn steps_without_the_pass_change_nothing_else() {
    let dir = scratch("steps");
    for group in GROUPS {
        for stages in [&[STEPS][..], &[6, STEPS - 6]] {
            let config = toml(group, false, "interval = 0", stages);
            let whole = run(&config, 0, never, heats, &dir).unwrap();
            let steps = run(&config, 0, relaxes, heats, &dir).unwrap();
            assert_same(&steps, &whole, 0, &format!("{group:?} {stages:?}"));
            let last = whole.last().unwrap();
            assert!(whole[0].iter().all(|(_, row)| f64::from_bits(row.1).is_finite()));
            assert!(last.values().any(|row| f64::from_bits(row.0[6]) > 0.0), "nothing breaks");
            assert!(ranks() == 1 || !last.keys().eq(whole[0].keys()), "no point changes the rank");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Steps done when the run is stopped; the steps are counted from 0, so this is checkpoint 6.
const STOP: usize = 7;

/// A checkpoint written without rates is read in both formats, and resumes like one with rates.
fn a_checkpoint_without_rates_resumes() {
    for group in GROUPS {
        for format in ["bincode", "json"] {
            let resumed = |off: fn(usize) -> bool| {
                let dir = scratch(format);
                let write = format!("interval = {}\nformat = \"{format}\"", STOP - 1);
                run(&toml(group, false, &write, &[STOP]), 0, off, heats, &dir).unwrap();
                let read = format!("read = true\nformat = \"{format}\"");
                let config = toml(group, false, &read, &[STEPS - STOP]);
                let steps = run(&config, STOP, off, heats, &dir);
                let _ = std::fs::remove_dir_all(&dir);
                steps.unwrap_or_else(|stop| panic!("{group:?} {format}: {stop}"))
            };
            assert_same(&resumed(relaxes), &resumed(never), STOP, &format!("{group:?} {format}"));
        }
    }
}

/// The plugin's own temperature update never uses a rate that was left out.
fn the_temperature_update_refuses_a_missing_rate() {
    let dir = scratch("update");
    for group in GROUPS {
        let config = toml(group, true, "interval = 0", &[STEPS]);
        let message = run(&config, 0, relaxes, never, &dir).expect_err("the run must stop");
        assert!(message.contains("HeatPass left out the heat rate"), "{message}");
        assert!(run(&config, 0, never, never, &dir).is_ok());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        steps_without_the_pass_change_nothing_else,
        a_checkpoint_without_rates_resumes,
        the_temperature_update_refuses_a_missing_rate,
    ]);
}
