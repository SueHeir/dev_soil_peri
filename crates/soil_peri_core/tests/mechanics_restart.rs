//! Resuming checkpoints of the mechanical plugin groups in 2-D and 3-D.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Input;
use soil_peri_core::soil_print::PrintPlugin;

const DX: f64 = 1.0e-3;
const N: usize = 10;
const RESUMED_STEPS: usize = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    State,
    Bond,
    Aniso,
    Thermo,
    BondThermo,
    Poro,
}

#[derive(Clone, Debug)]
struct Case {
    group: Group,
    dim: usize,
    plane: &'static str,
    mech: &'static str,
    coupled: &'static str,
    critical_stretch: f64,
    /// Drops the plane condition from the checkpoint, as in files written before it was recorded.
    unrecorded: bool,
}

const fn case(group: Group, dim: usize, plane: &'static str) -> Case {
    Case {
        group,
        dim,
        plane,
        mech: "",
        coupled: "",
        critical_stretch: 0.004,
        unrecorded: false,
    }
}

const HEAT: &str = "thermal_expansion = 1.0e-5\nconductivity = 50.0\nheat_capacity = 2.0e6\n";
const PORE: &str = "biot_alpha = 0.8\ninitial_pressure = 1.0e5\n";

impl Case {
    fn toml(&self, steps: usize, restart: &str) -> String {
        let nz = if self.dim == 3 { 6 } else { 1 };
        let section = match self.group {
            Group::State | Group::Thermo | Group::Poro => "peri_state",
            Group::Bond | Group::BondThermo => "peri_bond",
            Group::Aniso => "peri_aniso",
        };
        let dim_name = ["one", "two", "three"][self.dim - 1];
        let coupled = match self.group {
            Group::Thermo | Group::BondThermo => {
                format!("[peri_thermal]\ndim = {}\n{HEAT}{}", self.dim, self.coupled)
            }
            Group::Poro => format!("[peri_poro]\ndim = \"{dim_name}\"\n{PORE}{}", self.coupled),
            _ => String::new(),
        };
        let pad = 8.0 * DX;
        let l = N as f64 * DX;
        let lz = nz as f64 * DX;
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1
[domain]
x_low = {lo}
x_high = {hi}
y_low = {lo}
y_high = {hi}
z_low = {lo}
z_high = {hz}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"
[neighbor]
skin_fraction = 1.1
bin_size = 0.0036
every = 1
sort_every = 0
[dev_soil_peri]
horizon = 0.00301
{plane}
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.25
density = 1000.0
critical_stretch = {s0:e}
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {lz}]
spacing = {DX}
dim = {dim}
[{section}]
partial_volume = "linear"
dim = {dim}
{mech}
{coupled}
[restart]
{restart}
[run]
steps = {steps}
dt = 1.0e-7
"#,
            lo = -pad,
            hi = l + pad,
            hz = lz + pad,
            s0 = self.critical_stretch,
            plane = self.plane,
            dim = self.dim,
            mech = self.mech,
        )
    }

    /// Zero, or the round-off of the implicit solver's sums over `points` in another order, once per resumed step.
    fn resume_tolerance(&self, points: usize) -> f64 {
        if self.coupled.contains("fixed_stress_implicit") {
            (points * RESUMED_STEPS) as f64 * f64::EPSILON
        } else {
            0.0
        }
    }

    /// Runs `steps` steps and returns every point's state as bits, sorted by tag, and the broken-bond count.
    fn run(&self, steps: usize, restart: &str, dir: &Path) -> Run {
        let mut app = App::new();
        app.add_resource(Config::from_str(&self.toml(steps, restart)));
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
        match self.group {
            Group::State => app.add_plugins(StateBasedDefaultPlugins),
            Group::Bond => app.add_plugins(BondBasedDefaultPlugins),
            Group::Aniso => app.add_plugins(AnisoBondBasedDefaultPlugins),
            Group::Thermo => app.add_plugins(ThermoMechDefaultPlugins),
            Group::BondThermo => app.add_plugins(BondThermoMechDefaultPlugins),
            Group::Poro => app.add_plugins(PoroelasticDefaultPlugins),
        };
        let coupled = self.group;
        app.add_update_system(
            move |mut atoms: ResMut<Atom>, run: Res<RunState>, registry: Res<AtomDataRegistry>| {
                if run.total_cycle > 0 {
                    return;
                }
                let n = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("kick");
                for i in 0..n {
                    let [x, y, z] = pd.ref_pos[i];
                    atoms.vel[i] = [
                        20.0 * (x / DX - 4.5).signum() + 2.0 * (300.0 * y).sin(),
                        3.0 * (500.0 * x).sin(),
                        200.0 * z,
                    ];
                }
                if matches!(coupled, Group::Thermo | Group::BondThermo) {
                    let mut th = registry.expect_mut::<PeriThermalAtom>("kick");
                    for i in 0..n {
                        th.temperature[i] = 300.0 + 2.0e3 * pd.ref_pos[i][0];
                    }
                }
                if coupled == Group::Poro {
                    let mut poro = registry.expect_mut::<PeriPoroAtom>("kick");
                    for i in 0..n {
                        poro.pore_pressure[i] = 1.0e5 + 1.0e7 * pd.ref_pos[i][0];
                    }
                }
            },
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        if self.unrecorded {
            app.add_update_system(
                |registry: Res<AtomDataRegistry>| {
                    registry.expect_mut::<PeriAtom>("forget").plane.fill(0.0);
                },
                ParticleSimScheduleSet::PostForce,
            );
        }
        let out = Arc::new(Mutex::new(Run::default()));
        let sink = Arc::clone(&out);
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let bonds = registry.expect::<BondStore>("record");
                let mut run = Run::default();
                for i in 0..atoms.nlocal() as usize {
                    let mut row = Vec::new();
                    row.extend(atoms.pos[i]);
                    row.extend(atoms.vel[i]);
                    row.extend(atoms.force[i]);
                    if coupled == Group::Poro {
                        let poro = registry.expect::<PeriPoroAtom>("record");
                        row.extend([poro.pore_pressure[i], poro.mobility[i], poro.prev_theta[i]]);
                    }
                    run.rows.push((atoms.tag[i], row));
                    let broken = |b: &&BondEntry| b.bond_type == BOND_BROKEN;
                    run.broken += bonds.bonds[i].iter().filter(broken).count();
                }
                run.rows.sort_by_key(|row| row.0);
                *sink.lock().unwrap() = run;
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );
        app.start();
        let run = std::mem::take(&mut *out.lock().unwrap());
        run
    }
}

/// Final `[pos, vel, force, ...]` of every point, by tag.
#[derive(Clone, Debug, Default, PartialEq)]
struct Run {
    rows: Vec<(u32, Vec<f64>)>,
    broken: usize,
}

impl Run {
    /// Largest difference in each recorded column, relative to that column's largest value.
    fn worst(&self, other: &Run) -> Vec<f64> {
        let tags = |run: &Run| run.rows.iter().map(|row| row.0).collect::<Vec<_>>();
        assert_eq!(tags(self), tags(other));
        let columns = self.rows[0].1.len();
        (0..columns)
            .map(|c| {
                let pairs = self.rows.iter().zip(&other.rows).map(|(a, b)| (a.1[c], b.1[c]));
                let (diff, scale) = pairs.fold((0.0f64, 1.0e-300f64), |(d, s), (a, b)| {
                    let step = if b.is_finite() { (a - b).abs() } else { f64::INFINITY };
                    (d.max(step), s.max(a.abs()))
                });
                diff / scale
            })
            .collect()
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("peri_mech_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn panic_message(run: impl FnOnce()) -> Option<String> {
    let payload = catch_unwind(AssertUnwindSafe(run)).err()?;
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
}

const STRESS: &str = "plane = \"stress\"";

fn assert_resumes(cases: &[Case]) {
    let mut failures = Vec::new();
    for case in cases {
        let dir = scratch("resume");
        let whole = case.run(21 + RESUMED_STEPS, "interval = 0", &dir);
        case.run(21, "interval = 20", &dir);
        let resumed = case.run(RESUMED_STEPS, "read = true", &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        eprintln!("{case:?}: {} broken bonds", whole.broken);
        let worst = whole.worst(&resumed);
        let tolerance = case.resume_tolerance(whole.rows.len());
        let close = resumed.broken == whole.broken && worst.iter().all(|&w| w <= tolerance);
        if whole != resumed && (tolerance == 0.0 || !close) {
            failures.push(format!("{case:?}: {worst:?}, tolerance {tolerance:.1e}"));
        }
        if (whole.broken == 0) != (case.critical_stretch > 1.0) {
            failures.push(format!("{case:?}: {} bonds broke", whole.broken));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A resumed run is bit-identical to an uninterrupted one.
fn mechanics_resume_exactly() {
    let analytic = Case {
        mech: "weighted_volume = \"analytic\"",
        ..case(Group::State, 2, "")
    };
    assert_resumes(&[
        case(Group::State, 2, ""),
        case(Group::State, 2, STRESS),
        analytic,
        case(Group::State, 3, ""),
        case(Group::Bond, 2, ""),
        case(Group::Bond, 2, STRESS),
        case(Group::Bond, 3, ""),
        case(Group::Aniso, 2, ""),
        case(Group::Thermo, 2, ""),
        case(Group::Thermo, 3, ""),
        case(Group::BondThermo, 2, STRESS),
        case(Group::BondThermo, 3, ""),
    ]);
}

/// A resumed poroelastic run equals an uninterrupted one, to round-off with the implicit scheme.
fn poroelastic_runs_resume_exactly() {
    let scheme = |dim, coupled| Case {
        coupled,
        ..case(Group::Poro, dim, "")
    };
    let mut cases = vec![
        scheme(3, "storage = 1.0e-9"),
        scheme(2, "storage = 1.0e-9"),
        scheme(3, "storage = 1.0e-9\ncoupling_scheme = \"fixed_stress_explicit\""),
        scheme(3, "storage = 1.0e-9\ncoupling_scheme = \"fixed_stress_implicit\""),
        scheme(3, "storage = 1.0e-9\ncoupling_scheme = \"undrained_explicit\""),
        scheme(3, "storage = 0.0\ncoupling_scheme = \"fixed_stress_implicit\""),
    ];
    let unbroken = |c: &Case| Case {
        critical_stretch: 10.0,
        ..c.clone()
    };
    cases.extend(cases.iter().map(unbroken).collect::<Vec<_>>());
    assert_resumes(&cases);
}

/// A 2-D checkpoint with another plane condition, or with none recorded, stops the run.
fn a_checkpoint_of_another_plane_condition_is_refused() {
    let mut failures = Vec::new();
    for group in [Group::State, Group::Bond, Group::Aniso, Group::BondThermo] {
        for (wrote, resumes, unrecorded) in [("", STRESS, false), (STRESS, "", false), ("", "", true)] {
            let dir = scratch("plane");
            let written = Case {
                unrecorded,
                ..case(group, 2, wrote)
            };
            written.run(3, "interval = 2", &dir);
            let message = panic_message(|| {
                case(group, 2, resumes).run(1, "read = true", &dir);
            });
            std::fs::remove_dir_all(&dir).unwrap();
            let clear = message.as_deref().is_some_and(|m| {
                m.contains("cannot resume this checkpoint") && m.contains("plane")
            });
            if !clear {
                failures.push(format!("{written:?} -> {resumes:?}: {message:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        mechanics_resume_exactly,
        poroelastic_runs_resume_exactly,
        a_checkpoint_of_another_plane_condition_is_refused,
    ]);
}
