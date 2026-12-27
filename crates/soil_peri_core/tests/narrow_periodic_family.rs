//! Every family builder refuses a periodic axis on which a neighbour is within reach through two images.

use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Input;
use soil_peri_core::soil_print::PrintPlugin;

const DX: f64 = 1.0e-3;
const NX: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    State,
    Bond,
    Aniso,
    Corr,
    Heat,
    Pressure,
}

const GROUPS: [Group; 6] = [
    Group::State,
    Group::Bond,
    Group::Aniso,
    Group::Corr,
    Group::Heat,
    Group::Pressure,
];

/// A lattice `width` cells across its periodic directions, with a horizon in cells.
#[derive(Clone, Copy, Debug)]
struct Case {
    group: Group,
    dim: usize,
    width: usize,
    horizon: f64,
    linear: bool,
}

/// Fewest and most bonds of a point at mid-length, and whether any partner is listed twice, over all ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Families {
    fewest: usize,
    most: usize,
    repeated: bool,
}

fn ranks() -> usize {
    std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |v| v.parse().unwrap())
}

impl Case {
    fn toml(&self) -> String {
        let (length, side) = (NX as f64 * DX, self.width as f64 * DX);
        let scheme = if self.linear { "linear" } else { "none" };
        let mechanics = format!("partial_volume = \"{scheme}\"\ndim = {}", self.dim);
        let section = match self.group {
            Group::State => format!("[peri_state]\n{mechanics}\n"),
            Group::Bond => format!("[peri_bond]\n{mechanics}\n"),
            Group::Aniso => format!("[peri_aniso]\n{mechanics}\n"),
            Group::Corr => format!("[peri_corr]\n{mechanics}\n"),
            Group::Heat => format!("[peri_thermal]\ndim = {}\n", self.dim),
            Group::Pressure => format!(
                "[peri_state]\n{mechanics}\n[peri_poro]\ndim = \"{}\"\n",
                ["two", "three"][self.dim - 2]
            ),
        };
        let (thickness, z_low, z_high, bz) = if self.dim == 3 {
            (side, 0.0, side, "periodic")
        } else {
            (DX, -9.0 * DX, 9.0 * DX, "fixed")
        };
        format!(
            r#"
[comm]
processors_x = {}
processors_y = 1
processors_z = 1
[domain]
x_low = {}
x_high = {}
y_low = 0.0
y_high = {side}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "{bz}"
[neighbor]
skin_fraction = 1.1
bin_size = {}
every = 1
sort_every = 0
[dev_soil_peri]
horizon = {}
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{length}, {side}, {thickness}]
spacing = {DX}
dim = {}
{section}
[run]
steps = 1
dt = 1.0e-12
"#,
            ranks(),
            -15.0 * DX,
            length + 15.0 * DX,
            1.2 * self.horizon * DX,
            self.horizon * DX,
            self.dim,
        )
    }

    fn families(&self) -> Families {
        self.families_of(&self.toml(), None, false)
    }

    /// Families of a run that writes or reads checkpoints in `dir`; `old` writes them without the box.
    fn families_of(&self, toml: &str, dir: Option<String>, old: bool) -> Families {
        let mut app = App::new();
        app.add_resource(Config::from_str(toml));
        app.add_resource(Input {
            filename: String::new(),
            output_dir: dir,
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
            Group::Corr => app.add_plugins(CorrespondenceDefaultPlugins),
            Group::Heat => app.add_plugins(ThermalDefaultPlugins),
            Group::Pressure => app
                .add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(SyncTimestepPlugin)
                .add_plugins(PeriStateDataPlugin)
                .add_plugins(PeriPoroDarcyOnlyPlugin),
        };
        let out = Arc::new(Mutex::new(Families::default()));
        let sink = Arc::clone(&out);
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
                let store = registry.expect::<BondStore>("families");
                let (mut fewest, mut most, mut repeated) = (f64::MAX, 0.0f64, 0.0);
                for i in 0..atoms.nlocal() as usize {
                    let bonds = &store.bonds[i];
                    if (atoms.pos[i][0] - 0.5 * NX as f64 * DX).abs() < DX {
                        fewest = fewest.min(bonds.len() as f64);
                        most = most.max(bonds.len() as f64);
                    }
                    let partners: HashSet<u32> = bonds.iter().map(|b| b.partner_tag).collect();
                    if partners.len() != bonds.len() {
                        repeated = 1.0;
                    }
                }
                *sink.lock().unwrap() = Families {
                    fewest: comm.all_reduce_min_f64(fewest) as usize,
                    most: -comm.all_reduce_min_f64(-most) as usize,
                    repeated: comm.all_reduce_sum_f64(repeated) > 0.0,
                };
            },
            ParticleSimScheduleSet::PostForce,
        );
        if old {
            app.add_update_system(
                |registry: Res<AtomDataRegistry>| {
                    let mut pd = registry.expect_mut::<PeriAtom>("old");
                    pd.displacement.fill([f64::NAN; 3]);
                },
                ParticleSimScheduleSet::FinalIntegration,
            );
        }
        app.start();
        let families = *out.lock().unwrap();
        families
    }

    /// The panic message on this rank, or the families if the lattice is accepted.
    fn refusal(&self) -> Result<String, Families> {
        match catch_unwind(AssertUnwindSafe(|| self.families())) {
            Ok(families) => Err(families),
            Err(payload) => Ok(payload.downcast_ref::<String>().cloned().unwrap_or_default()),
        }
    }

    /// Bonds of a point in an unbounded lattice.
    fn unbounded(&self) -> usize {
        // Heat conduction without mechanics has no partial volumes.
        let linear = self.linear && self.group != Group::Heat;
        let reach = self.horizon + if linear { 0.5 } else { 0.0 };
        let layers = if self.dim == 3 { 4 } else { 0 };
        let mut n = 0;
        for k in -layers..=layers {
            for j in -4..=4i32 {
                for i in -4..=4i32 {
                    let r2 = i * i + j * j + k * k;
                    n += usize::from(r2 > 0 && f64::from(r2).sqrt() < reach);
                }
            }
        }
        n
    }
}

/// Every group in 2-D and 3-D at two horizons, with the narrowest width that loses no bond.
fn sweep() -> Vec<(Case, usize)> {
    let mut cases = Vec::new();
    for group in GROUPS {
        for dim in [2, 3] {
            if dim == 2 && group == Group::Corr {
                continue;
            }
            for (horizon, narrowest) in [(2.01, 5), (3.01, 7)] {
                let case = Case {
                    group,
                    dim,
                    width: narrowest,
                    horizon,
                    linear: true,
                };
                cases.push((case, narrowest));
            }
        }
    }
    cases
}

fn wide_enough_lattices_keep_every_bond() {
    let mut failures = Vec::new();
    for (case, narrowest) in sweep() {
        for width in [narrowest, narrowest + 1] {
            let case = Case { width, ..case };
            let n = case.unbounded();
            let whole = Families {
                fewest: n,
                most: n,
                repeated: false,
            };
            match case.refusal() {
                Err(families) if families == whole => {}
                other => failures.push(format!("{case:?}: {other:?}, expected {n} bonds")),
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Every rank stops with the same message, also where it owns no point.
fn narrow_lattices_are_refused_on_every_rank() {
    let mut failures = Vec::new();
    for (case, narrowest) in sweep() {
        let search = case.horizon + if case.group == Group::Heat { 0.0 } else { 0.5 };
        let minimum = format!("must be wider than {:.6e} m", 2.0 * search * DX);
        for width in 1..narrowest {
            let case = Case { width, ..case };
            match case.refusal() {
                Ok(m) if m.contains("periodic y axis is too narrow") && m.contains(&minimum) => {}
                other => failures.push(format!("{case:?}: {other:?}")),
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A neighbour at half the width is one point at two images: refused if it has weight, else listed once.
fn a_neighbour_at_half_the_width_is_never_counted_twice() {
    let mut failures = Vec::new();
    for group in GROUPS {
        let at_half = |horizon, linear| Case {
            group,
            dim: 3,
            width: 6,
            horizon,
            linear,
        };
        let weighted = at_half(3.0 + 1.0e-6, false).refusal();
        if !weighted.as_ref().is_ok_and(|m| m.contains("too narrow")) {
            failures.push(format!("{group:?} with weight at half the width: {weighted:?}"));
        }
        let weightless = at_half(2.5, true).refusal();
        if !weightless.as_ref().is_err_and(|f| !f.repeated) {
            failures.push(format!("{group:?} without weight at half the width: {weightless:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A checkpoint whose families miss bonds stops every rank; one with whole families resumes.
///
/// Only old checkpoints can miss bonds. New ones record the box in which the families are whole.
fn checkpoints_of_narrow_lattices_are_refused_on_every_rank() {
    let mut failures = Vec::new();
    for (case, narrowest) in sweep() {
        for (width, old) in [(narrowest - 1, true), (narrowest - 1, false), (narrowest, true)] {
            let case = Case { width, ..case };
            let name = format!(
                "peri_narrow_{}_{}_{}_{}_{width}",
                std::os::unix::process::parent_id(),
                ranks(),
                case.group as usize,
                case.dim
            );
            let dir = std::env::temp_dir().join(name);
            let path = Some(dir.to_string_lossy().into_owned());
            // The box that writes the checkpoint has room beside the lattice, so it is not refused.
            let box_line = |cells: usize| format!("y_high = {}\n", cells as f64 * DX);
            let restart = |setting: &str| format!("{}\n[restart]\n{setting}\n", case.toml());
            let roomy = |toml: String| {
                let z_line = box_line(width).replace('y', "z");
                toml.replace(&box_line(width), &box_line(width + 9))
                    .replace(&z_line, &box_line(width + 9).replace('y', "z"))
            };
            let narrow = width < narrowest;
            let written = restart("interval = 1");
            let written = if narrow { roomy(written) } else { written };
            case.families_of(&written, path.clone(), old);
            let resumed = catch_unwind(AssertUnwindSafe(|| {
                case.families_of(&restart("read = true"), path, false)
            }));
            let _ = std::fs::remove_dir_all(&dir);
            let message = resumed.as_ref().err().map(|payload| {
                payload.downcast_ref::<String>().cloned().unwrap_or_default()
            });
            let refused = message.as_deref().is_some_and(|m| {
                m.contains("cannot resume this checkpoint") && m.contains("periodic y axis is too narrow")
            });
            let missing = narrow && old;
            if refused != missing || message.is_some() != missing {
                failures.push(format!("{case:?}: {resumed:?} {message:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        wide_enough_lattices_keep_every_bond,
        narrow_lattices_are_refused_on_every_rank,
        a_neighbour_at_half_the_width_is_never_counted_twice,
        checkpoints_of_narrow_lattices_are_refused_on_every_rank,
    ]);
}
