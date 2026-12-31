//! Bonds across a periodic boundary stay exact while the body shears, turns, breaks and flies,
//! and while the box changes size.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Input;
use soil_peri_core::soil_peri_atom::deformed_bond;
use soil_peri_core::soil_print::PrintPlugin;

const DX: f64 = 1.0e-3;
const NX: usize = 12;
const DT: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    State,
    /// State-based with the correction that depends on the reference bond directions.
    Directional,
    Bond,
    Aniso,
    Corr,
    Thermo,
    BondThermo,
    Poro,
    /// Correspondence with a mirrored collar in the first four layers along x.
    Roller,
}

const GROUPS: [Group; 8] = [
    Group::State,
    Group::Directional,
    Group::Bond,
    Group::Aniso,
    Group::Corr,
    Group::Thermo,
    Group::BondThermo,
    Group::Poro,
];

/// How the body moves.
#[derive(Clone, Copy, Debug)]
enum Motion {
    /// Displacement gradient `du_a/dx_b` in the x-y plane and drift in cells, reached linearly.
    Gradient([[f64; 2]; 2], [f64; 2]),
    /// Turns by this many degrees at a uniform stretch, while drifting by this many cells in y.
    Turn(f64, f64),
    /// Three pieces along x drift in y by these numbers of cells.
    Pieces([f64; 3]),
    /// Free motion from uneven initial velocities, fast enough to break bonds.
    Fracture,
}

/// A block of `cells` cells in y inside a box that is periodic in y and `width` cells wide.
#[derive(Clone, Copy, Debug)]
struct Case {
    group: Group,
    dim: usize,
    cells: usize,
    width: usize,
    steps: usize,
    motion: Motion,
    /// Final width of the box and of everything in it, relative to the first one.
    stretch: f64,
    /// Width of the box in which a checkpoint is resumed.
    resume_width: Option<f64>,
}

/// Force on every point, ordered by reference position with x first, and the number of broken bonds.
#[derive(Clone, Debug, Default, PartialEq)]
struct Outcome {
    force: Vec<[f64; 3]>,
    broken: f64,
}

fn ranks() -> usize {
    std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |v| v.parse().unwrap())
}

impl Case {
    /// Width of the box after `step` steps, which starts to change with the second one.
    fn box_width(&self, step: usize) -> f64 {
        let done = (step as f64 / (self.steps - 1) as f64).min(1.0);
        self.width as f64 * DX * (1.0 + (self.stretch - 1.0) * done)
    }

    /// Settings of a run that starts after `start` steps.
    fn toml(&self, extra: &str, start: usize, steps: usize) -> String {
        let dim = self.dim;
        let section = match self.group {
            Group::State | Group::Directional | Group::Thermo | Group::Poro => "peri_state",
            Group::Bond | Group::BondThermo => "peri_bond",
            Group::Aniso => "peri_aniso",
            Group::Corr | Group::Roller => "peri_corr",
        };
        let coupled = match self.group {
            Group::Thermo | Group::BondThermo => format!(
                "[peri_thermal]\ndim = {dim}\nthermal_expansion = 1.0e-3\n\
                 initial_temperature = 400.0\nreference_temperature = 300.0\nupdate_temperature = false\n"
            ),
            Group::Poro => {
                "[peri_poro]\ndim = \"two\"\ninitial_pressure = 1.0e8\nupdate_pressure = false\n"
                    .to_string()
            }
            _ => String::new(),
        };
        let correction = match self.group {
            Group::Directional => "surface_correction = \"directional\"",
            _ => "",
        };
        let (density, breaking) = match self.motion {
            Motion::Fracture => (1.0e3, "critical_stretch = 0.02"),
            Motion::Pieces(_) => (1.0e18, "critical_stretch = 0.3"),
            _ => (1.0e18, ""),
        };
        let (thickness, low, high, bz) = match dim {
            3 if planar(self.group) == 2 => {
                (self.cells as f64 * DX, 0.0, self.width as f64 * DX, "periodic")
            }
            3 => (3.0 * DX, -9.0 * DX, 12.0 * DX, "fixed"),
            _ => (DX, -9.0 * DX, 12.0 * DX, "fixed"),
        };
        // Lees-Edwards shear needs a second periodic direction.
        let bx = if extra.contains("xy =") { "periodic" } else { "fixed" };
        format!(
            r#"
[comm]
processors_x = {}
processors_y = 1
processors_z = 1
[domain]
x_low = -0.030
x_high = 0.042
y_low = 0.0
y_high = {}
z_low = {low}
z_high = {high}
boundary_x = "{bx}"
boundary_y = "periodic"
boundary_z = "{bz}"
[neighbor]
skin_fraction = 2.0
bin_size = 0.0025
every = 1
[dev_soil_peri]
horizon = 0.00201
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = {density:e}
{breaking}
[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{}, {}, {thickness}]
spacing = {DX}
dim = {dim}
[{section}]
partial_volume = "linear"
dim = {dim}
{correction}
{coupled}
[run]
steps = {}
dt = {DT}
"#,
            ranks(),
            self.resume_width.unwrap_or(self.box_width(start)),
            NX as f64 * DX,
            self.cells as f64 * DX,
            steps,
        )
    }

    /// Velocity that carries the point at reference position `x` through step `step`.
    fn velocity(&self, x: [f64; 3], step: usize) -> Option<[f64; 3]> {
        let c = [
            x[0] - 0.5 * NX as f64 * DX,
            x[1] - 0.5 * self.cells as f64 * DX,
        ];
        let moving = (self.steps - 1) as f64;
        let place = |s: f64| match self.motion {
            Motion::Gradient(g, drift) => [0, 1]
                .map(|a| s * (g[a][0] * c[0] + g[a][1] * c[1] + drift[a] * DX)),
            Motion::Turn(degrees, drift) => {
                let (sin, cos) = (s * degrees).to_radians().sin_cos();
                let r = 1.0 + 0.05 * s;
                [r * (cos * c[0] - sin * c[1]), r * (sin * c[0] + cos * c[1]) + s * drift * DX]
            }
            Motion::Pieces(drift) => {
                [0.0, s * (drift[(x[0] / DX) as usize * 3 / NX] * DX + 0.02 * c[1])]
            }
            Motion::Fracture => [0.0; 2],
        };
        if matches!(self.motion, Motion::Fracture) {
            let wave = |k: f64, phase: f64| (k * x[0] / DX + phase * x[1] / DX + x[2] / DX).sin();
            let start = [60.0 * wave(2.1, 1.3), 60.0 * wave(1.7, 2.9) + 40.0, 25.0 * wave(0.9, 2.3)];
            return (step == 1).then_some(if self.dim == 2 { [start[0], start[1], 0.0] } else { start });
        }
        // The first step builds the families, so the body moves from the second on.
        // Only the mirror moves a collar.
        if step == 0 || (self.group == Group::Roller && x[0] < 4.0 * DX) {
            return Some([0.0; 3]);
        }
        let (from, to) = (place((step - 1) as f64 / moving), place(step as f64 / moving));
        let scale = self.box_width(step) / self.box_width(0);
        Some([(to[0] - from[0]) / DT, scale * (to[1] - from[1]) / DT, 0.0])
    }

    fn run(&self) -> Outcome {
        self.run_with("", self.steps, None, false)
    }

    /// Runs with extra settings; `untracked` writes checkpoints as they were before displacements were stored.
    fn run_with(&self, extra: &str, steps: usize, dir: Option<String>, untracked: bool) -> Outcome {
        let reads = extra.contains("read = true");
        let start = if reads { self.steps / 2 } else { 0 };
        let mut app = App::new();
        app.add_resource(Config::from_str(&format!("{}\n{extra}", self.toml(extra, start, steps))));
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
            Group::State | Group::Directional => app.add_plugins(StateBasedDefaultPlugins),
            Group::Bond => app.add_plugins(BondBasedDefaultPlugins),
            Group::Aniso => app.add_plugins(AnisoBondBasedDefaultPlugins),
            Group::Corr => app.add_plugins(CorrespondenceDefaultPlugins),
            Group::Thermo => app.add_plugins(ThermoMechDefaultPlugins),
            Group::BondThermo => app.add_plugins(BondThermoMechDefaultPlugins),
            Group::Poro => app.add_plugins(PoroelasticDefaultPlugins),
            Group::Roller => {
                let face = 4.0 * DX;
                let plane = RollerSymmetryPlane::new(0, RollerSymmetrySide::Low, face, face);
                app.add_plugins(CorrespondenceDefaultPlugins)
                    .add_plugins(RollerSymmetryCollarPlugin::new(RollerSymmetryCollarConfig {
                        planes: vec![plane],
                        ..Default::default()
                    }))
            }
        };
        let case = *self;
        if case.group == Group::Corr && matches!(case.motion, Motion::Pieces(_)) {
            app.add_update_system(
                break_stretched_bonds.before("peri_corr_kinematics"),
                ParticleSimScheduleSet::PreForce,
            );
        }
        if extra.contains("[deform]") {
            app.add_plugins(DeformPlugin);
        }
        if self.stretch != 1.0 {
            app.add_update_system(
                move |mut atoms: ResMut<Atom>, mut domain: ResMut<Domain>, run: Res<RunState>| {
                    let scale = case.box_width(run.total_cycle) / domain.size[1];
                    let nlocal = atoms.nlocal() as usize;
                    for x in atoms.pos.iter_mut().take(nlocal) {
                        x[1] *= scale;
                    }
                    let domain = &mut *domain;
                    domain.boundaries_high[1] *= scale;
                    domain.sub_domain_low[1] *= scale;
                    domain.sub_domain_high[1] *= scale;
                    domain.update_derived();
                    domain.bounds_changed = true;
                },
                ParticleSimScheduleSet::PreInitialIntegration,
            );
        }
        app.add_update_system(
            move |mut atoms: ResMut<Atom>, run: Res<RunState>, registry: Res<AtomDataRegistry>| {
                let pd = registry.expect::<PeriAtom>("motion");
                for i in 0..atoms.nlocal() as usize {
                    if let Some(v) = case.velocity(pd.ref_pos[i], run.total_cycle) {
                        atoms.vel[i] = v;
                    }
                }
            },
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        let out = Arc::new(Mutex::new(Outcome::default()));
        let sink = Arc::clone(&out);
        let mut step = 0;
        app.add_update_system(
            move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
                step += 1;
                if step < steps {
                    return;
                }
                let store = registry.expect::<BondStore>("outcome");
                let nlocal = atoms.nlocal() as usize;
                let layers = match (case.dim, case.group) {
                    (3, group) if planar(group) == 3 => 3,
                    (3, _) => case.cells,
                    _ => 1,
                };
                let pd = registry.expect::<PeriAtom>("outcome");
                let mut force = vec![[0.0f64; 3]; NX * case.cells * layers];
                let mut broken = 0.0;
                for i in 0..nlocal {
                    let [x, y, z] = pd.ref_pos[i].map(|x| (x / DX).max(0.0) as usize);
                    force[x + NX * (y + case.cells * z)] = atoms.force[i];
                    broken += store.bonds[i].iter().filter(|b| b.bond_type != 0).count() as f64;
                }
                for value in force.iter_mut().flatten() {
                    *value = comm.all_reduce_sum_f64(*value);
                }
                *sink.lock().unwrap() = Outcome {
                    force,
                    broken: comm.all_reduce_sum_f64(broken),
                };
            },
            ParticleSimScheduleSet::PostForce,
        );
        if untracked {
            app.add_update_system(
                |registry: Res<AtomDataRegistry>| {
                    let mut pd = registry.expect_mut::<PeriAtom>("untracked");
                    pd.displacement.fill([f64::NAN; 3]);
                },
                ParticleSimScheduleSet::FinalIntegration,
            );
        }
        app.start();
        let outcome = std::mem::take(&mut *out.lock().unwrap());
        outcome
    }
}

/// Breaks bonds at the critical stretch of the other tiers, as correspondence breaks none itself.
fn break_stretched_bonds(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    domain: Res<Domain>,
) {
    let pd = registry.expect::<PeriAtom>("break_stretched_bonds");
    let mut store = registry.expect_mut::<BondStore>("break_stretched_bonds");
    let rows: HashMap<u32, usize> = atoms
        .tag
        .iter()
        .enumerate()
        .map(|(j, &tag)| (tag, j))
        .collect();
    let longest = 1.0 + table.critical_stretch_ij(0, 0);
    for i in 0..atoms.nlocal() as usize {
        for bond in &mut store.bonds[i] {
            let j = rows[&bond.partner_tag];
            let d = std::array::from_fn(|k| atoms.pos[j][k] - atoms.pos[i][k]);
            let y = deformed_bond(d, &pd, i, j, domain.periodic_flags(), domain.size);
            if y.iter().map(|y| y * y).sum::<f64>().sqrt() > longest * bond.r0 {
                bond.bond_type = 1;
            }
        }
    }
}

/// Largest force difference relative to the largest force.
fn difference(a: &Outcome, b: &Outcome) -> f64 {
    let largest = b.force.iter().flatten().fold(0.0f64, |m, f| m.max(f.abs()));
    let pairs = a.force.iter().flatten().zip(b.force.iter().flatten());
    pairs.fold(0.0, |m: f64, (x, y)| if (x - y).is_nan() { f64::NAN } else { m.max((x - y).abs()) })
        / largest
}

/// Compares each narrow case with the same body in a box of `wide` cells.
fn same_as_wide(cases: Vec<Case>, wide: usize, tolerance: f64) {
    let mut failures = Vec::new();
    for case in cases {
        let narrow = std::panic::catch_unwind(|| case.run());
        let reference = Case { width: wide, ..case }.run();
        let Ok(narrow) = narrow else {
            failures.push(format!("{case:?}: stopped"));
            continue;
        };
        let off = difference(&narrow, &reference);
        if off.is_nan() || off > tolerance || narrow.broken != reference.broken {
            failures.push(format!(
                "{case:?}: forces off by {off:.1e}, broken {} and {}",
                narrow.broken, reference.broken
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn planar(group: Group) -> usize {
    if matches!(group, Group::Corr | Group::Roller | Group::Directional) {
        3
    } else {
        2
    }
}

/// Mean force on each layer along x, and the broken bonds per cell across.
fn slab_layers(outcome: &Outcome, width: usize) -> Outcome {
    let rows = (outcome.force.len() / NX) as f64;
    let mut mean = vec![[0.0; 3]; NX];
    for (n, force) in outcome.force.iter().enumerate() {
        for (sum, f) in mean[n % NX].iter_mut().zip(force) {
            *sum += f / rows;
        }
    }
    Outcome {
        force: mean,
        broken: outcome.broken / width as f64,
    }
}

/// Compares a slab that spans a narrow box with one that spans a wide box, layer by layer along x.
fn layers_differ(slab: Case) -> f64 {
    let layers = |width: usize| -> Outcome {
        let outcome = Case { cells: width, width, ..slab }.run();
        slab_layers(&outcome, width)
    };
    match std::panic::catch_unwind(|| layers(slab.width)) {
        Ok(narrow) => difference(&narrow, &layers(12)),
        Err(_) => f64::NAN,
    }
}

/// A sheared slab has the forces of a wide one, also while it crosses the box.
fn sheared_slabs_match_wide_ones() {
    let mut failures = Vec::new();
    for group in GROUPS {
        for (width, shear) in [(5, 0.05), (5, 0.8), (5, 1.5), (5, -1.5), (6, 1.5)] {
            let off = layers_differ(Case {
                group,
                dim: planar(group),
                cells: width,
                width,
                steps: 100,
                motion: Motion::Gradient([[0.02, 0.0], [shear, 0.0]], [9.0, 23.0]),
                stretch: 1.0,
                resume_width: None,
            });
            if off.is_nan() || off > 1.0e-9 {
                failures.push(format!("{group:?} {width} cells, shear {shear}: off by {off:.1e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A slab in a box that is stretched or squeezed has the forces of one in a wide box.
fn boxes_that_change_size_match_wide_ones() {
    let still = Motion::Gradient([[0.0; 2]; 2], [0.0; 2]);
    let moving = Motion::Gradient([[0.02, 0.0], [0.8, 0.0]], [9.0, 23.0]);
    let mut failures = Vec::new();
    for group in GROUPS {
        for (width, stretch) in [(6, 1.4), (5, 0.75), (5, 1.2), (6, 0.65), (6, 1.7), (5, 1.0001)] {
            for motion in [still, moving] {
                let off = layers_differ(Case {
                    group,
                    dim: planar(group),
                    cells: width,
                    width,
                    steps: 100,
                    motion,
                    stretch,
                    resume_width: None,
                });
                if off.is_nan() || off > 1.0e-9 {
                    failures.push(format!(
                        "{group:?} {width} cells to {stretch}, {motion:?}: off by {off:.1e}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Turning blocks, flying pieces and debris match a wide box that changes size alike.
fn free_bodies_match_while_the_box_changes() {
    let mut cases = Vec::new();
    for group in GROUPS {
        for stretch in [0.9, 1.5] {
            for motion in [Motion::Turn(360.0, 31.0), Motion::Pieces([40.0, 0.0, -33.0])] {
                cases.push(Case {
                    group,
                    dim: planar(group),
                    cells: 3,
                    width: 6,
                    steps: 200,
                    motion,
                    stretch,
                    resume_width: None,
                });
            }
        }
    }
    same_as_wide(cases, 24, 1.0e-9);
    let debris = |group, dim, steps| Case { stretch: 1.3, ..fracture(group, dim, steps) };
    let cases = vec![
        debris(Group::State, 2, 1000),
        debris(Group::Bond, 2, 1000),
        debris(Group::State, 3, 400),
    ];
    same_as_wide(cases, 24, 1.0e-6);
}

/// Points of a mirrored collar follow their partners across the periodic boundary.
fn mirrored_collars_cross_the_boundary() {
    for drift in [0.7, 23.0, -31.0] {
        let off = layers_differ(Case {
            group: Group::Roller,
            dim: 3,
            cells: 5,
            width: 5,
            steps: 100,
            motion: Motion::Gradient([[0.05, 0.0], [0.0, 0.0]], [0.0, drift]),
            stretch: 1.0,
            resume_width: None,
        });
        assert!(off < 1.0e-9, "drift by {drift} cells: off by {off:.1e}");
    }
}

/// A free block turns by half and whole turns in a box of `2m + 2` cells.
fn turning_blocks_match_a_wide_box() {
    let mut cases = Vec::new();
    for group in GROUPS {
        for degrees in [90.0, 180.0, 360.0, -540.0] {
            cases.push(Case {
                group,
                dim: planar(group),
                cells: 3,
                width: 6,
                steps: 200,
                motion: Motion::Turn(degrees, 31.0),
                stretch: 1.0,
                resume_width: None,
            });
        }
    }
    same_as_wide(cases, 24, 1.0e-9);
}

/// Pieces of a body pass through the box several times in opposite directions.
fn flying_pieces_match_a_wide_box() {
    let mut cases = Vec::new();
    for group in GROUPS {
        for drift in [[40.0, 0.0, -33.0], [7.0, 19.0, 25.0]] {
            cases.push(Case {
                group,
                dim: planar(group),
                cells: 3,
                width: 6,
                steps: 200,
                motion: Motion::Pieces(drift),
                stretch: 1.0,
                resume_width: None,
            });
        }
    }
    same_as_wide(cases, 24, 1.0e-9);
}

fn fracture(group: Group, dim: usize, steps: usize) -> Case {
    Case {
        group,
        dim,
        cells: 3,
        width: 6,
        steps,
        motion: Motion::Fracture,
        stretch: 1.0,
        resume_width: None,
    }
}

/// A body that breaks into turning debris does so as in a wide box.
fn fracture_matches_a_wide_box() {
    let cases = vec![
        fracture(Group::State, 2, 1500),
        fracture(Group::Bond, 2, 1500),
        fracture(Group::Aniso, 2, 1500),
        fracture(Group::State, 3, 600),
        fracture(Group::Bond, 3, 600),
    ];
    for case in &cases {
        let broken = case.run().broken;
        assert!(broken > 20.0, "{case:?} broke {broken} bonds");
    }
    same_as_wide(cases, 24, 1.0e-6);
}

impl Case {
    /// The run resumed at half time from a checkpoint.
    fn resumed(&self, untracked: bool) -> std::thread::Result<Outcome> {
        self.resumed_in(self.box_width(self.steps / 2), untracked)
    }

    /// [`Self::resumed`] in a box that is `width` wide instead of the one that wrote the checkpoint.
    fn resumed_in(&self, width: f64, untracked: bool) -> std::thread::Result<Outcome> {
        let name = format!(
            "peri_images_{}_{}_{}_{}",
            std::os::unix::process::parent_id(),
            ranks(),
            self.group as usize,
            self.dim
        );
        let dir = std::env::temp_dir().join(name);
        let path = Some(dir.to_string_lossy().into_owned());
        let half = self.steps / 2;
        let write = format!("[restart]\ninterval = {half}");
        self.run_with(&write, half + 1, path.clone(), untracked);
        let resumed = std::panic::catch_unwind(|| {
            let resuming = Case { resume_width: Some(width), ..*self };
            resuming.run_with("[restart]\nread = true", self.steps - half - 1, path, false)
        });
        let _ = std::fs::remove_dir_all(&dir);
        resumed
    }
}

/// Cases whose bonds are all shorter than half the box, and one with longer ones.
fn cases_to_resume() -> (Vec<Case>, Vec<Case>) {
    let (mut short, mut long) = (Vec::new(), Vec::new());
    for group in GROUPS {
        let block = Case {
            group,
            dim: planar(group),
            cells: 3,
            width: 6,
            steps: 200,
            motion: Motion::Turn(360.0, 31.0),
            stretch: 1.0,
            resume_width: None,
        };
        short.push(block);
        long.push(Case {
            cells: 5,
            width: 5,
            motion: Motion::Gradient([[0.02, 0.0], [2.4, 0.0]], [9.0, 23.0]),
            ..block
        });
    }
    short.extend(short.clone().into_iter().map(|case| Case { stretch: 1.4, ..case }));
    long.extend(long.clone().into_iter().map(|case| Case { stretch: 0.75, ..case }));
    short.extend([
        fracture(Group::State, 2, 1000),
        fracture(Group::Bond, 2, 1000),
        fracture(Group::State, 3, 400),
    ]);
    (short, long)
}

/// A run resumed in the middle ends like the uninterrupted one.
fn resumed_runs_match_uninterrupted_ones() {
    let (short, long) = cases_to_resume();
    let mut failures = Vec::new();
    for case in short.into_iter().chain(long) {
        let whole = case.run();
        let off = case.resumed(false).map(|resumed| {
            let same_bonds = resumed.broken == whole.broken;
            if same_bonds { difference(&resumed, &whole) } else { f64::NAN }
        });
        if !off.as_ref().is_ok_and(|&off| off < 1.0e-9) {
            failures.push(format!("{case:?}: {:?}", off.ok()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Checkpoints without displacements resume identically if every bond is short, and are refused otherwise.
fn untracked_checkpoints_are_recovered_or_refused() {
    let (short, long) = cases_to_resume();
    let mut failures = Vec::new();
    for case in short.into_iter().filter(|case| case.stretch == 1.0) {
        let (tracked, untracked) = (case.resumed(false).ok(), case.resumed(true).ok());
        if tracked.is_none() || untracked != tracked {
            failures.push(format!("{case:?} resumed differently"));
        }
    }
    for case in long.into_iter().filter(|case| case.stretch == 1.0) {
        let message = case.resumed(true).err().map(message);
        if !message.as_deref().is_some_and(|m| m.contains("crossings cannot be recovered")) {
            failures.push(format!("{case:?} was not refused: {message:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn message(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload.downcast_ref::<&str>().map_or(String::new(), |m| m.to_string()),
    }
}

/// A checkpoint of a slab is refused in a box of another width, with or without its record of the width.
fn checkpoints_need_the_box_that_wrote_them() {
    let mut failures = Vec::new();
    for group in GROUPS {
        let slab = Case {
            group,
            dim: planar(group),
            cells: 6,
            width: 6,
            steps: 100,
            motion: Motion::Gradient([[0.02, 0.0], [0.1, 0.0]], [0.0; 2]),
            stretch: 1.3,
            resume_width: None,
        };
        let (first, now) = (slab.box_width(0), slab.box_width(slab.steps / 2));
        for (width, untracked, expected) in [
            (first, false, "Set [domain] to the width"),
            (now, true, "built in a periodic box of another width"),
        ] {
            let refusal = slab.resumed_in(width, untracked).err().map(message);
            if !refusal.as_deref().is_some_and(|m| m.contains(expected)) {
                failures.push(format!("{group:?} untracked {untracked}: {refusal:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A run stopped while the box changes resumes in the written width, also rounded, but in no other.
fn checkpoints_need_the_exact_width() {
    let mut failures = Vec::new();
    for group in GROUPS {
        for stretch in [1.3, 0.75] {
            let slab = Case {
                group,
                dim: planar(group),
                cells: 6,
                width: 6,
                steps: 100,
                motion: Motion::Gradient([[0.02, 0.0], [0.1, 0.0]], [0.0; 2]),
                stretch,
                resume_width: None,
            };
            let (whole, now) = (slab.run(), slab.box_width(slab.steps / 2));
            let rounded: f64 = format!("{now:.6e}").parse().unwrap();
            for width in [now, rounded, now * (1.0 + 5.0e-7), now * (1.0 - 5.0e-7)] {
                let off = slab.resumed_in(width, false).map(|resumed| difference(&resumed, &whole));
                if !off.as_ref().is_ok_and(|&off| off < 1.0e-4) {
                    let off = off.map_err(message);
                    failures.push(format!("{group:?} to {stretch}, {width:e} m: {off:?}"));
                }
            }
            for error in [2.0e-6, -2.0e-6, 1.0e-4, 2.0e-3, 9.0e-3, -9.0e-3] {
                let width = now * (1.0 + error);
                let refusal = slab.resumed_in(width, false).err().map(message);
                let clear = refusal.as_deref().is_some_and(|m| {
                    m.contains(&format!("{now:.9e} m wide"))
                        && m.contains(&format!("{width:.9e} m now"))
                        && m.contains("Set [domain] to the width")
                });
                if !clear {
                    failures.push(format!("{group:?} to {stretch}, off by {error:e}: {refusal:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `DeformPlugin` changes the width like the other cases, and is refused when it tilts the box.
fn deform_plugin_stretches_but_does_not_tilt() {
    // It runs on one rank only.
    if ranks() > 1 {
        return;
    }
    for group in GROUPS {
        let slab = |width: usize| Case {
            group,
            dim: planar(group),
            cells: width,
            width,
            steps: 100,
            motion: Motion::Gradient([[0.0; 2]; 2], [0.0; 2]),
            stretch: 1.0,
            resume_width: None,
        };
        for (width, stretch) in [(6, 1.4), (5, 0.75)] {
            let run = |width: usize| {
                let hi = stretch * width as f64 * DX;
                let y = format!("[deform]\ny = {{ style = \"final\", lo = 0.0, hi = {hi} }}\n");
                let outcome = slab(width).run_with(&y, 100, None, false);
                slab_layers(&outcome, width)
            };
            let off = difference(&run(width), &run(12));
            assert!(off < 1.0e-9, "{group:?} {width} cells to {stretch}: off by {off:.1e}");
        }
        let xy = "[deform]\nxy = { style = \"erate\", rate = 100.0 }\n";
        let tilted = std::panic::catch_unwind(|| slab(6).run_with(xy, 100, None, false));
        let refusal = tilted.err().map(message);
        assert!(
            refusal.as_deref().is_some_and(|m| m.contains("tilted periodic box")),
            "{group:?} tilted: {refusal:?}"
        );
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        sheared_slabs_match_wide_ones,
        boxes_that_change_size_match_wide_ones,
        free_bodies_match_while_the_box_changes,
        mirrored_collars_cross_the_boundary,
        turning_blocks_match_a_wide_box,
        flying_pieces_match_a_wide_box,
        fracture_matches_a_wide_box,
        resumed_runs_match_uninterrupted_ones,
        untracked_checkpoints_are_recovered_or_refused,
        checkpoints_need_the_box_that_wrote_them,
        checkpoints_need_the_exact_width,
        deform_plugin_stretches_but_does_not_tilt,
    ]);
}
