//! Every new point gets its family, and only a checkpoint counts as one.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::{Input, ParticleStore};
use soil_peri_core::soil_peri_bond::BOND_BROKEN;
use soil_peri_core::soil_print::PrintPlugin;

const DX: f64 = 1.0e-3;
const N: [usize; 2] = [12, 6];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    Heat,
    BondHeat,
    StateHeat,
    Aniso,
    Bond,
    State,
    Corr,
    Pressure,
}

const GROUPS: [Group; 8] = [
    Group::Heat,
    Group::BondHeat,
    Group::StateHeat,
    Group::Aniso,
    Group::Bond,
    Group::State,
    Group::Corr,
    Group::Pressure,
];

impl Group {
    /// The correspondence model exists in 3-D only.
    fn dim(self) -> usize {
        if self == Group::Corr { 3 } else { 2 }
    }

    /// Whether `[peri_*] surface_correction` changes the group.
    fn correctable(self) -> bool {
        !matches!(self, Group::Bond | Group::Corr)
    }
}

/// What a program does to the points itself.
#[derive(Clone, Copy, Debug, Default)]
struct Program {
    /// Value it sets in the surface correction, weighted volume and shape trace of new points.
    factor: Option<f64>,
    /// Step, and distance from the end of the body in cells, at which it adds a point.
    added: Option<(usize, f64)>,
    /// Whether the checkpoint it writes does not record the rule of the correction, as older ones.
    old: bool,
    /// Whether it deletes the bonds of the point [`DELETED`].
    deletes: bool,
    /// Whether it breaks the bonds of that point.
    breaks: bool,
    /// Whether the added point has no volume.
    empty: bool,
}

/// Tag of a point inside the body.
const DELETED: u32 = 30;

const PLAIN: Program = Program { factor: None, added: None, old: false, deletes: false, breaks: false, empty: false };

/// Tag, number of bonds, surface correction, and temperature or force of one point.
type Row = (u32, usize, [f64; 3], [f64; 3]);

fn ranks() -> usize {
    std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |v| v.parse().unwrap())
}

fn toml(group: Group, corrected: bool, steps: usize, restart: &str) -> String {
    let heat = format!(
        "[peri_thermal]\ndim = 2\nconductivity = 50.0\nheat_capacity = 2.0e6\ndt = 1.0e-3\n\
         surface_correction = {corrected}\n"
    );
    let section = match group {
        Group::Heat => heat,
        Group::BondHeat => format!("[peri_bond]\ndim = 2\npartial_volume = \"linear\"\n{heat}"),
        Group::StateHeat => format!("[peri_state]\ndim = 2\n{heat}"),
        Group::Aniso if corrected => "[peri_aniso]\ndim = 2\nsurface_correction = \"energy\"\n".into(),
        Group::Aniso => "[peri_aniso]\ndim = 2\n".into(),
        Group::Bond => "[peri_bond]\ndim = 2\npartial_volume = \"linear\"\n".into(),
        Group::State if corrected => "[peri_state]\ndim = 2\nsurface_correction = \"energy\"\n".into(),
        Group::State => "[peri_state]\ndim = 2\n".into(),
        Group::Corr => "[peri_corr]\ndim = 3\n".into(),
        Group::Pressure => "[peri_state]\ndim = 2\n[peri_poro]\ndim = \"two\"\n".into(),
    };
    let (dim, height) = (group.dim(), if group.dim() == 3 { 4.0 * DX } else { DX });
    let [length, side] = N.map(|n| n as f64 * DX);
    format!(
        r#"
[comm]
processors_x = {}
processors_y = 1
processors_z = 1
[domain]
x_low = 0.0
x_high = {}
y_low = {}
y_high = {}
z_low = {}
z_high = {}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"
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
max = [{length}, {side}, {height}]
spacing = {DX}
dim = {dim}
{section}
[restart]
{restart}
[run]
steps = {steps}
dt = 1.0e-10
"#,
        ranks(),
        length + 12.0 * DX,
        -6.0 * DX,
        side + 6.0 * DX,
        -6.0 * DX,
        6.0 * DX,
        3.6 * DX,
        3.015 * DX,
    )
}

/// Adds a point `gap` cells beyond the end of the body, on the rank that owns its place.
fn add_point(atoms: &mut Atom, registry: &AtomDataRegistry, domain: &Domain, comm: &CommResource, gap: f64, dim: usize) {
    let pos = [(N[0] as f64 + gap - 0.5) * DX, 2.5 * DX, 0.5 * DX];
    let tag = -comm.all_reduce_min_f64(-f64::from(atoms.get_max_tag())) as u32 + 1;
    let total = atoms.natoms() + 1;
    if pos[0] < domain.sub_domain_low[0] || pos[0] >= domain.sub_domain_high[0] {
        atoms.set_global_natoms(total);
        return;
    }
    ParticleStore::new(atoms, registry).push_default_local(total).unwrap();
    let i = atoms.nlocal() as usize - 1;
    (atoms.tag[i], atoms.pos[i]) = (tag, pos);
    atoms.cutoff_radius[i] = atoms.cutoff_radius[0].max(3.015 * DX);
    (atoms.mass[i], atoms.inv_mass[i]) = (1.0e-6, 1.0e6);
    let mut pd = registry.expect_mut::<PeriAtom>("add_point");
    (pd.ref_pos[i], pd.volume[i]) = (pos, DX.powi(dim as i32));
    if let Some(mut th) = registry.get_mut::<PeriThermalAtom>() {
        (th.temperature[i], th.conductivity[i], th.heat_capacity[i]) = (900.0, 50.0, 2.0e6);
    }
}

fn set_factors(registry: &AtomDataRegistry, factor: f64) {
    if let Some(mut th) = registry.get_mut::<PeriThermalAtom>() {
        th.surface_correction.fill([factor; 3]);
    }
    if let Some(mut aniso) = registry.get_mut::<PeriAnisoAtom>() {
        aniso.surface_correction.fill([factor; 3]);
    }
    if let Some(mut state) = registry.get_mut::<PeriStateAtom>() {
        state.weighted_volume.fill(factor);
    }
    if let Some(mut corr) = registry.get_mut::<PeriCorrAtom>() {
        corr.shape_trace.fill(factor);
    }
}

/// Runs a body that is hot and stretched at one end; returns this rank's points, sorted by tag.
fn run(group: Group, corrected: bool, program: Program, steps: usize, restart: &str, dir: &Path) -> Vec<Row> {
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml(group, corrected, steps, restart)));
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
    match group {
        Group::Heat => app.add_plugins(ThermalDefaultPlugins),
        Group::BondHeat => app.add_plugins(BondThermoMechDefaultPlugins),
        Group::StateHeat => app.add_plugins(ThermoMechDefaultPlugins),
        Group::Aniso => app.add_plugins(AnisoBondBasedDefaultPlugins),
        Group::Bond => app.add_plugins(BondBasedDefaultPlugins),
        Group::State => app.add_plugins(StateBasedDefaultPlugins),
        Group::Corr => app.add_plugins(CorrespondenceDefaultPlugins),
        Group::Pressure => app
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(SyncTimestepPlugin)
            .add_plugins(PeriStateDataPlugin)
            .add_plugins(PeriPoroDarcyOnlyPlugin),
    };
    let new = !restart.contains("read");
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            if let Some(factor) = program.factor.filter(|_| new) {
                set_factors(&registry, factor);
            }
            if let Some(mut poro) = registry.get_mut::<PeriPoroAtom>().filter(|_| new) {
                for i in 0..atoms.nlocal() as usize {
                    poro.pore_pressure[i] = 1.0e7 * atoms.pos[i][0];
                }
            }
            if let Some(mut th) = registry.get_mut::<PeriThermalAtom>().filter(|_| new) {
                for i in 0..atoms.nlocal() as usize {
                    th.temperature[i] = 300.0 + 1.0e5 * atoms.pos[i][0];
                }
            }
        },
        ScheduleSetupSet::PostSetup,
    );
    let mut step = 0;
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, domain: Res<Domain>, comm: Res<CommResource>| {
            step += 1;
            if let Some((_, gap)) = program.added.filter(|&(at, _)| at == step) {
                add_point(&mut atoms, &registry, &domain, &comm, gap, group.dim());
                let mut pd = registry.expect_mut::<PeriAtom>("add_point");
                for i in (0..atoms.nlocal() as usize).filter(|_| program.empty) {
                    if pd.ref_pos[i][0] > N[0] as f64 * DX {
                        pd.volume[i] = 0.0;
                    }
                }
            }
        })
        .after(soil_peri_core::soil_core::remove_ghost_atoms),
        ParticleSimScheduleSet::PreExchange,
    );
    let rows = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&rows);
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let mut store = registry.expect_mut::<BondStore>("rows");
            let pd = registry.expect::<PeriAtom>("rows");
            let mut out = Vec::new();
            for i in 0..atoms.nlocal() as usize {
                if program.deletes && atoms.tag[i] == DELETED {
                    store.bonds[i].clear();
                }
                if program.breaks && atoms.tag[i] == DELETED {
                    store.bonds[i].iter_mut().for_each(|bond| bond.bond_type = BOND_BROKEN);
                }
                let (factors, state) = if let Some(mut th) = registry.get_mut::<PeriThermalAtom>() {
                    if program.old {
                        th.correction_rule[i] = 0.0;
                    }
                    (th.surface_correction[i], [th.temperature[i], th.heat_rate[i], 0.0])
                } else if let Some(aniso) = registry.get::<PeriAnisoAtom>() {
                    (aniso.surface_correction[i], atoms.force[i])
                } else if let Some(poro) = registry.get::<PeriPoroAtom>() {
                    ([poro.reference_moment[i], 0.0, 0.0], [poro.pore_pressure[i], 0.0, 0.0])
                } else {
                    ([0.0; 3], atoms.force[i])
                };
                out.push((atoms.tag[i], store.bonds[i].len(), factors, state));
                atoms.vel[i] = [0.0; 3];
                // Far enough for a rebuild of the neighbour bins, which removes the ghost points.
                atoms.pos[i][0] = 1.1 * pd.ref_pos[i][0];
            }
            out.sort_by_key(|row| row.0);
            *sink.lock().unwrap() = out;
        },
        ParticleSimScheduleSet::PostForce,
    );
    app.start();
    let out = std::mem::take(&mut *rows.lock().unwrap());
    out
}

/// The run's rows, or its panic message.
fn outcome(run: impl FnOnce() -> Vec<Row>) -> Result<Vec<Row>, String> {
    catch_unwind(AssertUnwindSafe(run)).map_err(|payload| {
        let text = payload.downcast_ref::<&str>().map(|s| (*s).to_owned());
        payload.downcast_ref::<String>().cloned().or(text).unwrap_or_default()
    })
}

/// A directory shared by the ranks of this run.
fn scratch(name: &str) -> PathBuf {
    let id = std::os::unix::process::parent_id();
    let dir = std::env::temp_dir().join(format!("peri_points_{name}_{id}_{}", ranks()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A program may write any surface correction into its new points.
fn preset_factors_do_not_replace_the_family() {
    let dir = scratch("preset");
    let mut failures = Vec::new();
    for group in GROUPS {
        for corrected in [true, false].into_iter().filter(|&on| group.correctable() || !on) {
            let expected = run(group, corrected, PLAIN, 3, "interval = 0", &dir);
            assert!(expected.iter().all(|row| row.1 > 0), "{group:?} has no family");
            for factor in [1.0, 0.7] {
                let program = Program { factor: Some(factor), ..PLAIN };
                let rows = outcome(|| run(group, corrected, program, 3, "interval = 0", &dir));
                if rows.as_ref() != Ok(&expected) {
                    let bonds = rows.map(|rows| rows.iter().map(|row| row.1).sum::<usize>());
                    failures.push(format!("{group:?} {corrected} {factor}: bonds {bonds:?}"));
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Runs that resume continue exactly, also from checkpoints that do not record the rule.
fn checkpoints_still_resume() {
    let mut failures = Vec::new();
    for group in GROUPS {
        for corrected in [true, false].into_iter().filter(|&on| group.correctable() || !on) {
            for old in [false, true] {
                let dir = scratch("resume");
                let whole = run(group, corrected, PLAIN, 6, "interval = 0", &dir);
                run(group, corrected, Program { old, ..PLAIN }, 4, "interval = 3", &dir);
                let resumed = outcome(|| run(group, corrected, PLAIN, 2, "read = true", &dir));
                let _ = std::fs::remove_dir_all(&dir);
                if resumed.as_ref() != Ok(&whole) {
                    failures.push(format!("{group:?} {corrected} old {old}: {:?}", resumed.err()));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A point added next to the body after the families were built stops every rank.
fn a_point_without_its_family_stops_every_rank() {
    let mut failures = Vec::new();
    for group in GROUPS {
        for (resumes, old) in [(false, false), (true, false), (true, true)] {
            for (gap, stops) in [(1.0, true), (9.0, false)] {
                let dir = scratch("added");
                let program = Program { added: Some((if resumes { 1 } else { 2 }, gap)), ..PLAIN };
                let rows = if resumes {
                    run(group, group.correctable(), Program { old, ..PLAIN }, 4, "interval = 3", &dir);
                    outcome(|| run(group, group.correctable(), program, 2, "read = true", &dir))
                } else {
                    outcome(|| run(group, group.correctable(), program, 4, "interval = 0", &dir))
                };
                let _ = std::fs::remove_dir_all(&dir);
                let stopped = rows.as_ref().is_err_and(|m| m.contains("has no peridynamic family"));
                if stopped != stops || rows.is_err() != stops {
                    failures.push(format!("{group:?} resumes {resumes} old {old} gap {gap}: {:?}", rows.err()));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A program may delete all bonds of a point of the body; the run goes on, also from a checkpoint.
fn a_point_whose_bonds_were_deleted_is_accepted() {
    let mut failures = Vec::new();
    for group in GROUPS {
        let dir = scratch("deleted");
        let program = Program { deletes: true, ..PLAIN };
        let corrected = group.correctable();
        let first = outcome(|| run(group, corrected, program, 4, "interval = 3", &dir));
        let resumed = outcome(|| run(group, corrected, program, 2, "read = true", &dir));
        let _ = std::fs::remove_dir_all(&dir);
        for rows in [first, resumed] {
            let bonds = rows.map(|rows| rows.iter().find(|row| row.0 == DELETED).map_or(0, |row| row.1));
            if bonds != Ok(0) {
                failures.push(format!("{group:?}: {bonds:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A broken point, one without volume, and a lone one that changes the rank do not stop the run,
/// also from a checkpoint; nor do deleted bonds in an old checkpoint.
fn points_that_need_no_family_are_accepted() {
    let broken = Program { breaks: true, ..PLAIN };
    let deleted = Program { deletes: true, ..PLAIN };
    let empty = Program { added: Some((2, 1.0)), empty: true, ..PLAIN };
    // Six cells from the body; on 4 ranks the stretch moves it from the third to the last.
    let alone = Program { added: Some((2, 6.0)), ..PLAIN };
    let rank = std::env::var("OMPI_COMM_WORLD_RANK").map_or(0, |v| v.parse().unwrap());
    let mut failures = Vec::new();
    for group in GROUPS {
        let (corrected, layers) = (group.correctable(), if group.dim() == 3 { 4 } else { 1 });
        let last = (N[0] * N[1] * layers) as u32;
        for program in [broken, deleted, empty, alone] {
            for old in [false, true] {
                let (program, dir) = (Program { old, ..program }, scratch("accepted"));
                let first = outcome(|| run(group, corrected, program, 4, "interval = 3", &dir));
                let resumed = outcome(|| run(group, corrected, PLAIN, 2, "read = true", &dir));
                let _ = std::fs::remove_dir_all(&dir);
                let stops = [&first, &resumed].map(|rows| rows.as_ref().err());
                failures.extend(stops.iter().flatten().map(|stop| format!("{group:?} {program:?}: {stop}")));
                let here = resumed.is_ok_and(|rows| rows.iter().any(|row| row.0 > last));
                if ranks() == 4 && program.added == alone.added && here != (rank == 3) {
                    failures.push(format!("{group:?}: the lone point is on rank {rank}: {here}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The single `#[test]` in this binary that builds GRASS `App`s.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        preset_factors_do_not_replace_the_family,
        checkpoints_still_resume,
        a_point_without_its_family_stops_every_rank,
        a_point_whose_bonds_were_deleted_is_accepted,
        points_that_need_no_family_are_accepted,
    ]);
}
