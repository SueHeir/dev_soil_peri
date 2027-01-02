//! An inverted point must stop every rank with the same message, or warn once if that is allowed;
//! a point that has lost most of its bonds must do neither, and neither must a listed point.

#![cfg(feature = "mpi_backend")]

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommResource, CommunicationPlugin, Config, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, Real, RunPlugin,
};
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use soil_peri_corr::{InvertedPointsIgnored, PeriCorrPlugin};
use soil_peri_mpi_session::MpiSession;
use soil_verlet::VelocityVerletPlugin;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const CHILD: &str = "CORR_INVERTED_POINTS";
const STEPS: usize = 6;
/// The step that runs.
static STEP: AtomicUsize = AtomicUsize::new(0);

/// What happens to a block of 5 x 5 x 5 points on one rank, and how the run must end.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    /// The block is mirrored in x, which inverts every point.
    Mirrored,
    /// The same after the block was torn in two halves.
    TornAndMirrored,
    /// Only torn in two halves.
    Torn,
    /// One corner keeps three bonds and is pushed through them, another one keeps none.
    Detached,
    /// Of the two halves, one is mirrored from step 2 and both from step 4, which is allowed.
    Allowed,
    /// Of the two halves, one is listed and mirrored from step 3; the list was empty before.
    Listed,
    /// The same, and from step 2 a part of the block lies on another rank.
    ListedMoves,
    /// The same, and the other half is mirrored from step 5.
    ListedMovesAndBody,
    /// The body half is mirrored from step 5, and the last rank lists fewer tags than the others.
    ListsDiffer,
    /// The list names two tags that no point has.
    UnknownTag,
}
use Case::{
    Allowed, Detached, Listed, ListedMoves, ListedMovesAndBody, ListsDiffer, Mirrored, Torn,
    TornAndMirrored, UnknownTag,
};

const CASES: [Case; 10] = [
    Mirrored,
    TornAndMirrored,
    Torn,
    Detached,
    Allowed,
    Listed,
    ListedMoves,
    ListedMovesAndBody,
    ListsDiffer,
    UnknownTag,
];

impl Case {
    /// How every rank must end, up to the hint at the end of the message.
    fn end(self, size: usize) -> &'static str {
        match self {
            Mirrored | TornAndMirrored => {
                "stopped in step 1: [peri_corr] 125 inverted points (det F is not positive), lowest tag 1."
            }
            ListedMovesAndBody => {
                "stopped in step 5: [peri_corr] 75 inverted points (det F is not positive), lowest tag 3."
            }
            ListsDiffer if size > 1 => {
                "stopped in step 1: [peri_corr] the list InvertedPointsIgnored differs between ranks."
            }
            ListsDiffer => {
                "stopped in step 5: [peri_corr] 75 inverted points (det F is not positive), lowest tag 3."
            }
            UnknownTag => {
                "stopped in step 1: [peri_corr] the list InvertedPointsIgnored names tags that belong to no point (2), the lowest is 126"
            }
            _ => "finished",
        }
    }

    /// The warnings of the whole run, one rank for all.
    fn warnings(self, size: usize) -> &'static [&'static str] {
        match self {
            Allowed => &[" 50 inverted", " 125 inverted"],
            Listed | ListedMoves | ListedMovesAndBody => &[" 50 listed points are inverted"],
            ListsDiffer if size == 1 => &[" 50 listed points are inverted"],
            _ => &[],
        }
    }

    fn has_list(self) -> bool {
        matches!(
            self,
            Listed | ListedMoves | ListedMovesAndBody | ListsDiffer | UnknownTag
        )
    }

    fn moves(self) -> bool {
        matches!(self, ListedMoves | ListedMovesAndBody)
    }
}

/// Whether a point lies in the listed half. The lattice numbers the points along z first.
fn listed(tag: u32) -> bool {
    (tag - 1) % 5 < 2
}

#[test]
fn mpi_app_cases() {
    if let Ok(run) = std::env::var(CHILD) {
        let numbers: Vec<usize> = run.split(':').map(|n| n.parse().unwrap()).collect();
        return worker(numbers[0], numbers[1], CASES[numbers[2]]);
    }
    for (size, owner) in [(1, 0), (2, 0), (2, 1), (4, 0), (4, 3)] {
        for (n, case) in CASES.into_iter().enumerate() {
            check(size, owner, n, case);
        }
    }
}

fn check(size: usize, owner: usize, n: usize, case: Case) {
    let output = Command::new("mpirun")
        .args([
            "--timeout",
            "60",
            "--oversubscribe",
            "-np",
            &size.to_string(),
        ])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", "mpi_app_cases", "--nocapture"])
        .env(CHILD, format!("{size}:{owner}:{n}"))
        .output()
        .expect("mpirun is required");
    let (out, err) = (
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let run = format!("{case:?} on rank {owner} of {size}");
    assert!(output.status.success(), "{run}:\n{out}\n{err}");
    let ends: Vec<_> = out
        .lines()
        .filter_map(|line| line.split_once("end of rank: "))
        .collect();
    assert_eq!(
        ends.len(),
        size,
        "{run}: a rank did not report\n{out}\n{err}"
    );
    let expected = case.end(size);
    assert!(
        ends.iter()
            .all(|end| end.1 == ends[0].1 && end.1.starts_with(expected)),
        "{run}: {ends:?}\n{err}"
    );
    let warnings: Vec<_> = err
        .lines()
        .filter(|line| line.contains("warning: "))
        .collect();
    let counts = case.warnings(size);
    assert_eq!(warnings.len(), counts.len(), "{run}: {warnings:#?}");
    for (warning, count) in warnings.iter().zip(counts) {
        assert!(warning.contains(count), "{run}: {warning}");
    }
    println!("{run}: {expected}");
}

/// Runs `case` on a block that lies on rank `owner`, and prints how the run ended.
fn worker(size: usize, owner: usize, case: Case) {
    let _session = MpiSession::init();
    let low = owner as f64 + 0.25;
    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        r#"
[comm]
processors_x = {size}
processors_y = 1
processors_z = 1
[domain]
x_low = 0.0
x_high = {size}.0
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"
[neighbor]
skin_fraction = 1.1
bin_size = 0.25
[dev_soil_peri]
horizon = 0.2
[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0
poisson_ratio = 0.3
density = 1400.0
[[dev_soil_peri.lattice]]
material = "solid"
min = [{low}, 0.25, 0.25]
max = [{}, 0.75, 0.75]
spacing = 0.1
[peri_corr]
allow_inverted_points = {}
[run]
steps = {STEPS}
dt = 1.0e-7
"#,
        low + 0.5,
        case == Allowed
    )));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin);
    let ranks = app.get_resource_ref::<CommResource>().unwrap().size();
    assert_eq!(ranks as usize, size);
    if case.has_list() {
        let rank = app.get_resource_ref::<CommResource>().unwrap().rank() as usize;
        let mut tags: Vec<u32> = (1..=125).rev().filter(|&tag| listed(tag)).collect();
        // A tag may be named twice.
        tags.push(tags[0]);
        match case {
            ListsDiffer if size > 1 && rank + 1 == size => tags.truncate(40),
            UnknownTag => tags.extend([500, 126]),
            _ => {}
        }
        app.add_resource(InvertedPointsIgnored(if case == Listed {
            Vec::new()
        } else {
            tags.clone()
        }));
        // Before the exchange, so that the ghosts follow in the same step.
        app.add_update_system(
            move |mut atoms: ResMut<Atom>,
                  registry: Res<AtomDataRegistry>,
                  mut list: ResMut<InvertedPointsIgnored>| {
                if STEP.load(Relaxed) == 2 {
                    list.0.clone_from(&tags);
                }
                let pd = registry.expect::<PeriAtom>("inverted_points");
                let shift = match (case.moves(), owner + 1 == size) {
                    (false, _) => 0.0,
                    (true, _) if size == 1 => 0.2,
                    (true, false) => 0.45,
                    (true, true) => -0.45,
                };
                move_listed(case, low + 0.25, shift, &mut atoms, &pd);
            },
            ParticleSimScheduleSet::PostInitialIntegration,
        );
    }
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               comm: Res<CommResource>| {
            let step = STEP.fetch_add(1, Relaxed) + 1;
            let nlocal = atoms.nlocal() as usize;
            if case.moves() && step > 1 {
                let here = atoms.tag[..nlocal].iter().filter(|&&t| listed(t)).count();
                let guests = if comm.rank() as usize == owner {
                    0
                } else {
                    here
                };
                let guests = comm.all_reduce_sum_f64(guests as f64);
                assert_eq!(guests > 0.0, size > 1, "no listed point changed its rank");
                return;
            }
            assert_eq!(nlocal > 0, comm.rank() as usize == owner);
            if case.has_list() && step > 1 {
                return;
            }
            let pd = registry.expect::<PeriAtom>("inverted_points");
            let mut store = registry.expect_mut::<BondStore>("inverted_points");
            deform(case, step, low + 0.25, nlocal, &mut atoms, &pd, &mut store);
        })
        .before("peri_corr_kinematics"),
        ParticleSimScheduleSet::PreForce,
    );
    let end = match catch_unwind(AssertUnwindSafe(|| app.start())) {
        Ok(_) => "finished".to_string(),
        Err(panic) => {
            let message = match panic.downcast::<String>() {
                Ok(message) => *message,
                Err(panic) => panic.downcast::<&str>().expect("a message").to_string(),
            };
            if message.contains("det F") {
                assert!(
                    message.contains("allow_inverted_points = true"),
                    "{message}"
                );
            }
            format!("stopped in step {}: {message}", STEP.load(Relaxed))
        }
    };
    println!("end of rank: {end}");
}

/// Mirrors the halves of a case with a list and shifts the block by `shift` along x.
fn move_listed(case: Case, middle: f64, shift: f64, atoms: &mut Atom, pd: &PeriAtom) {
    // The step that begins.
    let step = STEP.load(Relaxed) + 1;
    if step < 2 {
        return;
    }
    for i in 0..atoms.nlocal() as usize {
        let body_too = matches!(case, ListedMovesAndBody | ListsDiffer) && step >= 5;
        let mirrored = if listed(atoms.tag[i]) {
            step >= 3
        } else {
            body_too
        };
        let mut x = pd.ref_pos[i];
        if mirrored {
            x[0] = 2.0 * middle - x[0];
        }
        x[0] += shift;
        atoms.pos[i] = x.map(|x| x as Real);
    }
}

/// Sets the positions and breaks the bonds that `case` asks for in `step`.
fn deform(
    case: Case,
    step: usize,
    middle: f64,
    nlocal: usize,
    atoms: &mut Atom,
    pd: &PeriAtom,
    store: &mut BondStore,
) {
    // Cell of a point along each axis, 0 to 4.
    let cell = |x: [f64; 3]| {
        [middle, 0.5, 0.5]
            .iter()
            .zip(x)
            .map(|(m, x)| ((x - m) / 0.1).round() as i32 + 2)
            .collect()
    };
    let cells: Vec<Vec<i32>> = pd.ref_pos[..nlocal].iter().map(|&x| cell(x)).collect();
    let of_tag = |tag: u32| &cells[atoms.tag.iter().position(|&t| t == tag).unwrap()];
    let kept = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(|c| c.to_vec());
    let holds = |a: &Vec<i32>, b: &Vec<i32>| match case {
        Detached => a[0] + a[1] + a[2] != 12 && (a.iter().sum::<i32>() != 0 || kept.contains(b)),
        Mirrored => true,
        _ => (a[2] < 2) == (b[2] < 2),
    };
    for i in 0..nlocal {
        assert_eq!(listed(atoms.tag[i]), cells[i][2] < 2);
        for bond in &mut store.bonds[i] {
            let partner = of_tag(bond.partner_tag);
            if !(holds(&cells[i], partner) && holds(partner, &cells[i])) {
                bond.bond_type = 1;
            }
        }
    }
    for i in 0..nlocal {
        let mirrored = match case {
            Mirrored | TornAndMirrored => true,
            Allowed => step >= 4 || (step >= 2 && cells[i][2] < 2),
            _ => false,
        };
        let mut x = pd.ref_pos[i];
        if mirrored {
            x[0] = 2.0 * middle - x[0];
        }
        if case == Detached && cells[i].iter().sum::<i32>() == 0 {
            x = x.map(|x| x + 0.2);
        }
        atoms.pos[i] = x.map(|x| x as Real);
    }
}
