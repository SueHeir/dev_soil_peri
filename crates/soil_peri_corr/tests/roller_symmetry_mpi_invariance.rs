//! 1/2/4-rank MPI decomposition invariance and empty-rank collective safety
//! tests for `soil_peri_corr::RollerSymmetryCollarPlugin`.
//!
//! When invoked via `cargo test -p soil_peri_corr --features mpi_backend --test roller_symmetry_mpi_invariance`,
//! the parent test spawns `mpirun --oversubscribe -np {1,2,4}` on this test
//! binary for `1x1x1`, `2x1x1`, `1x2x1`, and `2x2x1` decompositions.
//!
//! - `2x1x1` places an MPI rank cut along the roller normal (`x`) inside the
//!   `2*delta` mirror zone, forcing cross-rank remote mirror pairing (`remote_pairs > 0`).
//! - `1x2x1` places an MPI rank cut along the transverse `y` axis, exercising
//!   local mirror pairing together with cross-rank `corr_ghost_sync`.
//! - `2x2x1` exercises both normal and transverse rank cuts simultaneously on 4 ranks.
//!
//! Every atom's final `pos`, `vel`, `force`, `def_grad`, and `pk_inv` are
//! compared tag-by-tag against the 1-rank reference to `< 1e-11` relative
//! tolerance.

#![cfg(feature = "mpi_backend")]
#![allow(clippy::unnecessary_cast)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use soil_peri_corr::{
    PeriCorrAtom, PeriCorrPlugin, RollerSymmetryCollarConfig, RollerSymmetryCollarPlugin,
    RollerSymmetryCollarState, RollerSymmetryPlane, RollerSymmetrySide, TractionLayer,
    TractionLayerConfig, TractionLayerPlugin, TractionSide, ROLLER_SYMMETRY_APPLY_LABEL,
};
use soil_core::{
    Atom, AtomDataRegistry, CommResource, CommunicationPlugin, Config, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, Real, RunPlugin, ScheduleSetupSet,
};
use soil_verlet::VelocityVerletPlugin;

const WORKER_ENV: &str = "PERI_CORR_ROLLER_MPI_WORKER";
const EMPTY_WORKER_ENV: &str = "PERI_CORR_ROLLER_EMPTY_MPI_WORKER";
const STEPS: usize = 10;

#[derive(Clone, Debug)]
struct AtomRecord {
    pos: [f64; 3],
    vel: [f64; 3],
    force: [f64; 3],
    def_grad: [f64; 9],
    pk_inv: [f64; 9],
}

#[derive(Clone, Copy, Debug, Default)]
struct RankStats {
    matched_local: usize,
    matched_remote: usize,
    unmatched: usize,
}

fn build_dynamic_toml(px: usize, py: usize, pz: usize) -> String {
    let dx = 0.01;
    let delta = 0.02; // m = 2 -> 2*delta = 0.04 (4 collar cells)
    let collar = 2.0 * delta;
    let lx = 0.08; // physical [0, 0.08], collar [-0.04, 0.0]
    let ly = 0.10; // >= 2 * ghost_cutoff so py=2 subdomains exceed ghost_cutoff
    let lz = 0.06;
    // Domain x in [-0.06, 0.10]: midpoint is x = +0.02, which sits strictly
    // inside the physical partner strip (0, +0.04]! Thus px = 2 places collar
    // points in [-0.04, -0.02) on rank 0 while their physical partners in
    // (+0.02, +0.04] live on rank 1, exercising cross-rank remote mirror pairs.
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = -0.06
x_high = 0.10
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {lz}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.025
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1400.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [{x_min}, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[run]
steps = {STEPS}
dt = 1.0e-6
"#,
        x_min = -collar,
    )
}

fn run_dynamic_worker() {
    let px: usize = std::env::var("PERI_CORR_ROLLER_PX").unwrap().parse().unwrap();
    let py: usize = std::env::var("PERI_CORR_ROLLER_PY").unwrap().parse().unwrap();
    let pz: usize = std::env::var("PERI_CORR_ROLLER_PZ").unwrap().parse().unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_CORR_ROLLER_OUTDIR").unwrap());

    let delta = 0.02;
    let dx = 0.01;
    let lx = 0.08;
    let ly = 0.10;
    let toml = build_dynamic_toml(px, py, pz);

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin)
        .add_plugins(RollerSymmetryCollarPlugin::new(
            RollerSymmetryCollarConfig::single(RollerSymmetryPlane::untruncated(
                0,
                RollerSymmetrySide::Low,
                0.0,
                delta,
            )),
        ))
        .add_plugins(TractionLayerPlugin::new(TractionLayerConfig::single(
            TractionLayer::new(
                0,
                TractionSide::High,
                lx,
                2.0 * dx,
                [-4.0e6, 1.5e6, -0.8e6],
            ),
        )));

    app.add_setup_system(
        |mut atoms: ResMut<Atom>| {
            atoms.dt = 1.0e-6;
        },
        ScheduleSetupSet::PostSetup,
    );

    // Apply a smooth non-affine initial displacement on physical points on step 0
    // before the roller collar mirrors them, so all 3 displacement components
    // and all 9 components of F are non-trivial from step 0 onward.
    let perturbed = Arc::new(Mutex::new(false));
    app.add_update_system(
        (move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let mut done = perturbed.lock().unwrap();
            if *done {
                return;
            }
            *done = true;
            let pd = registry.expect::<PeriAtom>("init_perturb");
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                let x0 = pd.ref_pos[i];
                if x0[0] > 0.0 {
                    let sy = (std::f64::consts::TAU * x0[1] / ly).sin();
                    let ux = -0.008 * x0[0] + 1.5e-4 * sy * (x0[0] / lx);
                    let uy = 0.003 * x0[0] * sy;
                    let uz = -0.002 * x0[0] * (std::f64::consts::TAU * x0[1] / ly).cos();
                    atoms.pos[i] = [
                        (x0[0] + ux) as Real,
                        (x0[1] + uy) as Real,
                        (x0[2] + uz) as Real,
                    ];
                }
            }
        })
        .before(ROLLER_SYMMETRY_APPLY_LABEL),
        ParticleSimScheduleSet::PreForce,
    );

    let step_counter = Arc::new(Mutex::new(0usize));
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              state: Res<RollerSymmetryCollarState>,
              comm: Res<CommResource>| {
            let mut sc = step_counter.lock().unwrap();
            *sc += 1;
            if *sc < STEPS {
                return;
            }
            let corr = registry.expect::<PeriCorrAtom>("dump");
            let rank = comm.rank();

            let stats_path = out_dir.join(format!("stats_{rank}.txt"));
            fs::write(
                &stats_path,
                format!(
                    "{},{},{}\n",
                    state.matched_local_pairs,
                    state.matched_remote_pairs,
                    state.unmatched_collar_points
                ),
            )
            .expect("write stats");

            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..atoms.nlocal() as usize {
                write!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    atoms.pos[i][0] as f64,
                    atoms.pos[i][1] as f64,
                    atoms.pos[i][2] as f64,
                    atoms.vel[i][0] as f64,
                    atoms.vel[i][1] as f64,
                    atoms.vel[i][2] as f64,
                    atoms.force[i][0] as f64,
                    atoms.force[i][1] as f64,
                    atoms.force[i][2] as f64,
                )
                .expect("write kinematics");
                for &g in &corr.def_grad[i] {
                    write!(w, ",{g:.17e}").expect("write def_grad");
                }
                for &p in &corr.pk_inv[i] {
                    write!(w, ",{p:.17e}").expect("write pk_inv");
                }
                writeln!(w).expect("newline");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn load_rank_records(dir: &Path, nranks: usize) -> (BTreeMap<u32, AtomRecord>, RankStats) {
    let mut map = BTreeMap::new();
    let mut total_stats = RankStats::default();
    for r in 0..nranks {
        let stats_path = dir.join(format!("stats_{r}.txt"));
        let stats_txt = fs::read_to_string(&stats_path)
            .unwrap_or_else(|e| panic!("read {stats_path:?}: {e}"));
        let sp: Vec<usize> = stats_txt
            .trim()
            .split(',')
            .map(|s| s.parse::<usize>().unwrap())
            .collect();
        assert_eq!(sp.len(), 3);
        total_stats.matched_local += sp[0];
        total_stats.matched_remote += sp[1];
        total_stats.unmatched += sp[2];

        let path = dir.join(format!("rank_{r}.csv"));
        let f = File::open(&path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            assert_eq!(parts.len(), 1 + 9 + 9 + 9);
            let tag: u32 = parts[0].parse().unwrap();
            let parse_f = |idx: usize| -> f64 { parts[idx].parse().unwrap() };
            let mut def_grad = [0.0; 9];
            let mut pk_inv = [0.0; 9];
            for k in 0..9 {
                def_grad[k] = parse_f(10 + k);
                pk_inv[k] = parse_f(19 + k);
            }
            let rec = AtomRecord {
                pos: [parse_f(1), parse_f(2), parse_f(3)],
                vel: [parse_f(4), parse_f(5), parse_f(6)],
                force: [parse_f(7), parse_f(8), parse_f(9)],
                def_grad,
                pk_inv,
            };
            assert!(map.insert(tag, rec).is_none(), "duplicate tag {tag}");
        }
    }
    (map, total_stats)
}

#[test]
fn mpi_invariance_1_2_4_ranks_dynamic_roller_collar() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_dynamic_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_corr_roller_mpi_invariance_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [
        (1usize, 1usize, 1usize),
        (2, 1, 1),
        (1, 2, 1),
        (2, 2, 1),
    ];
    let mut datasets = Vec::new();

    for (px, py, pz) in configs {
        let nranks = px * py * pz;
        let label = format!("{px}x{py}x{pz}");
        let run_dir = base_dir.join(&label);
        fs::create_dir_all(&run_dir).expect("create run dir");

        let output = Command::new("mpirun")
            .args([
                "--oversubscribe",
                "-np",
                &nranks.to_string(),
                exe.to_str().unwrap(),
                "--exact",
                "mpi_invariance_1_2_4_ranks_dynamic_roller_collar",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_CORR_ROLLER_PX", px.to_string())
            .env("PERI_CORR_ROLLER_PY", py.to_string())
            .env("PERI_CORR_ROLLER_PZ", pz.to_string())
            .env("PERI_CORR_ROLLER_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} ({label}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let (records, stats) = load_rank_records(&run_dir, nranks);
        datasets.push((label, px, records, stats));
    }

    let (_, _, ref_map, ref_stats) = &datasets[0];
    // 12 x 10 x 6 = 720 lattice points (4 collar planes + 8 physical planes).
    assert_eq!(ref_map.len(), 12 * 10 * 6, "expected 720 lattice points");
    assert_eq!(ref_stats.unmatched, 0);
    assert_eq!(ref_stats.matched_local, 4 * 10 * 6);
    assert_eq!(ref_stats.matched_remote, 0);

    fn max_scale(vals: impl Iterator<Item = f64>) -> f64 {
        vals.map(f64::abs).fold(0.0f64, f64::max).max(1.0e-30)
    }
    let pos_scale = max_scale(ref_map.values().flat_map(|r| r.pos));
    let vel_scale = max_scale(ref_map.values().flat_map(|r| r.vel));
    let force_scale = max_scale(ref_map.values().flat_map(|r| r.force));
    let f_scale = max_scale(ref_map.values().flat_map(|r| r.def_grad));
    let pk_scale = max_scale(ref_map.values().flat_map(|r| r.pk_inv));
    assert!(vel_scale > 1.0e-3, "expected non-trivial dynamic velocity (got {vel_scale:.3e})");
    assert!(force_scale > 1.0, "expected non-trivial correspondence forces (got {force_scale:.3e})");

    for (label, px, cur_map, stats) in &datasets[1..] {
        assert_eq!(cur_map.len(), ref_map.len(), "{label}: atom count mismatch");
        assert_eq!(stats.unmatched, 0, "{label}: unmatched collar points");
        assert_eq!(
            stats.matched_local + stats.matched_remote,
            ref_stats.matched_local,
            "{label}: total matched collar count mismatch"
        );
        if *px > 1 {
            assert!(
                stats.matched_remote > 0,
                "{label}: expected cross-rank remote mirror pairs when splitting along normal axis x"
            );
        } else {
            assert_eq!(
                stats.matched_remote, 0,
                "{label}: transverse-only split should match all collars locally"
            );
        }

        let mut max_dp = 0.0f64;
        let mut max_dv = 0.0f64;
        let mut max_df = 0.0f64;
        let mut max_dg = 0.0f64;
        let mut max_dpk = 0.0f64;

        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{label}: missing tag {tag}"));
            for k in 0..3 {
                max_dp = max_dp.max((r_cur.pos[k] - r_ref.pos[k]).abs());
                max_dv = max_dv.max((r_cur.vel[k] - r_ref.vel[k]).abs());
                max_df = max_df.max((r_cur.force[k] - r_ref.force[k]).abs());
            }
            for k in 0..9 {
                max_dg = max_dg.max((r_cur.def_grad[k] - r_ref.def_grad[k]).abs());
                max_dpk = max_dpk.max((r_cur.pk_inv[k] - r_ref.pk_inv[k]).abs());
            }
        }

        let rel_p = max_dp / pos_scale;
        let rel_v = max_dv / vel_scale;
        let rel_f = max_df / force_scale;
        let rel_g = max_dg / f_scale;
        let rel_pk = max_dpk / pk_scale;

        assert!(
            rel_p < 1.0e-11,
            "{label}: pos invariance failed (max_dp={max_dp:.3e}, rel={rel_p:.3e})"
        );
        assert!(
            rel_v < 1.0e-11,
            "{label}: vel invariance failed (max_dv={max_dv:.3e}, rel={rel_v:.3e})"
        );
        assert!(
            rel_f < 1.0e-11,
            "{label}: force invariance failed (max_df={max_df:.3e}, rel={rel_f:.3e})"
        );
        assert!(
            rel_g < 1.0e-11,
            "{label}: def_grad invariance failed (max_dg={max_dg:.3e}, rel={rel_g:.3e})"
        );
        assert!(
            rel_pk < 1.0e-11,
            "{label}: pk_inv invariance failed (max_dpk={max_dpk:.3e}, rel={rel_pk:.3e})"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}

fn run_empty_rank_worker() {
    let px: usize = std::env::var("PERI_CORR_ROLLER_EMPTY_PX")
        .unwrap()
        .parse()
        .unwrap();
    // Place all points in x in [-0.04, 0.04] inside domain [-0.06, 0.30] so
    // high ranks own 0 local atoms when px >= 2.
    let toml = format!(
        r#"
[comm]
processors_x = {px}
processors_y = 1
processors_z = 1

[domain]
x_low = -0.06
x_high = 0.30
y_low = 0.0
y_high = 0.04
z_low = 0.0
z_high = 0.04
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.025
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = 0.02

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1400.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [-0.04, 0.0, 0.0]
max = [0.04, 0.04, 0.04]
spacing = 0.01

[peri_corr]
influence = "inverse_length"
partial_volume = "linear"
stabilisation_coeff = 0.1

[run]
steps = 3
dt = 1.0e-7
"#
    );

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin)
        .add_plugins(RollerSymmetryCollarPlugin::new(
            RollerSymmetryCollarConfig::single(RollerSymmetryPlane::untruncated(
                0,
                RollerSymmetrySide::Low,
                0.0,
                0.02,
            )),
        ));

    app.add_setup_system(
        |mut atoms: ResMut<Atom>| {
            atoms.dt = 1.0e-7;
        },
        ScheduleSetupSet::PostSetup,
    );

    let observed = Arc::new(Mutex::new((usize::MAX, 0usize, 0usize)));
    let sink = Arc::clone(&observed);
    app.add_update_system(
        move |atoms: Res<Atom>,
              state: Res<RollerSymmetryCollarState>,
              comm: Res<CommResource>| {
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            let sum_unmatched =
                comm.all_reduce_sum_f64(state.unmatched_collar_points as f64) as usize;
            let mut g = sink.lock().unwrap();
            g.0 = min_nlocal;
            g.1 = sum_unmatched;
            g.2 += 1;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
    let (min_nlocal, sum_unmatched, steps_seen) = *observed.lock().unwrap();
    assert_eq!(steps_seen, 3);
    assert_eq!(sum_unmatched, 0);
    if px > 1 {
        assert_eq!(min_nlocal, 0, "expected at least one empty rank for px={px}");
    }
}

#[test]
fn mpi_empty_rank_collective_safety() {
    if std::env::var(EMPTY_WORKER_ENV).is_ok() {
        run_empty_rank_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    for px in [1usize, 2, 4] {
        let output = Command::new("mpirun")
            .args([
                "--oversubscribe",
                "-np",
                &px.to_string(),
                exe.to_str().unwrap(),
                "--exact",
                "mpi_empty_rank_collective_safety",
                "--nocapture",
            ])
            .env(EMPTY_WORKER_ENV, "1")
            .env("PERI_CORR_ROLLER_EMPTY_PX", px.to_string())
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "empty-rank mpirun -np {px} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
