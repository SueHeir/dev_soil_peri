//! 1/2/4-rank MPI decomposition invariance tests for
//! [`soil_peri_thermal::RadialFixedLayer`] in [`soil_peri_thermal::FixedLayerMode::Mirror`]
//! mode (`[[peri_thermal.radial_fixed_layers]]`) with cross-rank ghost mirror
//! partners and `surface_correction = true`.
//!
//! When invoked via
//! `cargo test -p soil_peri_thermal --features mpi_backend,precision-double`,
//! the parent test spawns `mpirun --oversubscribe -np {1,2,4}` on this test
//! binary for `1x1x1`, `2x1x1`, and `2x2x1` MPI decompositions. The cylinder
//! centerline is offset to `[0.010, 0.002, 0.0]` with `R_in = 0.010` and
//! `R_out = 0.020`, so:
//! - at `2x1x1`, the rank cut at `x = 0.0` is tangent to `r = R_in` and slices
//!   across the outer collar, creating cross-rank ghost mirror partners;
//! - at `2x2x1`, the rank cuts at `x = 0.0` and `y = 0.0` slice across both
//!   the inner and outer radial mirror collars and the annular interior.
//!
//! An asymmetric initial temperature field is evolved with `PeriThermalPlugin`
//! so any mis-matched mirror partner or rank-dependent tie-break would produce
//! an immediate discrepancy. Verifies exact `n0` match, `any_rank_has_ghost_mirror`
//! active on `np >= 2`, collar `surface_correction == f_int`, and `< 1e-11`
//! relative invariance on `surface_correction`, `temperature`, and `heat_rate`
//! across all interior and collar points.

#![cfg(feature = "mpi_backend")]
#![allow(clippy::unnecessary_cast)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use soil_peri_thermal::{
    PeriThermalAtom, PeriThermalPlugin, PeriThermalState, ThermalConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, CommResource, CommunicationPlugin, Config, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, RunConfig, RunPlugin, RunState, ScheduleSetupSet,
};

const WORKER_ENV: &str = "PERI_THERMAL_RADIAL_MIRROR_MPI_WORKER";

#[derive(Clone, Debug)]
struct AtomRecord {
    n0: f64,
    surf_corr: [f64; 3],
    temperature: f64,
    heat_rate: f64,
    is_collar: bool,
}

fn build_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    // Domain x in [-0.024, 0.024], y in [-0.024, 0.024], z in [0.0, 0.006] (periodic z).
    // Lattice covers x in [-0.020, 0.020], y in [-0.020, 0.020], z in [0.0, 0.006], dx = 0.002.
    // Horizon delta = 0.004 (m = 2).
    // Cylinder axis = 2 (z), center = [0.008, 0.002, 0.0], R_in = 0.008, R_out = 0.016, depth = 0.004.
    // Note: skin_fraction = 2.2 with bin_size = 0.0042 gives ghost halo > 2 * delta,
    // ensuring mirror partners up to 2 * delta away remain inside the ghost halo
    // across arbitrary rank cuts.
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = -0.024
x_high = 0.024
y_low = -0.024
y_high = 0.024
z_low = 0.0
z_high = 0.006
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "periodic"

[neighbor]
skin_fraction = 2.2
bin_size = 0.0042
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = 0.004

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0
critical_stretch = 1.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [-0.020, -0.020, 0.0]
max = [0.020, 0.020, 0.006]
spacing = 0.002

[peri_thermal]
dim = "three"
conductivity = 2.5
heat_capacity = 1.0e6
initial_temperature = 350.0
reference_temperature = 350.0
surface_correction = true

[[peri_thermal.radial_fixed_layers]]
axis = 2
center = [0.008, 0.002, 0.0]
side = "low"
radius = 0.008
depth = 0.004
value = 500.0
mode = "mirror"

[[peri_thermal.radial_fixed_layers]]
axis = 2
center = [0.008, 0.002, 0.0]
side = "high"
radius = 0.016
depth = 0.004
value = 300.0
mode = "mirror"

[run]
dt = 5.0e-2
steps = 25
"#
    )
}

fn run_worker() {
    let px: usize = std::env::var("PERI_THERMAL_RADIAL_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_RADIAL_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_RADIAL_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let outdir = PathBuf::from(std::env::var("PERI_THERMAL_RADIAL_OUTDIR").unwrap());

    let toml_cfg = build_mpi_toml(px, py, pz);

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml_cfg));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    // Impose a smooth asymmetric initial temperature profile in Setup after
    // `peri_thermal_init` (and before `borders()` on step 0) so both local and
    // cross-rank ghost temperatures carry the exact asymmetric profile from step 0.
    app.add_setup_system(
        (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_asym_temp");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_asym_temp");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                th.temperature[i] = 350.0 + 40.0 * (p[0] / 0.02) - 25.0 * (p[1] / 0.02);
            }
        })
        .after("peri_thermal_init"),
        ScheduleSetupSet::Setup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              comm: Res<CommResource>,
              cfg: Res<ThermalConfig>,
              state: Res<PeriThermalState>,
              run_cfg: Res<RunConfig>,
              run_state: Res<RunState>| {
            let total_steps = run_cfg.current_stage(0).steps as usize;
            if run_state.total_cycle + 1 < total_steps {
                return;
            }
            let rank = comm.rank();
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("dump_radial_mpi");
            let th = registry.expect::<PeriThermalAtom>("dump_radial_mpi");

            let meta_path = outdir.join(format!("meta_{rank}.txt"));
            fs::write(
                &meta_path,
                format!(
                    "{},{}\n",
                    if state.any_rank_has_ghost_mirror { 1 } else { 0 },
                    if state.fixed_layer_table.has_ghost_mirror(nlocal) {
                        1
                    } else {
                        0
                    }
                ),
            )
            .expect("write meta");

            let path = outdir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..nlocal {
                let is_collar = cfg
                    .radial_fixed_layers
                    .iter()
                    .any(|layer| layer.contains(pd.ref_pos[i]));
                let sc = th.surface_correction[i];
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{}",
                    atoms.tag[i],
                    pd.n0[i],
                    sc[0],
                    sc[1],
                    sc[2],
                    th.temperature[i],
                    th.heat_rate[i],
                    if is_collar { 1 } else { 0 },
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn load_rank_records(dir: &std::path::Path, nranks: usize) -> (BTreeMap<u32, AtomRecord>, bool) {
    let mut map = BTreeMap::new();
    let mut any_ghost_mirror = false;
    for r in 0..nranks {
        let meta = fs::read_to_string(dir.join(format!("meta_{r}.txt"))).expect("read meta");
        let flags: Vec<&str> = meta.trim().split(',').collect();
        if flags[0] == "1" {
            any_ghost_mirror = true;
        }
        let path = dir.join(format!("rank_{r}.csv"));
        let f = File::open(&path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let p: Vec<&str> = line.split(',').collect();
            assert_eq!(p.len(), 8);
            let tag: u32 = p[0].parse().unwrap();
            let rec = AtomRecord {
                n0: p[1].parse().unwrap(),
                surf_corr: [
                    p[2].parse().unwrap(),
                    p[3].parse().unwrap(),
                    p[4].parse().unwrap(),
                ],
                temperature: p[5].parse().unwrap(),
                heat_rate: p[6].parse().unwrap(),
                is_collar: p[7] == "1",
            };
            assert!(map.insert(tag, rec).is_none(), "duplicate tag {tag}");
        }
    }
    (map, any_ghost_mirror)
}

#[test]
fn mpi_radial_mirror_collar_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_radial_mirror_mpi_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [(1usize, 1usize, 1usize), (2, 1, 1), (2, 2, 1)];
    let mut datasets = Vec::new();

    for (px, py, pz) in configs {
        let nranks = px * py * pz;
        let run_dir = base_dir.join(format!("np{nranks}"));
        fs::create_dir_all(&run_dir).expect("create run dir");

        let output = Command::new("mpirun")
            .args([
                "--oversubscribe",
                "-np",
                &nranks.to_string(),
                exe.to_str().unwrap(),
                "--exact",
                "mpi_radial_mirror_collar_invariance_1_2_4_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_RADIAL_PX", px.to_string())
            .env("PERI_THERMAL_RADIAL_PY", py.to_string())
            .env("PERI_THERMAL_RADIAL_PZ", pz.to_string())
            .env("PERI_THERMAL_RADIAL_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} ({px}x{py}x{pz}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let (map, any_ghost_mirror) = load_rank_records(&run_dir, nranks);
        if nranks >= 2 {
            assert!(
                any_ghost_mirror,
                "{nranks}-rank ({px}x{py}x{pz}) decomposition must exercise cross-rank ghost mirror partners"
            );
        } else {
            assert!(
                !any_ghost_mirror,
                "1-rank run must not have ghost mirror partners\nstderr:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        datasets.push((nranks, map));
    }

    let (_, ref_map) = &datasets[0];
    assert!(!ref_map.is_empty());

    // Verify collar points received bulk interior surface_correction f_int.
    let max_n0 = ref_map
        .values()
        .filter(|r| !r.is_collar)
        .map(|r| r.n0)
        .fold(0.0_f64, f64::max);
    let mut f_int = [f64::INFINITY; 3];
    for r in ref_map
        .values()
        .filter(|r| !r.is_collar && r.n0 >= max_n0 - 1e-9)
    {
        for (fi, &sc) in f_int.iter_mut().zip(r.surf_corr.iter()) {
            *fi = fi.min(sc);
        }
    }
    let mut n_collar = 0usize;
    for r in ref_map.values().filter(|r| r.is_collar) {
        n_collar += 1;
        for (a, (&fi, &sc)) in f_int.iter().zip(r.surf_corr.iter()).enumerate() {
            assert!(
                (sc - fi).abs() < 1e-13,
                "radial collar surf_corr[{a}]={sc} != f_int[{a}]={fi}",
            );
        }
    }
    assert!(n_collar > 0, "expected radial collar points");

    let max_ref_t = ref_map
        .values()
        .map(|r| r.temperature.abs())
        .fold(0.0_f64, f64::max);
    let max_ref_hr = ref_map
        .values()
        .map(|r| r.heat_rate.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_ref_t > 0.0 && max_ref_hr > 0.0);

    for (nranks, cur_map) in &datasets[1..] {
        assert_eq!(
            cur_map.len(),
            ref_map.len(),
            "{nranks}-rank atom count mismatch"
        );
        let mut max_dsc = 0.0_f64;
        let mut max_dt = 0.0_f64;
        let mut max_dhr = 0.0_f64;

        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{nranks}-rank missing tag {tag}"));
            assert_eq!(r_cur.n0, r_ref.n0, "{nranks}-rank tag {tag} n0 mismatch");
            assert_eq!(
                r_cur.is_collar, r_ref.is_collar,
                "{nranks}-rank tag {tag} collar classification mismatch"
            );
            max_dt = max_dt.max((r_cur.temperature - r_ref.temperature).abs());
            max_dhr = max_dhr.max((r_cur.heat_rate - r_ref.heat_rate).abs());
            for a in 0..3 {
                max_dsc = max_dsc.max((r_cur.surf_corr[a] - r_ref.surf_corr[a]).abs());
            }
        }

        let rel_t = max_dt / max_ref_t;
        let rel_hr = max_dhr / max_ref_hr;
        eprintln!(
            "{nranks}-rank radial mirror invariance: max_dsc={max_dsc:.3e}, max_dt={max_dt:.3e} (rel {rel_t:.3e}), max_dhr={max_dhr:.3e} (rel {rel_hr:.3e})"
        );

        assert!(
            max_dsc <= 1e-12,
            "{nranks}-rank surface_correction mismatch {max_dsc:.3e}"
        );
        assert!(
            rel_t <= 1e-11,
            "{nranks}-rank temperature rel mismatch {rel_t:.3e} (abs {max_dt:.3e})"
        );
        assert!(
            rel_hr <= 1e-11,
            "{nranks}-rank heat_rate rel mismatch {rel_hr:.3e} (abs {max_dhr:.3e})"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}
