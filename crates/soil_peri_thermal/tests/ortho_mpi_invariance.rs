//! 1/2/4-rank MPI decomposition invariance tests for 3-D orthotropic heat
//! conduction in `soil_peri_thermal::PeriThermalPlugin`.
//!
//! When invoked via
//! `cargo test -p soil_peri_thermal --features mpi_backend,precision-double --test ortho_mpi_invariance`,
//! the parent test spawns `mpirun --oversubscribe -np {1,2,4}` on this test
//! binary for `1x1x1`, `2x1x1`, `2x2x1`, and `1x2x2` MPI decompositions
//! (covering x, y, and z rank splits) with spatially varying orthotropic
//! conductivities `PeriThermalAtom::conductivity_ortho` (`#[forward]`),
//! axis-wise orthotropic `surface_correction = true`, and multi-step explicit
//! integration, and verifies tag-matched invariance of `n0`,
//! `surface_correction`, `heat_rate`, `temperature`, and total thermal energy
//! conservation to the floating-point associativity floor.

#![cfg(feature = "mpi_backend")]
#![allow(clippy::unnecessary_cast)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use soil_peri_thermal::{
    compute_thermal_energy, set_thermal_frame_field, OrthoFrame, PeriThermalAtom,
    PeriThermalPlugin, ThermalConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, CommResource, CommunicationPlugin, Config, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, RunConfig, RunPlugin, RunState, ScheduleSetupSet,
};

const WORKER_ENV: &str = "PERI_THERMAL_ORTHO_MPI_INVARIANCE_WORKER";

#[derive(Clone, Debug)]
struct AtomRecord {
    n0: f64,
    surf: [f64; 3],
    heat_rate: f64,
    temperature: f64,
}

fn build_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    let dx = 0.001_f64;
    let delta = 0.003_f64;
    let lx = 0.008_f64;
    let ly = 0.006_f64;
    let lz = 0.006_f64;
    let pad = 0.002_f64;
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {x_lo}
x_high = {x_hi}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "ortho"
youngs_mod = 1.0e9
density = 2000.0

[[dev_soil_peri.lattice]]
material = "ortho"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_thermal]
dim = 3
conductivity_ortho = [6.0, 2.5, 1.0]
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[run]
steps = 40
dt = 5.0e-4
"#,
        x_lo = -pad,
        x_hi = lx + pad,
        y_lo = -pad,
        y_hi = ly + pad,
        z_lo = -pad,
        z_hi = lz + pad,
    )
}

fn run_worker() {
    let px: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_THERMAL_ORTHO_MPI_OUTDIR").unwrap());

    let toml = build_mpi_toml(px, py, pz);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    // Initialize spatially varying 3-D temperature, heterogeneous orthotropic
    // conductivities, and varying volumetric heat capacity in PostSetup so
    // build_thermal_families computes orthotropic surface correction factors
    // from the spatially varying conductivity_ortho field and thermal_ghost_sync
    // forwards conductivity_ortho across MPI rank boundaries.
    let e0_dir = out_dir.clone();
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_ortho_mpi");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_ortho_mpi");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let x = p[0] / 0.008;
                let y = p[1] / 0.006;
                let z = p[2] / 0.006;
                th.temperature[i] = 300.0
                    + 90.0 * (PI * x).cos()
                    + 40.0 * (PI * y).sin()
                    - 30.0 * (z - 0.5);
                th.conductivity_ortho[i] = [
                    5.0 + 4.0 * x,
                    2.0 + 1.5 * y,
                    0.8 + 0.6 * z,
                ];
                th.heat_capacity[i] = 1.0e6 * (1.0 + 0.25 * x + 0.15 * z);
            }
            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(e0_dir.join("energy0.txt"), format!("{e_global:.17e}"))
                    .expect("write energy0");
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              comm: Res<CommResource>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("dump_ortho_mpi");
            let th = registry.expect::<PeriThermalAtom>("dump_ortho_mpi");

            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(out_dir.join("energy_final.txt"), format!("{e_global:.17e}"))
                    .expect("write energy_final");
            }

            let rank = comm.rank();
            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..nlocal {
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    pd.n0[i],
                    th.surface_correction[i][0],
                    th.surface_correction[i][1],
                    th.surface_correction[i][2],
                    th.heat_rate[i],
                    th.temperature[i],
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn load_rank_records(dir: &std::path::Path, nranks: usize) -> BTreeMap<u32, AtomRecord> {
    let mut map = BTreeMap::new();
    for r in 0..nranks {
        let path = dir.join(format!("rank_{r}.csv"));
        let f = File::open(&path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            assert_eq!(parts.len(), 7);
            let tag: u32 = parts[0].parse().unwrap();
            let rec = AtomRecord {
                n0: parts[1].parse().unwrap(),
                surf: [
                    parts[2].parse().unwrap(),
                    parts[3].parse().unwrap(),
                    parts[4].parse().unwrap(),
                ],
                heat_rate: parts[5].parse().unwrap(),
                temperature: parts[6].parse().unwrap(),
            };
            assert!(map.insert(tag, rec).is_none(), "duplicate tag {tag}");
        }
    }
    map
}

#[test]
fn mpi_ortho_thermal_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_ortho_mpi_invariance_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [
        (1usize, 1usize, 1usize),
        (2, 1, 1),
        (2, 2, 1),
        (1, 2, 2),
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
                "mpi_ortho_thermal_invariance_1_2_4_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_ORTHO_MPI_PX", px.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PY", py.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PZ", pz.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} ({label}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let e0: f64 = fs::read_to_string(run_dir.join("energy0.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_final: f64 = fs::read_to_string(run_dir.join("energy_final.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_rel = (e_final - e0).abs() / e0.abs();
        assert!(
            e_rel < 1e-12,
            "{label}: discrete thermal energy drift {e_rel:.3e} >= 1e-12"
        );

        let records = load_rank_records(&run_dir, nranks);
        datasets.push((label, records));
    }

    let (_, ref_map) = &datasets[0];
    assert_eq!(ref_map.len(), 8 * 6 * 6, "expected 288 lattice points");

    let max_ref_q = ref_map
        .values()
        .map(|r| r.heat_rate.abs())
        .fold(0.0_f64, f64::max);
    let max_ref_t = ref_map
        .values()
        .map(|r| r.temperature.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_ref_q > 0.0, "expected non-zero orthotropic heat rates");

    for (label, cur_map) in &datasets[1..] {
        assert_eq!(
            cur_map.len(),
            ref_map.len(),
            "{label}: atom count mismatch"
        );
        let mut max_dsurf = 0.0_f64;
        let mut max_dq = 0.0_f64;
        let mut max_dt = 0.0_f64;
        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{label}: missing tag {tag}"));
            assert_eq!(r_cur.n0, r_ref.n0, "{label}: tag {tag} n0 mismatch");
            for a in 0..3 {
                max_dsurf = max_dsurf.max((r_cur.surf[a] - r_ref.surf[a]).abs());
            }
            max_dq = max_dq.max((r_cur.heat_rate - r_ref.heat_rate).abs());
            max_dt = max_dt.max((r_cur.temperature - r_ref.temperature).abs());
        }
        assert!(
            max_dsurf < 1e-13,
            "{label}: surface_correction mismatch {max_dsurf:.3e}"
        );
        let rel_q = max_dq / max_ref_q;
        assert!(
            rel_q < 1e-11,
            "{label}: heat_rate mismatch: max_dq={max_dq:.3e}, scale={max_ref_q:.3e}, rel={rel_q:.3e}"
        );
        let rel_t = max_dt / max_ref_t;
        assert!(
            rel_t < 1e-12,
            "{label}: temperature mismatch: max_dt={max_dt:.3e}, scale={max_ref_t:.3e}, rel={rel_t:.3e}"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}

#[derive(Clone, Debug)]
struct RotatedKtAtomRecord {
    n0: f64,
    surf: [f64; 3],
    k_ortho: [f64; 3],
    d1: [f64; 3],
    d2: [f64; 3],
    heat_rate: f64,
    temperature: f64,
}

fn build_rotated_kt_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    let dx = 0.001_f64;
    let delta = 0.003_f64;
    let lx = 0.008_f64;
    let ly = 0.006_f64;
    let lz = 0.006_f64;
    let pad = 0.002_f64;
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {x_lo}
x_high = {x_hi}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "ortho_kt_rot"
youngs_mod = 1.0e9
density = 2000.0

[[dev_soil_peri.lattice]]
material = "ortho_kt_rot"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_thermal]
dim = 3
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.conductivity_ortho_law]]
law = "linear"
k0 = 6.0
b = 0.003
t_ref = 300.0

[[peri_thermal.conductivity_ortho_law]]
law = "tabulated"
temperatures = [200.0, 320.0, 500.0]
conductivities = [1.4, 2.5, 4.2]

[[peri_thermal.conductivity_ortho_law]]
law = "linear"
k0 = 1.1
b = -0.001
t_ref = 300.0

[run]
steps = 40
dt = 4.0e-4
"#,
        x_lo = -pad,
        x_hi = lx + pad,
        y_lo = -pad,
        y_hi = ly + pad,
        z_lo = -pad,
        z_hi = lz + pad,
    )
}

fn run_rotated_kt_worker() {
    let px: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_THERMAL_ORTHO_MPI_OUTDIR").unwrap());

    let toml = build_rotated_kt_mpi_toml(px, py, pz);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    let e0_dir = out_dir.clone();
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_ortho_rot_kt_mpi");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_ortho_rot_kt_mpi");
            set_thermal_frame_field(&atoms, &pd, &mut th, |p| {
                let x = p[0] / 0.008;
                let y = p[1] / 0.006;
                let z = p[2] / 0.006;
                let angle = 0.35 + 0.9 * x + 0.6 * y - 0.4 * z;
                let axis = [0.3 + 0.5 * y, 0.4 + 0.3 * z, 1.0];
                OrthoFrame::from_axis_angle(axis, angle).d1_d2()
            });
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let x = p[0] / 0.008;
                let y = p[1] / 0.006;
                let z = p[2] / 0.006;
                th.temperature[i] = 300.0
                    + 95.0 * (PI * x).cos()
                    + 45.0 * (PI * y).sin()
                    - 35.0 * (z - 0.5);
                th.heat_capacity[i] = 1.0e6 * (1.0 + 0.25 * x + 0.15 * z);
            }
            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(e0_dir.join("energy0.txt"), format!("{e_global:.17e}"))
                    .expect("write energy0");
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              comm: Res<CommResource>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("dump_ortho_rot_kt_mpi");
            let th = registry.expect::<PeriThermalAtom>("dump_ortho_rot_kt_mpi");

            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(out_dir.join("energy_final.txt"), format!("{e_global:.17e}"))
                    .expect("write energy_final");
            }

            let rank = comm.rank();
            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..nlocal {
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    pd.n0[i],
                    th.surface_correction[i][0],
                    th.surface_correction[i][1],
                    th.surface_correction[i][2],
                    th.conductivity_ortho[i][0],
                    th.conductivity_ortho[i][1],
                    th.conductivity_ortho[i][2],
                    th.ortho_frame_d1[i][0],
                    th.ortho_frame_d1[i][1],
                    th.ortho_frame_d1[i][2],
                    th.ortho_frame_d2[i][0],
                    th.ortho_frame_d2[i][1],
                    th.ortho_frame_d2[i][2],
                    th.heat_rate[i],
                    th.temperature[i],
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn load_rotated_kt_records(
    dir: &std::path::Path,
    nranks: usize,
) -> BTreeMap<u32, RotatedKtAtomRecord> {
    let mut map = BTreeMap::new();
    for r in 0..nranks {
        let path = dir.join(format!("rank_{r}.csv"));
        let f = File::open(&path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            assert_eq!(parts.len(), 16);
            let tag: u32 = parts[0].parse().unwrap();
            let rec = RotatedKtAtomRecord {
                n0: parts[1].parse().unwrap(),
                surf: [
                    parts[2].parse().unwrap(),
                    parts[3].parse().unwrap(),
                    parts[4].parse().unwrap(),
                ],
                k_ortho: [
                    parts[5].parse().unwrap(),
                    parts[6].parse().unwrap(),
                    parts[7].parse().unwrap(),
                ],
                d1: [
                    parts[8].parse().unwrap(),
                    parts[9].parse().unwrap(),
                    parts[10].parse().unwrap(),
                ],
                d2: [
                    parts[11].parse().unwrap(),
                    parts[12].parse().unwrap(),
                    parts[13].parse().unwrap(),
                ],
                heat_rate: parts[14].parse().unwrap(),
                temperature: parts[15].parse().unwrap(),
            };
            assert!(map.insert(tag, rec).is_none(), "duplicate tag {tag}");
        }
    }
    map
}

#[test]
fn mpi_ortho_temp_dependent_rotated_frame_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_rotated_kt_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_ortho_rot_kt_mpi_invariance_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [
        (1usize, 1usize, 1usize),
        (2, 1, 1),
        (2, 2, 1),
        (1, 2, 2),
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
                "mpi_ortho_temp_dependent_rotated_frame_invariance_1_2_4_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_ORTHO_MPI_PX", px.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PY", py.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PZ", pz.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} ({label}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let e0: f64 = fs::read_to_string(run_dir.join("energy0.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_final: f64 = fs::read_to_string(run_dir.join("energy_final.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_rel = (e_final - e0).abs() / e0.abs();
        assert!(
            e_rel < 1e-12,
            "{label}: discrete thermal energy drift {e_rel:.3e} >= 1e-12"
        );

        let records = load_rotated_kt_records(&run_dir, nranks);
        datasets.push((label, records));
    }

    let (_, ref_map) = &datasets[0];
    assert_eq!(ref_map.len(), 8 * 6 * 6, "expected 288 lattice points");

    let max_ref_q = ref_map
        .values()
        .map(|r| r.heat_rate.abs())
        .fold(0.0_f64, f64::max);
    let max_ref_t = ref_map
        .values()
        .map(|r| r.temperature.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_ref_q > 0.0, "expected non-zero rotated k(T) heat rates");

    for (label, cur_map) in &datasets[1..] {
        assert_eq!(
            cur_map.len(),
            ref_map.len(),
            "{label}: atom count mismatch"
        );
        let mut max_dsurf = 0.0_f64;
        let mut max_dk = 0.0_f64;
        let mut max_dframe = 0.0_f64;
        let mut max_dq = 0.0_f64;
        let mut max_dt = 0.0_f64;
        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{label}: missing tag {tag}"));
            assert_eq!(r_cur.n0, r_ref.n0, "{label}: tag {tag} n0 mismatch");
            for a in 0..3 {
                max_dsurf = max_dsurf.max((r_cur.surf[a] - r_ref.surf[a]).abs());
                max_dk = max_dk.max((r_cur.k_ortho[a] - r_ref.k_ortho[a]).abs());
                max_dframe = max_dframe.max((r_cur.d1[a] - r_ref.d1[a]).abs());
                max_dframe = max_dframe.max((r_cur.d2[a] - r_ref.d2[a]).abs());
            }
            max_dq = max_dq.max((r_cur.heat_rate - r_ref.heat_rate).abs());
            max_dt = max_dt.max((r_cur.temperature - r_ref.temperature).abs());
        }
        assert!(
            max_dsurf < 1e-13,
            "{label}: surface_correction mismatch {max_dsurf:.3e}"
        );
        assert!(
            max_dk < 1e-12,
            "{label}: conductivity_ortho mismatch {max_dk:.3e}"
        );
        assert!(
            max_dframe < 1e-14,
            "{label}: ortho_frame mismatch {max_dframe:.3e}"
        );
        let rel_q = max_dq / max_ref_q;
        assert!(
            rel_q < 1e-11,
            "{label}: heat_rate mismatch: max_dq={max_dq:.3e}, scale={max_ref_q:.3e}, rel={rel_q:.3e}"
        );
        let rel_t = max_dt / max_ref_t;
        assert!(
            rel_t < 1e-12,
            "{label}: temperature mismatch: max_dt={max_dt:.3e}, scale={max_ref_t:.3e}, rel={rel_t:.3e}"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}

fn build_multimat_ortho_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    let dx = 0.001_f64;
    let delta = 0.003_f64;
    let lx = 0.008_f64;
    let ly = 0.006_f64;
    let lz = 0.006_f64;
    let pad = 0.002_f64;
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {x_lo}
x_high = {x_hi}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e9
density = 2000.0

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 1.5e9
density = 2500.0

[[dev_soil_peri.materials]]
name = "mat_c"
youngs_mod = 2.0e9
density = 3000.0

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.0, 0.0, 0.0]
max = [0.004, {ly}, {lz}]
spacing = {dx}

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [0.004, 0.0, 0.0]
max = [{lx}, 0.003, {lz}]
spacing = {dx}

[[dev_soil_peri.lattice]]
material = "mat_c"
min = [0.004, 0.003, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_thermal]
dim = 3
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[peri_thermal.conductivity_ortho_law]
k1 = {{ law = "linear", k0 = 4.0, b = 0.002, t_ref = 300.0 }}
k2 = {{ law = "constant", k0 = 2.0 }}
k3 = {{ law = "linear", k0 = 1.0, b = -0.001, t_ref = 300.0 }}

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_a"
law = [
    {{ law = "linear", k0 = 7.0, b = 0.003, t_ref = 300.0 }},
    {{ law = "tabulated", temperatures = [200.0, 320.0, 500.0], conductivities = [1.5, 2.8, 4.4] }},
    {{ law = "linear", k0 = 1.2, b = -0.001, t_ref = 300.0 }},
]
ortho_frame = {{ d1 = [0.8660254037844386, 0.5, 0.0], d2 = [-0.5, 0.8660254037844386, 0.0] }}

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_b"
k1 = {{ law = "tabulated", temperatures = [200.0, 350.0, 500.0], conductivities = [8.0, 12.0, 16.0] }}
k2 = {{ law = "linear", k0 = 3.5, b = 0.002, t_ref = 300.0 }}
k3 = {{ law = "constant", k0 = 1.6 }}
ortho_frame = {{ d1 = [1.0, 0.5, 0.25], d2 = [-0.25, 1.0, 0.5] }}

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_c"
ortho_frame = {{ d1 = [0.0, 0.6, 0.8], d2 = [1.0, 0.0, 0.0] }}

[run]
steps = 40
dt = 3.0e-4
"#,
        x_lo = -pad,
        x_hi = lx + pad,
        y_lo = -pad,
        y_hi = ly + pad,
        z_lo = -pad,
        z_hi = lz + pad,
    )
}

fn run_multimat_ortho_worker() {
    let px: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_THERMAL_ORTHO_MPI_OUTDIR").unwrap());

    let toml = build_multimat_ortho_mpi_toml(px, py, pz);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    let e0_dir = out_dir.clone();
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_multimat_ortho_mpi");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_multimat_ortho_mpi");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let x = p[0] / 0.008;
                let y = p[1] / 0.006;
                let z = p[2] / 0.006;
                th.temperature[i] = 300.0
                    + 95.0 * (PI * x).cos()
                    + 45.0 * (PI * y).sin()
                    - 35.0 * (z - 0.5);
                th.heat_capacity[i] = 1.0e6 * (1.0 + 0.25 * x + 0.15 * z);
            }
            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(e0_dir.join("energy0.txt"), format!("{e_global:.17e}"))
                    .expect("write energy0");
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    // Verify ghost-row forwarding of per-material conductivity_ortho and
    // rotated ortho_frame_d1/d2 on every rank after thermal_ghost_sync.
    app.add_update_system(
        (|atoms: Res<Atom>,
          registry: Res<AtomDataRegistry>,
          cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let total = atoms.len();
            let th = registry.expect::<PeriThermalAtom>("verify_ghost_multimat_ortho");
            let names = ["mat_a", "mat_b", "mat_c"];
            for j in nlocal..total {
                let mat_name = names[atoms.atom_type[j] as usize];
                let exp_k = cfg.conductivity_ortho_at_for_material(mat_name, th.temperature[j]);
                let exp_f = cfg.ortho_frame_for_material(mat_name);
                for a in 0..3 {
                    let dk = (th.conductivity_ortho[j][a] - exp_k[a]).abs();
                    assert!(
                        dk < 1e-12,
                        "ghost row {j} ({mat_name}) axis {a}: k_ortho={} vs expected={}",
                        th.conductivity_ortho[j][a],
                        exp_k[a]
                    );
                    assert!(
                        (th.ortho_frame_d1[j][a] - exp_f.e1[a]).abs() < 1e-14,
                        "ghost row {j} ({mat_name}) d1[{a}] mismatch"
                    );
                    assert!(
                        (th.ortho_frame_d2[j][a] - exp_f.e2[a]).abs() < 1e-14,
                        "ghost row {j} ({mat_name}) d2[{a}] mismatch"
                    );
                }
            }
        })
        .after("peri_thermal_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              comm: Res<CommResource>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("dump_multimat_ortho_mpi");
            let th = registry.expect::<PeriThermalAtom>("dump_multimat_ortho_mpi");

            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(out_dir.join("energy_final.txt"), format!("{e_global:.17e}"))
                    .expect("write energy_final");
            }

            let rank = comm.rank();
            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..nlocal {
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    pd.n0[i],
                    th.surface_correction[i][0],
                    th.surface_correction[i][1],
                    th.surface_correction[i][2],
                    th.conductivity_ortho[i][0],
                    th.conductivity_ortho[i][1],
                    th.conductivity_ortho[i][2],
                    th.ortho_frame_d1[i][0],
                    th.ortho_frame_d1[i][1],
                    th.ortho_frame_d1[i][2],
                    th.ortho_frame_d2[i][0],
                    th.ortho_frame_d2[i][1],
                    th.ortho_frame_d2[i][2],
                    th.heat_rate[i],
                    th.temperature[i],
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

#[test]
fn mpi_multimat_ortho_laws_rotated_frame_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_multimat_ortho_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_multimat_ortho_mpi_invariance_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [
        (1usize, 1usize, 1usize),
        (2, 1, 1),
        (2, 2, 1),
        (1, 2, 2),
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
                "mpi_multimat_ortho_laws_rotated_frame_invariance_1_2_4_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_ORTHO_MPI_PX", px.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PY", py.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PZ", pz.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} ({label}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let e0: f64 = fs::read_to_string(run_dir.join("energy0.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_final: f64 = fs::read_to_string(run_dir.join("energy_final.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_rel = (e_final - e0).abs() / e0.abs();
        assert!(
            e_rel < 1e-12,
            "{label}: discrete thermal energy drift {e_rel:.3e} >= 1e-12"
        );

        let records = load_rotated_kt_records(&run_dir, nranks);
        datasets.push((label, records));
    }

    let (_, ref_map) = &datasets[0];
    assert_eq!(ref_map.len(), 8 * 6 * 6, "expected 288 lattice points");

    let max_ref_q = ref_map
        .values()
        .map(|r| r.heat_rate.abs())
        .fold(0.0_f64, f64::max);
    let max_ref_t = ref_map
        .values()
        .map(|r| r.temperature.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_ref_q > 0.0,
        "expected non-zero multi-material ortho k(T) heat rates"
    );

    for (label, cur_map) in &datasets[1..] {
        assert_eq!(
            cur_map.len(),
            ref_map.len(),
            "{label}: atom count mismatch"
        );
        let mut max_dsurf = 0.0_f64;
        let mut max_dk = 0.0_f64;
        let mut max_dframe = 0.0_f64;
        let mut max_dq = 0.0_f64;
        let mut max_dt = 0.0_f64;
        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{label}: missing tag {tag}"));
            assert_eq!(r_cur.n0, r_ref.n0, "{label}: tag {tag} n0 mismatch");
            for a in 0..3 {
                max_dsurf = max_dsurf.max((r_cur.surf[a] - r_ref.surf[a]).abs());
                max_dk = max_dk.max((r_cur.k_ortho[a] - r_ref.k_ortho[a]).abs());
                max_dframe = max_dframe.max((r_cur.d1[a] - r_ref.d1[a]).abs());
                max_dframe = max_dframe.max((r_cur.d2[a] - r_ref.d2[a]).abs());
            }
            max_dq = max_dq.max((r_cur.heat_rate - r_ref.heat_rate).abs());
            max_dt = max_dt.max((r_cur.temperature - r_ref.temperature).abs());
        }
        assert!(
            max_dsurf < 1e-13,
            "{label}: surface_correction mismatch {max_dsurf:.3e}"
        );
        assert!(
            max_dk < 1e-12,
            "{label}: conductivity_ortho mismatch {max_dk:.3e}"
        );
        assert!(
            max_dframe < 1e-14,
            "{label}: ortho_frame mismatch {max_dframe:.3e}"
        );
        let rel_q = max_dq / max_ref_q;
        assert!(
            rel_q < 1e-11,
            "{label}: heat_rate mismatch: max_dq={max_dq:.3e}, scale={max_ref_q:.3e}, rel={rel_q:.3e}"
        );
        let rel_t = max_dt / max_ref_t;
        assert!(
            rel_t < 1e-12,
            "{label}: temperature mismatch: max_dt={max_dt:.3e}, scale={max_ref_t:.3e}, rel={rel_t:.3e}"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}

fn build_low_m_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    let dx = 0.001_f64;
    let delta = 2.015 * dx;
    let lx = 0.008_f64;
    let ly = 0.006_f64;
    let lz = 0.006_f64;
    let pad = 0.002_f64;
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {x_lo}
x_high = {x_hi}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0025
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "ortho"
youngs_mod = 1.0e9
density = 2000.0

[[dev_soil_peri.lattice]]
material = "ortho"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_thermal]
dim = 3
conductivity_ortho = [2.0, 2.0, 1.0]
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[run]
steps = 40
dt = 5.0e-4
"#,
        x_lo = -pad,
        x_hi = lx + pad,
        y_lo = -pad,
        y_hi = ly + pad,
        z_lo = -pad,
        z_hi = lz + pad,
    )
}

fn run_low_m_worker() {
    let px: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_ORTHO_MPI_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_THERMAL_ORTHO_MPI_OUTDIR").unwrap());

    let toml = build_low_m_mpi_toml(px, py, pz);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    let e0_dir = out_dir.clone();
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_ortho_low_m_mpi");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_ortho_low_m_mpi");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let x = p[0] / 0.008;
                let y = p[1] / 0.006;
                let z = p[2] / 0.006;
                th.temperature[i] = 300.0
                    + 90.0 * (PI * x).cos()
                    + 40.0 * (PI * y).sin()
                    - 30.0 * (z - 0.5);
                th.conductivity_ortho[i] = [
                    2.0 + 3.0 * x,
                    2.0 + 1.5 * y,
                    1.0 + 0.4 * z,
                ];
                th.heat_capacity[i] = 1.0e6 * (1.0 + 0.25 * x + 0.15 * z);
            }
            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(e0_dir.join("energy0.txt"), format!("{e_global:.17e}"))
                    .expect("write energy0");
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              comm: Res<CommResource>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("dump_ortho_low_m_mpi");
            let th = registry.expect::<PeriThermalAtom>("dump_ortho_low_m_mpi");

            let e_local = compute_thermal_energy(&pd, &th, nlocal);
            let e_global = comm.all_reduce_sum_f64(e_local);
            if comm.rank() == 0 {
                fs::write(out_dir.join("energy_final.txt"), format!("{e_global:.17e}"))
                    .expect("write energy_final");
            }

            let rank = comm.rank();
            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..nlocal {
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    pd.n0[i],
                    th.surface_correction[i][0],
                    th.surface_correction[i][1],
                    th.surface_correction[i][2],
                    th.heat_rate[i],
                    th.temperature[i],
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

#[test]
fn mpi_ortho_thermal_low_m_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_low_m_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_ortho_low_m_mpi_invariance_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [
        (1usize, 1usize, 1usize),
        (2, 1, 1),
        (2, 2, 1),
        (1, 2, 2),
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
                "mpi_ortho_thermal_low_m_invariance_1_2_4_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_ORTHO_MPI_PX", px.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PY", py.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_PZ", pz.to_string())
            .env("PERI_THERMAL_ORTHO_MPI_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} ({label}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let e0: f64 = fs::read_to_string(run_dir.join("energy0.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_final: f64 = fs::read_to_string(run_dir.join("energy_final.txt"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let e_rel = (e_final - e0).abs() / e0.abs();
        assert!(
            e_rel < 1e-12,
            "{label}: discrete thermal energy drift {e_rel:.3e} >= 1e-12"
        );

        let records = load_rank_records(&run_dir, nranks);
        datasets.push((label, records));
    }

    let (_, ref_map) = &datasets[0];
    assert_eq!(ref_map.len(), 8 * 6 * 6, "expected 288 lattice points");

    let max_ref_q = ref_map
        .values()
        .map(|r| r.heat_rate.abs())
        .fold(0.0_f64, f64::max);
    let max_ref_t = ref_map
        .values()
        .map(|r| r.temperature.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_ref_q > 0.0, "expected non-zero low-m orthotropic heat rates");

    for (label, cur_map) in &datasets[1..] {
        assert_eq!(
            cur_map.len(),
            ref_map.len(),
            "{label}: atom count mismatch"
        );
        let mut max_dsurf = 0.0_f64;
        let mut max_dq = 0.0_f64;
        let mut max_dt = 0.0_f64;
        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{label}: missing tag {tag}"));
            assert_eq!(r_cur.n0, r_ref.n0, "{label}: tag {tag} n0 mismatch");
            for a in 0..3 {
                max_dsurf = max_dsurf.max((r_cur.surf[a] - r_ref.surf[a]).abs());
            }
            max_dq = max_dq.max((r_cur.heat_rate - r_ref.heat_rate).abs());
            max_dt = max_dt.max((r_cur.temperature - r_ref.temperature).abs());
        }
        assert!(
            max_dsurf < 1e-13,
            "{label}: low-m surface_correction mismatch {max_dsurf:.3e}"
        );
        let rel_q = max_dq / max_ref_q;
        assert!(
            rel_q < 1e-11,
            "{label}: low-m heat_rate mismatch: max_dq={max_dq:.3e}, scale={max_ref_q:.3e}, rel={rel_q:.3e}"
        );
        let rel_t = max_dt / max_ref_t;
        assert!(
            rel_t < 1e-12,
            "{label}: low-m temperature mismatch: max_dt={max_dt:.3e}, scale={max_ref_t:.3e}, rel={rel_t:.3e}"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}
