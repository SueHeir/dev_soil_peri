//! 1/2/4-rank MPI decomposition invariance tests for
//! `soil_peri_thermal::PeriBondThermoMechPlugin` with `PartialVolumeScheme::Linear`
//! and per-pair `critical_stretch_ij` interface overrides (`f64::INFINITY`).
//!
//! When invoked via
//! `cargo test -p soil_peri_thermal --features mpi_backend,precision-double`,
//! the parent test spawns `mpirun --oversubscribe -np {1,2,4}` on this test
//! binary for `1x1x1`, `2x1x1`, and `2x2x1` MPI decompositions (placing an MPI
//! rank cut directly along the multi-material interface) and verifies
//! tag-matched invariance of `n0`, `damage`, interface/bulk breakage counts,
//! and coupled thermo-mechanical force vectors to `< 1e-11` relative tolerance.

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
use soil_peri_bond::{BondBasedPlugin, BOND_BROKEN};
use soil_peri_thermal::{
    PeriBondThermoMechPlugin, PeriThermalAtom, PeriThermalPlugin, ThermalTagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommResource, CommunicationPlugin, Config, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, RunPlugin,
};

const WORKER_ENV: &str = "PERI_THERMAL_BOND_MPI_INVARIANCE_WORKER";

#[derive(Clone, Debug)]
struct AtomRecord {
    n0: f64,
    damage: f64,
    bulk_broken: usize,
    iface_broken: usize,
    force: [f64; 3],
}

fn build_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    let dx = 0.01;
    let delta = 0.03; // m = 3 -> Linear search radius = 0.035
    let lx_half = 0.06;
    let lx = 0.12;
    let ly = 0.06;
    let lz = 0.04;
    let pad = 0.02;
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
bin_size = 0.036
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e9
density = 1200.0
critical_stretch = 0.01

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 2.0e9
density = 1800.0
critical_stretch = 0.01

[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = inf

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.0, 0.0, 0.0]
max = [{lx_half}, {ly}, {lz}]
spacing = {dx}

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [{lx_half}, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_bond]
partial_volume = "linear"

[peri_thermal]
dim = "three"
conductivity = 1.0
heat_capacity = 1.0e6
initial_temperature = 300.0
reference_temperature = 300.0
thermal_expansion = 1.0e-4
eigenstrain = 0.0
surface_correction = false

[run]
steps = 1
dt = 1.0e-7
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
    let px: usize = std::env::var("PERI_THERMAL_BOND_MPI_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_BOND_MPI_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_BOND_MPI_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_THERMAL_BOND_MPI_OUTDIR").unwrap());

    let toml = build_mpi_toml(px, py, pz);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(BondBasedPlugin)
        .add_plugins(PeriThermalPlugin)
        .add_plugins(PeriBondThermoMechPlugin);

    // Prescribe a spatially varying cooling + eigenstrain field on locals before
    // thermal_ghost_sync so ghosts receive it via MPI forward communication.
    // Constrained cooling gives s_mech = -alpha*dT - eig > 0.01 in the cooled zone,
    // breaking bulk bonds while leaving the unbreakable A-B interface intact.
    app.add_update_system(
        (|mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let pd = registry.expect::<PeriAtom>("prescribe_thermal");
            let mut th = registry.expect_mut::<PeriThermalAtom>("prescribe_thermal");
            let lx = 0.12f64;
            for i in 0..atoms.nlocal() as usize {
                let x0 = pd.ref_pos[i];
                // Cool by 80 K to 160 K across x => alpha*dT in [-0.016, -0.008]
                th.temperature[i] = 300.0 - (80.0 + 80.0 * (x0[0] / lx));
                th.eigenstrain[i] = -0.004 * (x0[1] / 0.06);
                atoms.force[i] = [0.0; 3];
            }
        })
        .before("peri_thermal_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );

    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, comm: Res<CommResource>| {
            let pd = registry.expect::<PeriAtom>("dump");
            let bonds = registry.expect::<BondStore>("dump");
            let map = ThermalTagIndex::build(&atoms);

            let rank = comm.rank();
            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..atoms.nlocal() as usize {
                let ti = atoms.atom_type[i];
                let mut bulk_broken = 0usize;
                let mut iface_broken = 0usize;
                for b in &bonds.bonds[i] {
                    if b.bond_type == BOND_BROKEN {
                        if let Some(j) = map.get(b.partner_tag) {
                            if atoms.atom_type[j] == ti {
                                bulk_broken += 1;
                            } else {
                                iface_broken += 1;
                            }
                        }
                    }
                }
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{},{},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    pd.n0[i],
                    pd.damage[i],
                    bulk_broken,
                    iface_broken,
                    atoms.force[i][0] as f64,
                    atoms.force[i][1] as f64,
                    atoms.force[i][2] as f64,
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostForce,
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
            assert_eq!(parts.len(), 8);
            let tag: u32 = parts[0].parse().unwrap();
            let rec = AtomRecord {
                n0: parts[1].parse().unwrap(),
                damage: parts[2].parse().unwrap(),
                bulk_broken: parts[3].parse().unwrap(),
                iface_broken: parts[4].parse().unwrap(),
                force: [
                    parts[5].parse().unwrap(),
                    parts[6].parse().unwrap(),
                    parts[7].parse().unwrap(),
                ],
            };
            assert!(map.insert(tag, rec).is_none(), "duplicate tag {tag}");
        }
    }
    map
}

#[test]
fn mpi_bond_thermomech_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_bond_mpi_invariance_{}",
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
                "mpi_bond_thermomech_invariance_1_2_4_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_BOND_MPI_PX", px.to_string())
            .env("PERI_THERMAL_BOND_MPI_PY", py.to_string())
            .env("PERI_THERMAL_BOND_MPI_PZ", pz.to_string())
            .env("PERI_THERMAL_BOND_MPI_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let records = load_rank_records(&run_dir, nranks);
        datasets.push((nranks, records));
    }

    let (_, ref_map) = &datasets[0];
    assert_eq!(ref_map.len(), 12 * 6 * 4, "expected 288 lattice points");

    let total_bulk_broken: usize = ref_map.values().map(|r| r.bulk_broken).sum();
    let total_iface_broken: usize = ref_map.values().map(|r| r.iface_broken).sum();
    assert!(
        total_bulk_broken > 0,
        "expected bulk bonds to break under constrained cooling/eigenstrain"
    );
    assert_eq!(
        total_iface_broken, 0,
        "unbreakable multi-material interface must have zero broken bonds"
    );

    let max_ref_force = ref_map
        .values()
        .flat_map(|r| r.force)
        .map(f64::abs)
        .fold(0.0f64, f64::max);
    assert!(
        max_ref_force > 0.0,
        "expected non-zero surviving thermo-mechanical bond forces"
    );

    for (nranks, cur_map) in &datasets[1..] {
        assert_eq!(
            cur_map.len(),
            ref_map.len(),
            "{nranks}-rank atom count mismatch"
        );
        let mut max_df = 0.0f64;
        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{nranks}-rank missing tag {tag}"));
            assert_eq!(r_cur.n0, r_ref.n0, "{nranks}-rank tag {tag} n0 mismatch");
            assert_eq!(
                r_cur.bulk_broken, r_ref.bulk_broken,
                "{nranks}-rank tag {tag} bulk_broken mismatch"
            );
            assert_eq!(
                r_cur.iface_broken, r_ref.iface_broken,
                "{nranks}-rank tag {tag} iface_broken mismatch"
            );
            assert!(
                (r_cur.damage - r_ref.damage).abs() <= 1.0e-15,
                "{nranks}-rank tag {tag} damage mismatch: {} vs {}",
                r_cur.damage,
                r_ref.damage
            );
            for k in 0..3 {
                max_df = max_df.max((r_cur.force[k] - r_ref.force[k]).abs());
            }
        }
        let rel = max_df / max_ref_force;
        assert!(
            rel < 1.0e-11,
            "{nranks}-rank thermo-mechanical bond force mismatch: max_df={max_df:.3e}, scale={max_ref_force:.3e}, rel={rel:.3e}"
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}
