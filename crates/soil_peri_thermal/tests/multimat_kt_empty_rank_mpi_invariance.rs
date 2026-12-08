//! 1/2/4/8-rank MPI decomposition invariance test for:
//! - optional per-material [`soil_peri_thermal::ConductivityLaw`] overrides across a
//!   multi-material interface (`Linear` on `mat_a`, `Tabulated` on `mat_b`);
//! - fictitious-collar bulk `surface_correction` handling (`f_int`) on
//!   [`soil_peri_thermal::FixedLayer`] collar points; and
//! - empty-rank coupled thermo-mechanical fracture (`PeriStatePlugin` +
//!   `PeriThermalPlugin` + `PeriThermoMechPlugin` with
//!   `DamageWeightedVolume::Current` and active critical-stretch bond breakage).
//!
//! When invoked via
//! `cargo test -p soil_peri_thermal --features mpi_backend,precision-double`,
//! the parent test spawns `mpirun --oversubscribe -np {1,2,4,8}` for `1x1x1`,
//! `2x1x1`, `2x2x1`, and `2x2x2` decompositions. All lattice points are placed
//! in the low-x half of the domain (`x in [0.0, 0.008]`, domain `x in [-0.002, 0.022]`)
//! so that:
//! - at `2x1x1`, rank 1 is completely empty (`nlocal == 0`);
//! - at `2x2x1`, 2 of 4 ranks are empty while the 2 non-empty ranks split the
//!   body and `FixedLayer` collar across `y = 0.006 m`;
//! - at `2x2x2`, 4 of 8 ranks are empty while the 4 non-empty ranks split the
//!   body across `y = 0.006 m` AND directly along the `mat_a`/`mat_b` material
//!   interface at `z = 0.006 m`.
//!
//! Verifies exact `0` mismatch on `atom_type`, `n0`, `broken_bonds`,
//! `broken_hash`, and `min_nlocal == 0` for `np >= 2`, exact collar
//! `surface_correction == f_int`, and `< 1e-10` relative invariance on all
//! continuous coupled fields (`damage`, `surface_correction`, `temperature`,
//! `conductivity`, `heat_rate`, `force`).

#![cfg(feature = "mpi_backend")]
#![allow(clippy::unnecessary_cast)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_state::{PeriStatePlugin, BOND_BROKEN};
use soil_peri_thermal::{
    resolve_material_conductivity_laws, PeriThermalAtom, PeriThermalPlugin, PeriThermoMechPlugin,
    ThermalConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommResource, CommunicationPlugin, Config, DomainPlugin,
    NeighborPlugin, ParticleSimScheduleSet, RunConfig, RunPlugin, RunState,
};

const WORKER_ENV: &str = "PERI_THERMAL_MULTIMAT_EMPTY_MPI_WORKER";

#[derive(Clone, Debug)]
struct AtomRecord {
    atom_type: u32,
    n0: f64,
    broken_bonds: usize,
    broken_hash: u64,
    damage: f64,
    surf_corr: [f64; 3],
    temperature: f64,
    conductivity: f64,
    heat_rate: f64,
    force: [f64; 3],
    is_collar: bool,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn build_mpi_toml(px: usize, py: usize, pz: usize) -> String {
    // Domain x in [-0.002, 0.022] -> midpoint x = 0.010 m.
    // Lattice occupies x in [0.0, 0.007], y in [0.0, 0.012], z in [0.0, 0.012],
    // with delta = 0.003 m. Since 0.007 + 0.003 = 0.010 <= midpoint, the high-x
    // half of ranks (px = 2) owns zero local atoms (nlocal == 0).
    // Meanwhile py = 2 cuts y at 0.006 m (splitting the collar and fracturing body),
    // and pz = 2 cuts z at 0.006 m (directly on the mat_a / mat_b interface).
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = -0.002
x_high = 0.022
y_low = 0.0
y_high = 0.012
z_low = 0.0
z_high = 0.012
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.15
bin_size = 0.0036
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 72.0e9
poisson_ratio = 0.22
density = 2440.0
critical_stretch = 4.2e-4

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 54.0e9
poisson_ratio = 0.29
density = 2150.0
critical_stretch = 4.5e-4

[[dev_soil_peri.interfaces]]
material_a = "mat_a"
material_b = "mat_b"
critical_stretch = 3.9e-4

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [0.0, 0.0, 0.0]
max = [0.007, 0.012, 0.006]
spacing = 0.001

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [0.0, 0.0, 0.006]
max = [0.007, 0.012, 0.012]
spacing = 0.001

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"
damage_weighted_volume = "current"
min_weighted_volume_ratio = 0.05

[peri_thermal]
dim = 3
conductivity = 1.0e7
specific_heat = 1000.0
initial_temperature = 300.0
reference_temperature = 300.0
thermal_expansion = 1.0e-5
update_temperature = true
surface_correction = true

[[peri_thermal.material_conductivity_laws]]
material = "mat_a"
law = "linear"
k0 = 2.4e7
b = 0.004
t_ref = 300.0

[[peri_thermal.material_conductivity_laws]]
material = "mat_b"
law = "tabulated"
temperatures = [180.0, 240.0, 270.0, 300.0, 340.0]
conductivities = [1.0e7, 1.35e7, 1.65e7, 1.90e7, 2.15e7]

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.00101
depth = 0.00105
value = 215.0
mode = "constant"

[run]
steps = 12
dt = 4.0e-8
"#
    )
}

fn run_worker() {
    let px: usize = std::env::var("PERI_THERMAL_MM_EMPTY_PX")
        .unwrap()
        .parse()
        .unwrap();
    let py: usize = std::env::var("PERI_THERMAL_MM_EMPTY_PY")
        .unwrap()
        .parse()
        .unwrap();
    let pz: usize = std::env::var("PERI_THERMAL_MM_EMPTY_PZ")
        .unwrap()
        .parse()
        .unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_THERMAL_MM_EMPTY_OUTDIR").unwrap());

    let toml = build_mpi_toml(px, py, pz);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStatePlugin)
        .add_plugins(PeriThermalPlugin)
        .add_plugins(PeriThermoMechPlugin);

    // Verify per-material k(T) directly on every ghost row right after thermal_ghost_sync.
    app.add_update_system(
        (|atoms: Res<Atom>,
          registry: Res<AtomDataRegistry>,
          table: Res<PeriMaterialTable>,
          cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let ntotal = atoms.len();
            if ntotal <= nlocal {
                return;
            }
            let laws = resolve_material_conductivity_laws(&cfg, &table);
            let th = registry.expect::<PeriThermalAtom>("check_ghost_k");
            for j in nlocal..ntotal {
                let ty = atoms.atom_type[j] as usize;
                let expected = laws[ty]
                    .as_ref()
                    .expect("per-material law")
                    .eval(th.temperature[j]);
                let rel = (th.conductivity[j] - expected).abs() / expected.max(1.0e-30);
                assert!(
                    rel < 1.0e-14,
                    "ghost {j} type={ty} T={}: k={}, expected={}, rel={rel:.3e}",
                    th.temperature[j],
                    th.conductivity[j],
                    expected
                );
            }
        })
        .after("peri_thermal_ghost_sync")
        .before("peri_state_dilatation"),
        ParticleSimScheduleSet::PreForce,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              cfg: Res<ThermalConfig>,
              run_config: Res<RunConfig>,
              run_state: Res<RunState>,
              comm: Res<CommResource>| {
            let total_steps = run_config.current_stage(0).steps as usize;
            if run_state.total_cycle + 1 < total_steps {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let min_nlocal = comm.all_reduce_min_f64(nlocal as f64) as usize;
            if comm.size() > 1 {
                assert_eq!(
                    min_nlocal, 0,
                    "expected at least one empty rank for comm.size()={}",
                    comm.size()
                );
            }

            let pd = registry.expect::<PeriAtom>("dump");
            let th = registry.expect::<PeriThermalAtom>("dump");
            let bonds = registry.expect::<BondStore>("dump");

            let rank = comm.rank();
            let path = out_dir.join(format!("rank_{rank}.csv"));
            let mut w = BufWriter::new(File::create(&path).expect("create rank csv"));
            for i in 0..nlocal {
                let mut nb = 0usize;
                let mut bhash = 0u64;
                for b in &bonds.bonds[i] {
                    if b.bond_type == BOND_BROKEN {
                        nb += 1;
                        bhash = bhash.wrapping_add(splitmix64(b.partner_tag as u64));
                    }
                }
                let is_collar = cfg
                    .fixed_layers
                    .iter()
                    .any(|layer| layer.contains(pd.ref_pos[i]));
                writeln!(
                    w,
                    "{},{},{:.17e},{},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{}",
                    atoms.tag[i],
                    atoms.atom_type[i],
                    pd.n0[i],
                    nb,
                    bhash,
                    pd.damage[i],
                    th.surface_correction[i][0],
                    th.surface_correction[i][1],
                    th.surface_correction[i][2],
                    th.temperature[i],
                    th.conductivity[i],
                    th.heat_rate[i],
                    atoms.force[i][0] as f64,
                    atoms.force[i][1] as f64,
                    atoms.force[i][2] as f64,
                    u8::from(is_collar),
                )
                .expect("write csv row");
            }
            w.flush().expect("flush csv");
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn load_rank_records(dir: &std::path::Path, nranks: usize) -> (BTreeMap<u32, AtomRecord>, usize) {
    let mut map = BTreeMap::new();
    let mut empty_ranks = 0usize;
    for r in 0..nranks {
        let path = dir.join(format!("rank_{r}.csv"));
        let f = File::open(&path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
        let mut count_r = 0usize;
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            count_r += 1;
            let p: Vec<&str> = line.split(',').collect();
            assert_eq!(p.len(), 16);
            let tag: u32 = p[0].parse().unwrap();
            let rec = AtomRecord {
                atom_type: p[1].parse().unwrap(),
                n0: p[2].parse().unwrap(),
                broken_bonds: p[3].parse().unwrap(),
                broken_hash: p[4].parse().unwrap(),
                damage: p[5].parse().unwrap(),
                surf_corr: [
                    p[6].parse().unwrap(),
                    p[7].parse().unwrap(),
                    p[8].parse().unwrap(),
                ],
                temperature: p[9].parse().unwrap(),
                conductivity: p[10].parse().unwrap(),
                heat_rate: p[11].parse().unwrap(),
                force: [
                    p[12].parse().unwrap(),
                    p[13].parse().unwrap(),
                    p[14].parse().unwrap(),
                ],
                is_collar: p[15] == "1",
            };
            assert!(map.insert(tag, rec).is_none(), "duplicate tag {tag}");
        }
        if count_r == 0 {
            empty_ranks += 1;
        }
    }
    (map, empty_ranks)
}

#[test]
fn mpi_multimat_kt_and_empty_rank_fracture_invariance_1_2_4_8_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_worker();
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_thermal_mm_empty_mpi_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let configs = [
        (1usize, 1usize, 1usize, 0usize),
        (2, 1, 1, 1),
        (2, 2, 1, 2),
        (2, 2, 2, 4),
    ];
    let mut datasets = Vec::new();

    for (px, py, pz, expected_empty) in configs {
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
                "mpi_multimat_kt_and_empty_rank_fracture_invariance_1_2_4_8_ranks",
                "--nocapture",
            ])
            .env(WORKER_ENV, "1")
            .env("PERI_THERMAL_MM_EMPTY_PX", px.to_string())
            .env("PERI_THERMAL_MM_EMPTY_PY", py.to_string())
            .env("PERI_THERMAL_MM_EMPTY_PZ", pz.to_string())
            .env("PERI_THERMAL_MM_EMPTY_OUTDIR", &run_dir)
            .output()
            .expect("spawn mpirun");

        assert!(
            output.status.success(),
            "mpirun -np {nranks} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let (records, empty_ranks) = load_rank_records(&run_dir, nranks);
        assert_eq!(
            empty_ranks, expected_empty,
            "np={nranks}: expected {expected_empty} empty ranks, got {empty_ranks}"
        );
        datasets.push((nranks, records));
    }

    let (_, ref_map) = &datasets[0];
    assert_eq!(ref_map.len(), 7 * 12 * 12, "expected 1008 lattice points");

    // Activity guards: both materials present, distinct k(T) ranges, active fracture,
    // and collar points carry interior bulk f_int.
    let broken_mat0: usize = ref_map
        .values()
        .filter(|r| r.atom_type == 0)
        .map(|r| r.broken_bonds)
        .sum();
    let broken_mat1: usize = ref_map
        .values()
        .filter(|r| r.atom_type == 1)
        .map(|r| r.broken_bonds)
        .sum();
    assert!(
        broken_mat0 > 0 && broken_mat1 > 0,
        "expected active bond breakage in both materials, got mat0={broken_mat0}, mat1={broken_mat1}"
    );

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
                "collar surf_corr[{a}]={sc} != f_int[{a}]={fi}",
            );
        }
    }
    assert!(n_collar > 0, "expected FixedLayer collar points");

    let max_ref_hr = ref_map
        .values()
        .map(|r| r.heat_rate.abs())
        .fold(0.0f64, f64::max);
    let max_ref_force = ref_map
        .values()
        .flat_map(|r| r.force)
        .map(f64::abs)
        .fold(0.0f64, f64::max);
    let max_ref_k = ref_map
        .values()
        .map(|r| r.conductivity.abs())
        .fold(0.0f64, f64::max);
    assert!(max_ref_hr > 0.0 && max_ref_force > 0.0 && max_ref_k > 0.0);

    for (nranks, cur_map) in &datasets[1..] {
        assert_eq!(cur_map.len(), ref_map.len(), "{nranks}-rank atom count mismatch");
        let mut max_ddam = 0.0f64;
        let mut max_dsc = 0.0f64;
        let mut max_dt = 0.0f64;
        let mut max_dk = 0.0f64;
        let mut max_dhr = 0.0f64;
        let mut max_df = 0.0f64;

        for (tag, r_ref) in ref_map {
            let r_cur = cur_map
                .get(tag)
                .unwrap_or_else(|| panic!("{nranks}-rank missing tag {tag}"));
            assert_eq!(r_cur.atom_type, r_ref.atom_type, "{nranks}-rank tag {tag} type mismatch");
            assert_eq!(r_cur.n0, r_ref.n0, "{nranks}-rank tag {tag} n0 mismatch");
            assert_eq!(
                r_cur.broken_bonds, r_ref.broken_bonds,
                "{nranks}-rank tag {tag} broken_bonds mismatch"
            );
            assert_eq!(
                r_cur.broken_hash, r_ref.broken_hash,
                "{nranks}-rank tag {tag} broken_hash mismatch"
            );
            max_ddam = max_ddam.max((r_cur.damage - r_ref.damage).abs());
            max_dt = max_dt.max((r_cur.temperature - r_ref.temperature).abs());
            max_dk = max_dk.max((r_cur.conductivity - r_ref.conductivity).abs());
            max_dhr = max_dhr.max((r_cur.heat_rate - r_ref.heat_rate).abs());
            for a in 0..3 {
                max_dsc = max_dsc.max((r_cur.surf_corr[a] - r_ref.surf_corr[a]).abs());
                max_df = max_df.max((r_cur.force[a] - r_ref.force[a]).abs());
            }
        }

        assert!(max_ddam <= 1e-14, "{nranks}-rank damage mismatch {max_ddam:.3e}");
        assert!(max_dsc <= 1e-12, "{nranks}-rank surface_correction mismatch {max_dsc:.3e}");
        assert!(max_dt <= 1e-10, "{nranks}-rank temperature mismatch {max_dt:.3e}");
        assert!(
            max_dk / max_ref_k <= 1e-12,
            "{nranks}-rank conductivity rel mismatch {:.3e}",
            max_dk / max_ref_k
        );
        assert!(
            max_dhr / max_ref_hr <= 1e-10,
            "{nranks}-rank heat_rate rel mismatch {:.3e}",
            max_dhr / max_ref_hr
        );
        assert!(
            max_df / max_ref_force <= 1e-10,
            "{nranks}-rank force rel mismatch {:.3e}",
            max_df / max_ref_force
        );
    }

    let _ = fs::remove_dir_all(&base_dir);
}
