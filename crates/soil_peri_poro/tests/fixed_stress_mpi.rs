//! 1/2/4-rank MPI decomposition invariance tests for `soil_peri_poro::fixed_stress`
//! (`dilatation_on_point_in_domain`, `virial_sigma_zz_on_point`,
//! `eval_lps_slice_force`, and `eval_slab_lps_response`) under
//! `SurfaceCorrection::Energy` and `SurfaceCorrection::Directional`.
//!
//! When invoked via `cargo test -p soil_peri_poro --features mpi_backend,precision-double`,
//! the parent test spawns `mpirun --oversubscribe -np {1,2,4}` on this test
//! binary for `1x1x1`, `2x1x1`, and `2x2x1` MPI decompositions and verifies
//! per-atom tag-matched invariance and slice-summed LPS/virial consistency to
//! machine precision (`< 1e-10`, accounting for `e = y - r0` rounding at `1e-4` strain).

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
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_poro::{
    dilatation_on_point_in_domain, eval_lps_slice_force, eval_slab_lps_response,
    poro_force_on_point_in_domain, virial_sigma_zz_on_point, ColumnSlices, PeriPoroAtom,
    PeriPoroDataPlugin, PoroConfig, SlabSlices,
};
use soil_peri_state::{
    state_force_on_point_in_domain, tag_index_map, PeriStateAtom, PeriStateDataPlugin, StateConfig,
};
use soil_core::{
    forward_comm_overlap, Atom, AtomDataRegistry, BondStore, CommBuffers, CommResource,
    CommTopology, CommunicationPlugin, Config, Domain, DomainPlugin, NeighborPlugin,
    ParticleSimScheduleSet, Real, RunPlugin,
};

const WORKER_ENV: &str = "PERI_PORO_FIXED_STRESS_MPI_WORKER";

#[derive(Clone, Debug)]
struct AtomRecord {
    x0: f64,
    z0: f64,
    theta_3d: f64,
    szz_lps_3d: f64,
    szz_poro_3d: f64,
    flps_3d: [f64; 3],
    fporo_3d: [f64; 3],
    flps_1d_z: f64,
    flps_slab_x: f64,
    szz_slab_lps: f64,
    g_dil: f64,
    c_dir: [f64; 3],
}

fn build_mpi_toml(px: usize, py: usize, pz: usize, sc: &str, wv: &str) -> String {
    let dx = 0.01;
    let delta = 0.03; // m = 3
    let lx = 0.12; // 12 cells periodic in x
    let ly = 0.08; // 8 cells free in y
    let lz = 0.06; // 6 cells free in z
    let pad = 0.02;
    format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = 0.0
x_high = {lx}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "periodic"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.032
every = 1
check = false
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat"
youngs_mod = 1.0e8
poisson_ratio = 0.25
density = 2000.0

[[dev_soil_peri.lattice]]
material = "mat"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "{wv}"
surface_correction = "{sc}"

[peri_poro]
biot_alpha = 0.85
storage = 1.0e-9
viscosity = 1.0e-3
initial_pressure = 0.0
dim = "three"
mobility_normalization = "discrete"

[run]
steps = 1
dt = 1.0e-4
"#,
        y_lo = -pad,
        y_hi = ly + pad,
        z_lo = -pad,
        z_hi = lz + pad,
    )
}

fn sync_mpi_ghosts(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    topo: &CommTopology,
    comm: &CommResource,
    buffers: &mut CommBuffers,
) {
    let mut pool = std::mem::take(&mut buffers.forward_scratch);
    forward_comm_overlap(atoms, registry, topo, &**comm, &mut pool, &mut |_| {});
    buffers.forward_scratch = pool;
}

fn run_worker() {
    let px: usize = std::env::var("PERI_PORO_MPI_PX").unwrap().parse().unwrap();
    let py: usize = std::env::var("PERI_PORO_MPI_PY").unwrap().parse().unwrap();
    let pz: usize = std::env::var("PERI_PORO_MPI_PZ").unwrap().parse().unwrap();
    let sc = std::env::var("PERI_PORO_MPI_SC").unwrap();
    let wv = std::env::var("PERI_PORO_MPI_WV").unwrap();
    let out_dir = PathBuf::from(std::env::var("PERI_PORO_MPI_OUTDIR").unwrap());

    let toml = build_mpi_toml(px, py, pz, &sc, &wv);
    let mut app = App::new();
    app.add_resource(Config::from_str(&toml));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);

    let done = Arc::new(Mutex::new(false));
    let done_c = Arc::clone(&done);
    let is_single_rank = px * py * pz == 1;

    app.add_update_system(
        (move |mut atoms: ResMut<Atom>,
               registry: Res<AtomDataRegistry>,
               table: Res<PeriMaterialTable>,
               state_cfg: Res<StateConfig>,
               poro_cfg: Res<PoroConfig>,
               mut domain: ResMut<Domain>,
               comm: Res<CommResource>,
               topo: Res<CommTopology>,
               mut buffers: ResMut<CommBuffers>| {
            let mut flag = done_c.lock().unwrap();
            if *flag {
                return;
            }
            *flag = true;

            let rank = comm.rank();
            let nlocal = atoms.nlocal() as usize;
            let lz0 = domain.size[2];
            let lx = domain.size[0];
            let dx = 0.01;
            let map = tag_index_map(&atoms);
            let single_rank_slices = if is_single_rank {
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                Some((
                    ColumnSlices::from_periodic_column(&atoms, &pd, &domain, 2, 0.05, dx),
                    SlabSlices::from_periodic_slab(&atoms, &pd, &domain, 0.12, dx),
                ))
            } else {
                None
            };

            // ── Phase A: 3-D non-affine displacement + non-uniform pore pressure ──
            {
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("mpi_worker");
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    let y = pd.ref_pos[i][1];
                    let z = pd.ref_pos[i][2];
                    let k_x = 2.0 * std::f64::consts::PI * x / lx;
                    atoms.pos[i][0] = (x + 2.0e-5 * k_x.sin() * (1.0 + 3.0 * y)) as Real;
                    atoms.pos[i][1] = (y + 1.5e-5 * k_x.cos() * (0.5 + 4.0 * z)) as Real;
                    atoms.pos[i][2] = (z + 2.5e-5 * (k_x + 5.0 * y).sin() * (1.0 + 2.0 * z)) as Real;
                    poro.pore_pressure[i] =
                        1.0e5 * (1.0 + 0.4 * k_x.sin() + 0.3 * (y / 0.08) - 0.2 * (z / 0.06));
                }
            }
            sync_mpi_ghosts(&mut atoms, &registry, &topo, &comm, &mut buffers);
            {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let mut st = registry.expect_mut::<PeriStateAtom>("mpi_worker");
                for i in 0..nlocal {
                    st.theta[i] = dilatation_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    );
                }
            }
            sync_mpi_ghosts(&mut atoms, &registry, &topo, &comm, &mut buffers);

            let mut theta_3d = vec![0.0; nlocal];
            let mut szz_lps_3d = vec![0.0; nlocal];
            let mut szz_poro_3d = vec![0.0; nlocal];
            let mut flps_3d = vec![[0.0; 3]; nlocal];
            let mut fporo_3d = vec![[0.0; 3]; nlocal];
            {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let st = registry.expect::<PeriStateAtom>("mpi_worker");
                let poro = registry.expect::<PeriPoroAtom>("mpi_worker");
                let mut fam = Vec::with_capacity(256);
                for i in 0..nlocal {
                    theta_3d[i] = st.theta[i];
                    szz_lps_3d[i] = virial_sigma_zz_on_point(
                        i, &atoms, &pd, &st, None, &bond_store, &table, &state_cfg, &domain, lz0,
                        &map, &mut fam,
                    );
                    szz_poro_3d[i] = virial_sigma_zz_on_point(
                        i,
                        &atoms,
                        &pd,
                        &st,
                        Some((&poro, &poro_cfg)),
                        &bond_store,
                        &table,
                        &state_cfg,
                        &domain,
                        lz0,
                        &map,
                        &mut fam,
                    );
                    flps_3d[i] = state_force_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    );
                    fporo_3d[i] = poro_force_on_point_in_domain(
                        i, &atoms, &pd, &st, &poro, &bond_store, &table, &state_cfg, &poro_cfg,
                        &domain, &map,
                    );
                }
            }

            // ── Phase B: 1-D axial slice displacement u_z(z) for slice evaluator check ──
            {
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                for i in 0..nlocal {
                    let z = pd.ref_pos[i][2];
                    atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                    atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                    atoms.pos[i][2] = (z + 1.0e-4 * z * (0.06 - z) / (0.06 * 0.06)) as Real;
                }
            }
            sync_mpi_ghosts(&mut atoms, &registry, &topo, &comm, &mut buffers);
            {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let mut st = registry.expect_mut::<PeriStateAtom>("mpi_worker");
                for i in 0..nlocal {
                    st.theta[i] = dilatation_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    );
                }
            }
            sync_mpi_ghosts(&mut atoms, &registry, &topo, &comm, &mut buffers);

            let mut flps_1d_z = vec![0.0; nlocal];
            {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let st = registry.expect::<PeriStateAtom>("mpi_worker");
                for (i, out) in flps_1d_z.iter_mut().enumerate().take(nlocal) {
                    *out = state_force_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    )[2];
                }
            }

            // ── Phase C: slab kinematics (u_x(x), eps_zz) for slab evaluator check ──
            let eps_zz = -2.0e-5;
            {
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    let k_x = 2.0 * std::f64::consts::PI * x / lx;
                    atoms.pos[i][0] = (x + 1.5e-5 * k_x.sin()) as Real;
                    atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                    atoms.pos[i][2] = (pd.ref_pos[i][2] * (1.0 + eps_zz)) as Real;
                }
            }
            sync_mpi_ghosts(&mut atoms, &registry, &topo, &comm, &mut buffers);
            {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let mut st = registry.expect_mut::<PeriStateAtom>("mpi_worker");
                for i in 0..nlocal {
                    st.theta[i] = dilatation_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    );
                }
            }
            sync_mpi_ghosts(&mut atoms, &registry, &topo, &comm, &mut buffers);

            let mut flps_slab_x = vec![0.0; nlocal];
            let mut szz_slab_lps = vec![0.0; nlocal];
            {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let st = registry.expect::<PeriStateAtom>("mpi_worker");
                let mut fam = Vec::with_capacity(256);
                for i in 0..nlocal {
                    flps_slab_x[i] = state_force_on_point_in_domain(
                        i, &atoms, &pd, &st, &bond_store, &table, &state_cfg, &domain, &map,
                    )[0];
                    szz_slab_lps[i] = virial_sigma_zz_on_point(
                        i, &atoms, &pd, &st, None, &bond_store, &table, &state_cfg, &domain, lz0,
                        &map, &mut fam,
                    );
                }
            }

            // Write per-rank atom records.
            let csv_path = out_dir.join(format!("rank_{rank}.csv"));
            let file = File::create(&csv_path).expect("create rank csv");
            let mut w = BufWriter::new(file);
            {
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let st = registry.expect::<PeriStateAtom>("mpi_worker");
                for i in 0..nlocal {
                    writeln!(
                        w,
                        "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                        atoms.tag[i],
                        pd.ref_pos[i][0],
                        pd.ref_pos[i][2],
                        theta_3d[i],
                        szz_lps_3d[i],
                        szz_poro_3d[i],
                        flps_3d[i][0],
                        flps_3d[i][1],
                        flps_3d[i][2],
                        fporo_3d[i][0],
                        fporo_3d[i][1],
                        fporo_3d[i][2],
                        flps_1d_z[i],
                        flps_slab_x[i],
                        szz_slab_lps[i],
                        st.surface_dilatation[i],
                        st.surface_directional[i][0],
                        st.surface_directional[i][1],
                        st.surface_directional[i][2],
                    )
                    .unwrap();
                }
            }
            w.flush().unwrap();

            // On 1 rank, also evaluate eval_lps_slice_force and eval_slab_lps_response
            // directly and verify they match the per-atom sums in Phases B and C.
            if let Some((cols, slab)) = single_rank_slices {
                let bond_store = registry.expect::<BondStore>("mpi_worker");
                let pd = registry.expect::<PeriAtom>("mpi_worker");
                let mut st = registry.expect_mut::<PeriStateAtom>("mpi_worker");

                // ColumnSlices along z (periodic in x, non-periodic in y -> !transverse_periodic,
                // with periodic x-ghosts synced via PeriodicGhostMap).
                let ns_z = cols.n_slices();
                let free_mask = vec![true; ns_z];
                let u_z: Vec<f64> = cols
                    .coords()
                    .iter()
                    .map(|&z| 1.0e-4 * z * (0.06 - z) / (0.06 * 0.06))
                    .collect();
                let mut f_col = vec![0.0; ns_z];
                eval_lps_slice_force(
                    &u_z,
                    &free_mask,
                    &cols,
                    &mut atoms,
                    &pd,
                    &mut st,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &domain,
                    &map,
                    &mut f_col,
                );
                let slice_path = out_dir.join("ref_slice_forces.csv");
                let mut sw = BufWriter::new(File::create(&slice_path).unwrap());
                for (&z, &fc) in cols.coords().iter().zip(f_col.iter()).take(ns_z) {
                    writeln!(sw, "{z:.17e},{fc:.17e}").unwrap();
                }
                sw.flush().unwrap();

                // SlabSlices along x (non-periodic in y and z -> !transverse_periodic).
                let ns_x = slab.n_slices();
                let u_x: Vec<f64> = slab
                    .x_coords()
                    .iter()
                    .map(|&x| 1.5e-5 * (2.0 * std::f64::consts::PI * x / lx).sin())
                    .collect();
                let mut fx_slab = vec![0.0; ns_x];
                let mut fam = Vec::with_capacity(256);
                let mean_szz_slab = eval_slab_lps_response(
                    &u_x,
                    eps_zz,
                    &slab,
                    &mut atoms,
                    &pd,
                    &mut st,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &mut domain,
                    &map,
                    &mut fx_slab,
                    &mut fam,
                );
                let slab_path = out_dir.join("ref_slab_response.csv");
                let mut sbw = BufWriter::new(File::create(&slab_path).unwrap());
                writeln!(sbw, "mean_szz,{:.17e}", mean_szz_slab).unwrap();
                for (&x, &fx) in slab.x_coords().iter().zip(fx_slab.iter()).take(ns_x) {
                    writeln!(sbw, "{x:.17e},{fx:.17e}").unwrap();
                }
                sbw.flush().unwrap();
            }
        })
        .after("peri_poro_build_norm"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    assert!(*done.lock().unwrap());
}

fn load_rank_records(dir: &Path, ranks: usize) -> BTreeMap<u32, AtomRecord> {
    let mut map = BTreeMap::new();
    for r in 0..ranks {
        let p = dir.join(format!("rank_{r}.csv"));
        let f = File::open(&p).unwrap_or_else(|e| panic!("open {}: {e}", p.display()));
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            if line.trim().is_empty() {
                continue;
            }
            let c: Vec<&str> = line.split(',').collect();
            assert_eq!(c.len(), 19, "unexpected csv columns: {line}");
            let tag: u32 = c[0].parse().unwrap();
            let rec = AtomRecord {
                x0: c[1].parse().unwrap(),
                z0: c[2].parse().unwrap(),
                theta_3d: c[3].parse().unwrap(),
                szz_lps_3d: c[4].parse().unwrap(),
                szz_poro_3d: c[5].parse().unwrap(),
                flps_3d: [
                    c[6].parse().unwrap(),
                    c[7].parse().unwrap(),
                    c[8].parse().unwrap(),
                ],
                fporo_3d: [
                    c[9].parse().unwrap(),
                    c[10].parse().unwrap(),
                    c[11].parse().unwrap(),
                ],
                flps_1d_z: c[12].parse().unwrap(),
                flps_slab_x: c[13].parse().unwrap(),
                szz_slab_lps: c[14].parse().unwrap(),
                g_dil: c[15].parse().unwrap(),
                c_dir: [
                    c[16].parse().unwrap(),
                    c[17].parse().unwrap(),
                    c[18].parse().unwrap(),
                ],
            };
            assert!(
                map.insert(tag, rec).is_none(),
                "duplicate tag {tag} across ranks"
            );
        }
    }
    map
}

fn find_mpirun() -> String {
    for cand in ["mpirun", "mpiexec"] {
        if Command::new(cand).arg("--version").output().is_ok() {
            return cand.to_string();
        }
    }
    panic!("mpirun or mpiexec must be on PATH to run MPI invariance tests");
}

#[test]
fn fixed_stress_mpi_invariance_1_2_4_ranks() {
    if std::env::var(WORKER_ENV).is_ok() {
        run_worker();
        return;
    }

    let mpirun = find_mpirun();
    let exe = std::env::current_exe().expect("current_exe");
    let base_dir = std::env::temp_dir().join(format!(
        "peri_poro_fixed_stress_mpi_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp dir");

    let decomps = [(1usize, 1usize, 1usize), (2, 1, 1), (2, 2, 1)];
    for (sc, wv) in [("energy", "analytic"), ("directional", "discrete")] {
        let mut datasets: Vec<(usize, BTreeMap<u32, AtomRecord>, PathBuf)> = Vec::new();
        for &(px, py, pz) in &decomps {
            let ranks = px * py * pz;
            let run_dir = base_dir.join(format!("{sc}_{px}x{py}x{pz}"));
            fs::create_dir_all(&run_dir).unwrap();
            let output = Command::new(&mpirun)
                .arg("--oversubscribe")
                .arg("-np")
                .arg(ranks.to_string())
                .arg(&exe)
                .arg("--exact")
                .arg("fixed_stress_mpi_invariance_1_2_4_ranks")
                .arg("--nocapture")
                .env(WORKER_ENV, "1")
                .env("PERI_PORO_MPI_PX", px.to_string())
                .env("PERI_PORO_MPI_PY", py.to_string())
                .env("PERI_PORO_MPI_PZ", pz.to_string())
                .env("PERI_PORO_MPI_SC", sc)
                .env("PERI_PORO_MPI_WV", wv)
                .env("PERI_PORO_MPI_OUTDIR", &run_dir)
                .output()
                .expect("spawn mpirun");
            assert!(
                output.status.success(),
                "mpirun {sc} {px}x{py}x{pz} failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let recs = load_rank_records(&run_dir, ranks);
            datasets.push((ranks, recs, run_dir));
        }

        let (_, ref_map, ref_dir) = &datasets[0];
        assert_eq!(ref_map.len(), 576, "expected 12x8x6 = 576 atoms");

        // Confirm non-trivial surface correction factors are active.
        if sc == "energy" {
            let max_g = ref_map.values().map(|r| r.g_dil).fold(0.0f64, f64::max);
            assert!(
                max_g > 1.1,
                "expected non-trivial surface_dilatation > 1.1 for Energy, got {max_g}"
            );
        } else {
            let max_dev = ref_map
                .values()
                .flat_map(|r| r.c_dir)
                .map(|c| (c - 1.0).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_dev > 0.1,
                "expected non-trivial |surface_directional - 1| > 0.1 for Directional, got {max_dev}"
            );
        }

        // Load 1-rank eval_lps_slice_force and eval_slab_lps_response references.
        let ref_slice_forces: Vec<(f64, f64)> = BufReader::new(
            File::open(ref_dir.join("ref_slice_forces.csv")).unwrap(),
        )
        .lines()
        .map(|l| {
            let l = l.unwrap();
            let mut it = l.split(',');
            (
                it.next().unwrap().parse::<f64>().unwrap(),
                it.next().unwrap().parse::<f64>().unwrap(),
            )
        })
        .collect();

        let slab_lines: Vec<String> = BufReader::new(
            File::open(ref_dir.join("ref_slab_response.csv")).unwrap(),
        )
        .lines()
        .map(|l| l.unwrap())
        .collect();
        let ref_slab_mean_szz: f64 = slab_lines[0].split(',').nth(1).unwrap().parse().unwrap();
        let ref_slab_fx: Vec<(f64, f64)> = slab_lines[1..]
            .iter()
            .map(|l| {
                let mut it = l.split(',');
                (
                    it.next().unwrap().parse::<f64>().unwrap(),
                    it.next().unwrap().parse::<f64>().unwrap(),
                )
            })
            .collect();

        // Compare 2-rank and 4-rank decompositions against 1-rank reference.
        for (ranks, cur_map, _) in &datasets[1..] {
            assert_eq!(
                cur_map.len(),
                ref_map.len(),
                "{sc} {ranks}-rank atom count mismatch"
            );

            let mut max_theta = 0.0f64;
            let mut scale_theta = 0.0f64;
            let mut max_szz_lps = 0.0f64;
            let mut scale_szz_lps = 0.0f64;
            let mut max_szz_poro = 0.0f64;
            let mut scale_szz_poro = 0.0f64;
            let mut max_flps = 0.0f64;
            let mut scale_flps = 0.0f64;
            let mut max_fporo = 0.0f64;
            let mut scale_fporo = 0.0f64;

            for (tag, r_ref) in ref_map {
                let r_cur = cur_map
                    .get(tag)
                    .unwrap_or_else(|| panic!("{sc} {ranks}-rank missing tag {tag}"));
                max_theta = max_theta.max((r_cur.theta_3d - r_ref.theta_3d).abs());
                scale_theta = scale_theta.max(r_ref.theta_3d.abs());
                max_szz_lps = max_szz_lps.max((r_cur.szz_lps_3d - r_ref.szz_lps_3d).abs());
                scale_szz_lps = scale_szz_lps.max(r_ref.szz_lps_3d.abs());
                max_szz_poro = max_szz_poro.max((r_cur.szz_poro_3d - r_ref.szz_poro_3d).abs());
                scale_szz_poro = scale_szz_poro.max(r_ref.szz_poro_3d.abs());
                for k in 0..3 {
                    max_flps = max_flps.max((r_cur.flps_3d[k] - r_ref.flps_3d[k]).abs());
                    scale_flps = scale_flps.max(r_ref.flps_3d[k].abs());
                    max_fporo = max_fporo.max((r_cur.fporo_3d[k] - r_ref.fporo_3d[k]).abs());
                    scale_fporo = scale_fporo.max(r_ref.fporo_3d[k].abs());
                }
            }

            // At strain ~ 1e-4, e = y - r0 has IEEE-754 f64 rounding floor ~ 1e-11
            // under MPI bond-order permutation.
            let tol = 1e-10;
            assert!(
                max_theta / scale_theta.max(1e-30) < tol,
                "{sc} {ranks}-rank theta delta: {} (scale {})",
                max_theta,
                scale_theta
            );
            assert!(
                max_szz_lps / scale_szz_lps.max(1e-30) < tol,
                "{sc} {ranks}-rank virial sigma_zz (LPS) delta: {} (scale {})",
                max_szz_lps,
                scale_szz_lps
            );
            assert!(
                max_szz_poro / scale_szz_poro.max(1e-30) < tol,
                "{sc} {ranks}-rank virial sigma_zz (poro) delta: {} (scale {})",
                max_szz_poro,
                scale_szz_poro
            );
            assert!(
                max_flps / scale_flps.max(1e-30) < tol,
                "{sc} {ranks}-rank LPS force delta: {} (scale {})",
                max_flps,
                scale_flps
            );
            assert!(
                max_fporo / scale_fporo.max(1e-30) < tol,
                "{sc} {ranks}-rank poro force delta: {} (scale {})",
                max_fporo,
                scale_fporo
            );

            // Reconstruct z-slice sums from multi-rank records and compare with 1-rank eval_lps_slice_force.
            for &(z_coord, f_ref) in &ref_slice_forces {
                let f_sum: f64 = cur_map
                    .values()
                    .filter(|r| (r.z0 - z_coord).abs() < 1e-6)
                    .map(|r| r.flps_1d_z)
                    .sum();
                let rel = (f_sum - f_ref).abs() / f_ref.abs().max(1.0);
                assert!(
                    rel < tol,
                    "{sc} {ranks}-rank slice z={z_coord} force mismatch: got {f_sum}, ref {f_ref}"
                );
            }

            // Reconstruct x-slice sums and mean virial sigma_zz from multi-rank records and compare
            // with 1-rank eval_slab_lps_response.
            for &(x_coord, fx_ref) in &ref_slab_fx {
                let fx_sum: f64 = cur_map
                    .values()
                    .filter(|r| (r.x0 - x_coord).abs() < 1e-6)
                    .map(|r| r.flps_slab_x)
                    .sum();
                let rel = (fx_sum - fx_ref).abs() / fx_ref.abs().max(1.0);
                assert!(
                    rel < tol,
                    "{sc} {ranks}-rank slab x={x_coord} force mismatch: got {fx_sum}, ref {fx_ref}"
                );
            }
            let mean_szz: f64 = cur_map.values().map(|r| r.szz_slab_lps).sum::<f64>()
                / (cur_map.len() as f64);
            let rel_szz = (mean_szz - ref_slab_mean_szz).abs() / ref_slab_mean_szz.abs().max(1.0);
            assert!(
                rel_szz < tol,
                "{sc} {ranks}-rank slab mean sigma_zz mismatch: got {mean_szz}, ref {ref_slab_mean_szz}"
            );
        }
    }

    let _ = fs::remove_dir_all(&base_dir);
}
