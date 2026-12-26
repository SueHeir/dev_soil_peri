//! 1:1 ceramic water-quench thermal-shock fracture benchmark.
//!
//! Replicates the dense Al2O3 (alumina) ceramic water-quenching experiments of
//! Shao et al. (2011) *J. Am. Ceram. Soc.* 94(9), 2804-2807 and Jiang et al.
//! (2012) *Acta Mater.* 60(11), 4540-4550 (and compares hierarchical crack
//! coarsening against Bahr et al. 2010 *JMPS* 58, 1411-1429 and Bourdin et al.
//! 2014 *Phys. Rev. Lett.* 112, 014301).
//!
//! Uses `ThermoMechDefaultPlugins` (`PeriThermalPlugin`, `PeriThermoMechPlugin`,
//! and `PeriStatePlugin`) with `SyncTimestepPlugin` and `ViscousDampingPlugin`
//! on a 3-D plane-strain half-slab representing a symmetrically water-quenched
//! ceramic plate of full height `2H = 9.8 mm` (`H = 4.9 mm`):
//! - Bottom face `y = 0`: convective water-quench boundary (`ConvectiveLayer`,
//!   Newton cooling `q = h (T_bath - T)`), mechanically traction-free.
//! - Top face `y = H`: thermally insulated symmetry midplane with mechanical
//!   roller constraint (`u_y = 0`, free in `x`).
//! - Left/right ends `x = 0, L_x`: thermally insulated and mechanically
//!   traction-free so global axial force balance `int_0^H sigma_xx dy = 0`
//!   holds (cold surface in tension, hot interior core in compression, causing
//!   natural crack arrest at finite depth `a_max < H`).
//! - Through-thickness `z`: periodic plane strain (`u_z = 0`).
//! - Small deterministic zero-mean seeded micro-heterogeneity in `eigenstrain`
//!   (`z`-uniform, amplitude `eta * s_0`) breaks exact discrete translational
//!   symmetry so cracks nucleate spontaneously without pre-cut notches.
//!
//! ```bash
//! cargo run --release --example pd_ceramic_water_quench --no-default-features \
//!     --features precision-double -- examples/pd_ceramic_water_quench/config.toml
//! ```

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use serde::Deserialize;
use soil_peri_core::prelude::*;
use soil_peri_core::soil_peri_thermal::{
    compute_min_stable_dt, state_thermo_virial_stress_on_point_in_domain, PeriThermalAtom,
    ThermalConfig, ThermalTagIndex,
};

#[derive(Deserialize, Clone, Debug)]
struct CeramicQuenchConfig {
    /// Slab length along x [m].
    #[serde(default = "default_slab_x")]
    slab_x: f64,
    /// Slab half-height H along y [m] (full symmetric specimen height = 2H = 9.8 mm).
    #[serde(default = "default_slab_y")]
    slab_y: f64,
    /// Slab periodic plane-strain thickness along z [m].
    #[serde(default = "default_slab_z")]
    slab_z: f64,
    /// Lattice spacing dx [m].
    #[serde(default = "default_dx")]
    dx: f64,
    /// Reference fracture energy G_0 [J/m^2] for discrete Griffith check.
    #[serde(default = "default_g0")]
    fracture_energy: f64,
    /// Damage threshold defining a cracked point.
    #[serde(default = "default_crack_damage")]
    crack_damage: f64,
    /// Mass-proportional viscous damping coefficient gamma [1/s].
    #[serde(default = "default_damping")]
    damping: f64,
    /// Seeded zero-mean z-uniform eigenstrain micro-heterogeneity amplitude as a
    /// fraction of s_0 (0.0 disables perturbation).
    #[serde(default = "default_noise_frac")]
    eigenstrain_noise_frac: f64,
    /// Deterministic PRNG seed for micro-heterogeneity.
    #[serde(default = "default_noise_seed")]
    noise_seed: u64,
    /// Diagnostic print cadence [steps].
    #[serde(default = "default_thermo")]
    thermo: usize,
    /// Simulation time [s] at which to dump mid-length T(y) and sigma_xx(y) profile.
    #[serde(default = "default_profile_time")]
    profile_time: f64,
    /// Optional path to write 1-D vertical profile CSV (y, T_mean, sigma_xx_mean, count).
    #[serde(default)]
    profile_csv: String,
    /// Optional path to write final mid-thickness (x, y, temperature, damage) CSV.
    #[serde(default)]
    field_csv: String,
    /// Wall-clock cap [s] (0 = unlimited).
    #[serde(default)]
    max_secs: f64,
}

fn default_slab_x() -> f64 {
    0.0245
}
fn default_slab_y() -> f64 {
    0.0049
}
fn default_slab_z() -> f64 {
    0.001715
}
fn default_dx() -> f64 {
    0.000245
}
fn default_g0() -> f64 {
    42.47
}
fn default_crack_damage() -> f64 {
    0.35
}
fn default_damping() -> f64 {
    2.5e5
}
fn default_noise_frac() -> f64 {
    0.05
}
fn default_noise_seed() -> u64 {
    20120520
}
fn default_thermo() -> usize {
    100
}
fn default_profile_time() -> f64 {
    5.0e-6
}

impl Default for CeramicQuenchConfig {
    fn default() -> Self {
        Self {
            slab_x: default_slab_x(),
            slab_y: default_slab_y(),
            slab_z: default_slab_z(),
            dx: default_dx(),
            fracture_energy: default_g0(),
            crack_damage: default_crack_damage(),
            damping: default_damping(),
            eigenstrain_noise_frac: default_noise_frac(),
            noise_seed: default_noise_seed(),
            thermo: default_thermo(),
            profile_time: default_profile_time(),
            profile_csv: String::new(),
            field_csv: String::new(),
            max_secs: 0.0,
        }
    }
}

struct RunTracker {
    init_checks_done: bool,
    profile_dumped: bool,
    dumped: bool,
    start_time: Instant,
    stop_reason: &'static str,
}

impl Default for RunTracker {
    fn default() -> Self {
        Self {
            init_checks_done: false,
            profile_dumped: false,
            dumped: false,
            start_time: Instant::now(),
            stop_reason: "steps_completed",
        }
    }
}

/// Deterministic splitmix64 hash mapping `(seed, ix, iy)` to `[-1.0, +1.0]`.
#[inline]
fn seeded_unit_noise(seed: u64, ix: i64, iy: i64) -> f64 {
    let mut z = seed
        .wrapping_add((ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map top 53 bits uniformly to [-1.0, 1.0].
    let u01 = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u01 - 1.0
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermoMechDefaultPlugins)
        .add_plugins(SyncTimestepPlugin);

    let cq_cfg = Config::load::<CeramicQuenchConfig>(&mut app, "ceramic_quench");
    app.add_plugins(ViscousDampingPlugin::from_gamma(cq_cfg.damping));
    app.add_resource(RunTracker::default());

    app.add_setup_system(
        init_micro_heterogeneity.after("peri_thermal_init"),
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        initial_griffith_and_stability_check
            .after("peri_state_ref_ghost_sync")
            .after("peri_thermal_build_families")
            .label("cq_init_checks"),
        ParticleSimScheduleSet::Neighbor,
    );

    app.add_update_system(
        enforce_bc_post_force.label("cq_bc_force"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        enforce_bc_post_integrate.label("cq_bc_integrate"),
        ParticleSimScheduleSet::FinalIntegration,
    );

    app.add_update_system(
        dump_profile.label("cq_profile"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.add_update_system(
        report.after("cq_profile"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Applies deterministic, z-uniform, zero-mean spatial micro-heterogeneity to
/// `PeriThermalAtom::eigenstrain` so surface cracks nucleate spontaneously
/// without pre-cut notches.
fn init_micro_heterogeneity(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cq_cfg: Res<CeramicQuenchConfig>,
    comm: Res<CommResource>,
) {
    if cq_cfg.eigenstrain_noise_frac <= 0.0 || table.materials.is_empty() {
        return;
    }
    let s0 = table.materials[0].critical_stretch;
    if !s0.is_finite() || s0 <= 0.0 {
        return;
    }
    let amp = cq_cfg.eigenstrain_noise_frac * s0;
    let dx = cq_cfg.dx;
    let pd = registry.expect::<PeriAtom>("init_micro_heterogeneity");
    let mut th = registry.expect_mut::<PeriThermalAtom>("init_micro_heterogeneity");
    let nlocal = atoms.nlocal() as usize;

    let mut sum = 0.0f64;
    for i in 0..nlocal {
        let ix = (pd.ref_pos[i][0] / dx).floor() as i64;
        let iy = (pd.ref_pos[i][1] / dx).floor() as i64;
        let val = amp * seeded_unit_noise(cq_cfg.noise_seed, ix, iy);
        th.eigenstrain[i] += val;
        sum += val;
    }
    let g_sum = comm.all_reduce_sum_f64(sum);
    let g_n = comm.all_reduce_sum_f64(nlocal as f64);
    let mean = if g_n > 0.0 { g_sum / g_n } else { 0.0 };
    for eps in th.eigenstrain.iter_mut().take(nlocal) {
        *eps -= mean;
    }
    if comm.rank() == 0 {
        println!(
            "MICRO_HETEROGENEITY amp={amp:.6e} frac={:.4} seed={}",
            cq_cfg.eigenstrain_noise_frac, cq_cfg.noise_seed
        );
    }
}

/// Evaluates discrete 3-D LPS Griffith fracture energy across an interior
/// vertical crack plane `x = slab_x / 2` and explicit thermal stability bound
/// (including `ConvectiveLayer` sink terms).
#[allow(clippy::too_many_arguments)]
fn initial_griffith_and_stability_check(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    cq_cfg: Res<CeramicQuenchConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.init_checks_done {
        return;
    }
    let st = registry.expect::<PeriStateAtom>("initial_griffith_and_stability_check");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
        return;
    }
    tracker.init_checks_done = true;

    let bond_store = registry.expect::<BondStore>("initial_griffith_and_stability_check");
    let pd = registry.expect::<PeriAtom>("initial_griffith_and_stability_check");
    let th = registry.expect::<PeriThermalAtom>("initial_griffith_and_stability_check");
    let map = tag_index_map(&atoms);
    let th_map = ThermalTagIndex::build(&atoms);

    let delta = table.horizon;
    let x_mid = 0.5 * cq_cfg.slab_x;
    let mat = &table.materials[0];
    let s0 = mat.critical_stretch;
    let k_mod = mat.bulk_modulus;

    let y0 = delta;
    let y1 = (cq_cfg.slab_y - delta).max(y0 + cq_cfg.dx);
    let area = (y1 - y0) * cq_cfg.slab_z;

    let mut energy = 0.0f64;
    if s0.is_finite() && area > 0.0 {
        for i in 0..nlocal {
            let xi = pd.ref_pos[i];
            if xi[0] >= x_mid || xi[1] < y0 || xi[1] > y1 {
                continue;
            }
            let mi = st.weighted_volume[i];
            if mi <= 0.0 {
                continue;
            }
            let vi = pd.volume[i];
            let gi = st.surface_dilatation[i];
            for b in &bond_store.bonds[i] {
                if b.bond_type != BOND_INTACT {
                    continue;
                }
                let Some(j) = map.get(b.partner_tag) else {
                    continue;
                };
                if pd.ref_pos[j][0] <= x_mid {
                    continue;
                }
                let mj = st.weighted_volume[j];
                if mj <= 0.0 {
                    continue;
                }
                let vj = pd.volume[j];
                let w_j = state_cfg
                    .partial_volume
                    .fraction_for_volume(b.r0, delta, vj, state_cfg.dim);
                if w_j <= 0.0 {
                    continue;
                }
                let om = state_cfg.influence.omega(b.r0, delta);
                let g_dil = 0.5 * (gi + st.surface_dilatation[j]);
                let coeff = 9.0 * k_mod * (1.0 / mi + 1.0 / mj) * g_dil * om * b.r0 * b.r0;
                energy += 0.5 * coeff * s0 * s0 * vi * w_j * vj;
            }
        }
    }

    let total_energy = comm.all_reduce_sum_f64(energy);
    let g0_measured = if area > 0.0 { total_energy / area } else { 0.0 };
    let g0_analytic = if s0.is_finite() {
        lps_fracture_energy(s0, k_mod, delta, state_cfg.influence)
    } else {
        0.0
    };

    let dt_th_local =
        compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &thermal_cfg, &domain, &th_map);
    let dt_th_max = comm.all_reduce_min_f64(dt_th_local);
    let dt_run = run_config.current_stage(0).dt;
    let dt_ratio = if dt_th_max.is_finite() && dt_th_max > 0.0 {
        dt_run / dt_th_max
    } else {
        0.0
    };

    if comm.rank() == 0 {
        println!(
            "GRIFFITH_CHECK s0={s0:.6e} delta={delta:.6} K={k_mod:.6e} nu={:.4} \
             G0_target={:.6} G0_analytic={g0_analytic:.6} G0_measured={g0_measured:.6} \
             rel_err={:.6}",
            mat.poisson_ratio,
            cq_cfg.fracture_energy,
            if cq_cfg.fracture_energy > 0.0 && s0.is_finite() {
                (g0_measured - cq_cfg.fracture_energy) / cq_cfg.fracture_energy
            } else {
                0.0
            }
        );
        println!(
            "THERMAL_STABILITY dt={dt_run:.6e} dt_th_max={dt_th_max:.6e} ratio={dt_ratio:.4}"
        );
    }
}

/// Zeros constrained force components:
/// - plane strain in z (`F_z = 0`),
/// - top midplane roller symmetry (`y >= slab_y - 1.05*dx`: `F_y = 0`),
/// - single center-top column x-pin (`F_x = 0`) to prevent rigid-body x-drift.
fn enforce_bc_post_force(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cq_cfg: Res<CeramicQuenchConfig>,
) {
    let pd = registry.expect::<PeriAtom>("enforce_bc_post_force");
    let nlocal = atoms.nlocal() as usize;
    let y_top = cq_cfg.slab_y - 1.05 * cq_cfg.dx;
    let x_mid = 0.5 * cq_cfg.slab_x;
    let x_tol = 0.6 * cq_cfg.dx;
    for i in 0..nlocal {
        atoms.force[i][2] = 0.0;
        let r0 = pd.ref_pos[i];
        if r0[1] >= y_top {
            atoms.force[i][1] = 0.0;
            if (r0[0] - x_mid).abs() <= x_tol {
                atoms.force[i][0] = 0.0;
            }
        }
    }
}

/// Enforces kinematic plane-strain, top-midplane roller symmetry, and center
/// rigid-body x-pin after integration.
fn enforce_bc_post_integrate(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cq_cfg: Res<CeramicQuenchConfig>,
) {
    let pd = registry.expect::<PeriAtom>("enforce_bc_post_integrate");
    let nlocal = atoms.nlocal() as usize;
    let y_top = cq_cfg.slab_y - 1.05 * cq_cfg.dx;
    let x_mid = 0.5 * cq_cfg.slab_x;
    let x_tol = 0.6 * cq_cfg.dx;
    for i in 0..nlocal {
        let r0 = pd.ref_pos[i];
        atoms.vel[i][2] = 0.0;
        atoms.pos[i][2] = r0[2];
        if r0[1] >= y_top {
            atoms.vel[i][1] = 0.0;
            atoms.pos[i][1] = r0[1];
            if (r0[0] - x_mid).abs() <= x_tol {
                atoms.vel[i][0] = 0.0;
                atoms.pos[i][0] = r0[0];
            }
        }
    }
}

/// Dumps the central-strip 1-D vertical profile `T(y)` and virial `sigma_xx(y)`
/// once simulation time reaches `cq_cfg.profile_time`.
#[allow(clippy::too_many_arguments)]
fn dump_profile(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    cq_cfg: Res<CeramicQuenchConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.profile_dumped || cq_cfg.profile_csv.is_empty() || cq_cfg.profile_time <= 0.0 {
        return;
    }
    let step = run_state.total_cycle;
    let time = step as f64 * atoms.dt;
    if time < cq_cfg.profile_time {
        return;
    }
    tracker.profile_dumped = true;
    if comm.rank() != 0 {
        return;
    }

    let pd = registry.expect::<PeriAtom>("dump_profile");
    let st = registry.expect::<PeriStateAtom>("dump_profile");
    let th = registry.expect::<PeriThermalAtom>("dump_profile");
    let bond_store = registry.expect::<BondStore>("dump_profile");
    let map = tag_index_map(&atoms);
    let nlocal = atoms.nlocal() as usize;

    let x_lo = 0.25 * cq_cfg.slab_x;
    let x_hi = 0.75 * cq_cfg.slab_x;
    let mut bins: BTreeMap<i64, (f64, f64, f64, usize)> = BTreeMap::new();
    for i in 0..nlocal {
        let r = pd.ref_pos[i];
        if r[0] < x_lo || r[0] > x_hi {
            continue;
        }
        let key = (r[1] / cq_cfg.dx).floor() as i64;
        let sigma = state_thermo_virial_stress_on_point_in_domain(
            i,
            &atoms,
            &pd,
            &st,
            &th,
            &bond_store,
            &table,
            &state_cfg,
            &thermal_cfg,
            &domain,
            &map,
        );
        let entry = bins.entry(key).or_insert((0.0, 0.0, 0.0, 0));
        entry.0 += r[1];
        entry.1 += th.temperature[i];
        entry.2 += sigma[0]; // sigma_xx
        entry.3 += 1;
    }

    let path = Path::new(&cq_cfg.profile_csv);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = File::create(path) {
        let _ = writeln!(f, "# time={time:.8e}");
        let _ = writeln!(f, "y,T_mean,sigma_xx_mean,count");
        for (_k, (sy, st_sum, ss_sum, cnt)) in bins {
            if cnt > 0 {
                let c = cnt as f64;
                let _ = writeln!(
                    f,
                    "{:.6},{:.6},{:.6e},{cnt}",
                    sy / c,
                    st_sum / c,
                    ss_sum / c
                );
            }
        }
    }
    println!(
        "PROFILE_DUMP step={step} time={time:.6e} path={}",
        cq_cfg.profile_csv
    );
}

/// Prints coupled thermal/crack diagnostics and writes the final mid-thickness
/// `(x, y, temperature, damage)` field CSV.
fn report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    cq_cfg: Res<CeramicQuenchConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let step = run_state.total_cycle;
    let steps_total = run_config.current_stage(0).steps as usize;
    let dt = run_config.current_stage(0).dt;
    let time = step as f64 * dt;
    let thermo = cq_cfg.thermo.max(1);
    let elapsed = tracker.start_time.elapsed().as_secs_f64();
    let hit_wall = cq_cfg.max_secs > 0.0 && elapsed >= cq_cfg.max_secs;
    let is_last = step + 1 >= steps_total || hit_wall;

    if !step.is_multiple_of(thermo) && !is_last {
        return;
    }

    let pd = registry.expect::<PeriAtom>("report");
    let th = registry.expect::<PeriThermalAtom>("report");
    let nlocal = atoms.nlocal() as usize;
    let dx = cq_cfg.dx;

    let mut n_damaged = 0.0f64;
    let mut sum_damage = 0.0f64;
    let mut max_damage = 0.0f64;
    let mut max_depth = 0.0f64;
    let mut ke = 0.0f64;
    let mut t_surf_sum = 0.0f64;
    let mut t_surf_cnt = 0.0f64;
    let mut t_top_sum = 0.0f64;
    let mut t_top_cnt = 0.0f64;

    for i in 0..nlocal {
        let v = atoms.vel[i];
        ke += 0.5 * atoms.mass[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        let d = pd.damage[i];
        sum_damage += d;
        if d > max_damage {
            max_damage = d;
        }
        let y0 = pd.ref_pos[i][1];
        if d >= cq_cfg.crack_damage {
            n_damaged += 1.0;
            if y0 > max_depth {
                max_depth = y0;
            }
        }
        let ti = th.temperature[i];
        if y0 <= 1.05 * dx {
            t_surf_sum += ti;
            t_surf_cnt += 1.0;
        }
        if y0 >= cq_cfg.slab_y - 1.05 * dx {
            t_top_sum += ti;
            t_top_cnt += 1.0;
        }
    }

    let ke = comm.all_reduce_sum_f64(ke);
    let sum_damage = comm.all_reduce_sum_f64(sum_damage);
    let max_damage = -comm.all_reduce_min_f64(-max_damage);
    let max_depth = -comm.all_reduce_min_f64(-max_depth);
    let n_damaged = comm.all_reduce_sum_f64(n_damaged);
    let t_surf_sum = comm.all_reduce_sum_f64(t_surf_sum);
    let t_surf_cnt = comm.all_reduce_sum_f64(t_surf_cnt);
    let t_top_sum = comm.all_reduce_sum_f64(t_top_sum);
    let t_top_cnt = comm.all_reduce_sum_f64(t_top_cnt);
    let t_surf = if t_surf_cnt > 0.0 {
        t_surf_sum / t_surf_cnt
    } else {
        0.0
    };
    let t_top = if t_top_cnt > 0.0 {
        t_top_sum / t_top_cnt
    } else {
        0.0
    };

    if comm.rank() == 0 {
        println!(
            "QUENCHROW step={step} time={time:.6e} n_damaged={n_damaged:.0} \
             max_depth={max_depth:.6} max_damage={max_damage:.4} \
             sum_damage={sum_damage:.3} t_surf={t_surf:.3} t_top={t_top:.3} ke={ke:.6e}"
        );
    }

    if is_last && !tracker.dumped {
        tracker.dumped = true;
        if hit_wall {
            tracker.stop_reason = "wall_clock_cap";
        }
        if !cq_cfg.field_csv.is_empty() && comm.rank() == 0 {
            let path = Path::new(&cq_cfg.field_csv);
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut f) = File::create(path) {
                let _ = writeln!(f, "x,y,temperature,damage");
                let z_mid = 0.5 * cq_cfg.slab_z;
                for i in 0..nlocal {
                    let r = pd.ref_pos[i];
                    if (r[2] - z_mid).abs() < 0.6 * dx {
                        let _ = writeln!(
                            f,
                            "{:.6},{:.6},{:.4},{:.6}",
                            r[0], r[1], th.temperature[i], pd.damage[i]
                        );
                    }
                }
            }
        }
        if comm.rank() == 0 {
            println!(
                "SUMMARY stop_reason={} steps_run={} wall_secs={:.2} \
                 n_damaged={n_damaged:.0} max_depth={max_depth:.6} \
                 max_damage={max_damage:.4} sum_damage={sum_damage:.3} \
                 t_surf={t_surf:.3} t_top={t_top:.3}",
                tracker.stop_reason,
                step + 1,
                elapsed,
            );
        }
        if hit_wall {
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
    }
}
