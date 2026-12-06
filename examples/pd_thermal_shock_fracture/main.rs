//! Coupled transient thermal-shock fracture of an edge-cracked plane-strain slab.
//!
//! Combines `PeriThermalPlugin`, `PeriThermoMechPlugin`, and `PeriStatePlugin`
//! (via `ThermoMechDefaultPlugins` + `SyncTimestepPlugin`) on a 3-D brittle
//! elastic slab periodic in `y` and `z` (plane strain, no bending) and
//! traction-free at `x = 0` and `x = W`:
//!   - At `t = 0`, the slab is stress-free at uniform temperature `T_0` with a
//!     horizontal surface pre-flaw (`y = H / 2`, `0 <= x <= a_0`).
//!   - The face `x = 0` is quenched to `T_s = T_0 - dT` via `PeriThermalPlugin`'s
//!     `FixedLayer` Dirichlet boundary (`surface_correction = true`, `dim = 3`),
//!     while `x = W` is thermally insulated.
//!   - Conductive cooling diffuses inward and builds constrained tensile stress
//!     `sigma_yy(x, t) = E * alpha * (T_0 - T(x, t)) / (1 - nu)` across the flaw.
//!   - When the Mode-I stress intensity factor `K_I(a_0, t)` reaches
//!     `K_Ic = sqrt(E' * G_0)`, bonds at the flaw tip exceed `s_mech > s_0` and
//!     the crack initiates and propagates along `y = H / 2`.
//!
//! References:
//! - Carslaw & Jaeger, Conduction of Heat in Solids, 2nd ed. (1959), Sec. 3.4
//! - Bueckner, Z. Angew. Math. Mech. 50 (1970) 529-546
//! - Bahr, Fischer & Weiss, J. Mater. Sci. 21 (1986) 2716-2720
//! - Tada, Paris & Irwin, The Stress Analysis of Cracks Handbook, 3rd ed. (2000)
//! - Silling, Epton, Weckner, Xu & Askari, J. Elasticity 88 (2007) 151-184
//! - Bobaru & Duangpanya, Int. J. Heat Mass Transf. 53 (2010) 4047-4059
//! - Oterkus, Madenci & Agwai, J. Mech. Phys. Solids 64 (2014) 1-23
//!
//! ```bash
//! cargo run --release --example pd_thermal_shock_fracture --no-default-features \
//!     --features precision-double -- examples/pd_thermal_shock_fracture/config.toml
//! ```

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use peri_core::peri_thermal::{
    compute_min_stable_dt, state_thermo_virial_stress_on_point_in_domain, PeriThermalAtom,
    ThermalConfig, ThermalTagIndex,
};
use peri_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct ThermalShockConfig {
    /// Slab width along heat-conduction / crack-propagation axis x [m].
    #[serde(default = "default_slab_x")]
    slab_x: f64,
    /// Slab periodic height along y [m].
    #[serde(default = "default_slab_y")]
    slab_y: f64,
    /// Slab periodic thickness along z [m].
    #[serde(default = "default_slab_z")]
    slab_z: f64,
    /// Lattice spacing dx [m].
    #[serde(default = "default_dx")]
    dx: f64,
    /// Surface edge flaw depth a_0 along x at y = slab_y / 2 [m].
    #[serde(default = "default_notch_len")]
    notch_len: f64,
    /// Reference fracture energy G_0 [J/m^2] for discrete Griffith verification.
    #[serde(default = "default_g0")]
    fracture_energy: f64,
    /// Damage threshold defining a cracked point.
    #[serde(default = "default_crack_damage")]
    crack_damage: f64,
    /// Mass-proportional viscous damping coefficient gamma [1/s] (f -= gamma * m * v).
    #[serde(default = "default_damping")]
    damping: f64,
    /// Diagnostic print cadence [steps].
    #[serde(default = "default_thermo")]
    thermo: usize,
    /// Time [s] at which to dump pre-onset far-from-flaw T(x) and sigma_yy(x) profile.
    #[serde(default = "default_profile_time")]
    profile_time: f64,
    /// Optional path to write pre-onset 1-D profile CSV (x, T_mean, sigma_yy_mean).
    #[serde(default)]
    profile_csv: String,
    /// Optional path to write mid-thickness final temperature + damage field CSV.
    #[serde(default)]
    field_csv: String,
    /// Wall-clock cap [s] (0 = unlimited).
    #[serde(default)]
    max_secs: f64,
}

fn default_slab_x() -> f64 {
    0.036
}
fn default_slab_y() -> f64 {
    0.036
}
fn default_slab_z() -> f64 {
    0.009
}
fn default_dx() -> f64 {
    0.001
}
fn default_notch_len() -> f64 {
    0.012
}
fn default_g0() -> f64 {
    135.0
}
fn default_crack_damage() -> f64 {
    0.35
}
fn default_damping() -> f64 {
    3.0e4
}
fn default_thermo() -> usize {
    50
}
fn default_profile_time() -> f64 {
    1.0e-5
}

impl Default for ThermalShockConfig {
    fn default() -> Self {
        Self {
            slab_x: default_slab_x(),
            slab_y: default_slab_y(),
            slab_z: default_slab_z(),
            dx: default_dx(),
            notch_len: default_notch_len(),
            fracture_energy: default_g0(),
            crack_damage: default_crack_damage(),
            damping: default_damping(),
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
    notch_done: bool,
    profile_dumped: bool,
    onset_recorded: bool,
    onset_step: usize,
    onset_time: f64,
    dumped: bool,
    start_time: Instant,
    stop_reason: &'static str,
}

impl Default for RunTracker {
    fn default() -> Self {
        Self {
            init_checks_done: false,
            notch_done: false,
            profile_dumped: false,
            onset_recorded: false,
            onset_step: 0,
            onset_time: -1.0,
            dumped: false,
            start_time: Instant::now(),
            stop_reason: "steps_completed",
        }
    }
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermoMechDefaultPlugins)
        .add_plugins(SyncTimestepPlugin);

    Config::load::<ThermalShockConfig>(&mut app, "thermal_shock");
    app.add_resource(RunTracker::default());

    app.add_update_system(
        initial_griffith_and_stability_check
            .after("peri_state_ref_ghost_sync")
            .after("peri_thermal_build_families")
            .label("ts_init_checks"),
        ParticleSimScheduleSet::Neighbor,
    );
    app.add_update_system(
        introduce_surface_flaw
            .after("ts_init_checks")
            .label("ts_notch"),
        ParticleSimScheduleSet::Neighbor,
    );

    app.add_update_system(apply_viscous_damping, ParticleSimScheduleSet::PostForce);
    app.add_update_system(
        dump_preonset_profile.label("ts_profile"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.add_update_system(
        report.after("ts_profile"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Evaluates the discrete 3-D LPS Griffith fracture energy and explicit thermal
/// stability limit on the intact reference family before carving the surface flaw.
#[allow(clippy::too_many_arguments)]
fn initial_griffith_and_stability_check(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    ts_cfg: Res<ThermalShockConfig>,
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
    let y_mid = 0.5 * ts_cfg.slab_y;
    let mat = &table.materials[0];
    let s0 = mat.critical_stretch;
    let k_mod = mat.bulk_modulus;

    // Interior sampling patch on y = y_mid, >= delta away from x-faces.
    let x0 = (ts_cfg.notch_len + delta).max(delta);
    let x1 = (ts_cfg.slab_x - delta).max(x0 + ts_cfg.dx);
    let area = (x1 - x0) * ts_cfg.slab_z;

    let mut energy = 0.0f64;
    if s0.is_finite() && area > 0.0 {
        for i in 0..nlocal {
            let xi = pd.ref_pos[i];
            if xi[1] >= y_mid || xi[0] < x0 || xi[0] > x1 {
                continue;
            }
            let m_i = st.weighted_volume[i];
            if m_i <= 0.0 {
                continue;
            }
            let vi = pd.volume[i];
            for bond in &bond_store.bonds[i] {
                if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
                    continue;
                }
                let Some(j) = map.get(bond.partner_tag) else {
                    continue;
                };
                let xj = pd.ref_pos[j];
                // Skip wrapped periodic-y bonds.
                if (xj[1] - xi[1]).abs() > 0.5 * ts_cfg.slab_y {
                    continue;
                }
                if xj[1] <= y_mid {
                    continue;
                }
                let m_j = st.weighted_volume[j];
                if m_j <= 0.0 {
                    continue;
                }
                let vj = pd.volume[j];
                let frac = state_cfg
                    .partial_volume
                    .fraction(bond.r0, delta, cell_spacing(vj));
                if frac <= 0.0 {
                    continue;
                }
                let w = state_cfg.influence.omega(bond.r0, delta);
                let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
                let pair_k = 0.5 * (9.0 * k_mod / m_i + 9.0 * k_mod / m_j) * g_dil;
                energy += pair_k * w * bond.r0 * bond.r0 * s0 * s0 * vi * frac * vj;
            }
        }
    }

    let g0_measured = if area > 0.0 {
        comm.all_reduce_sum_f64(energy) / area
    } else {
        0.0
    };
    let g0_analytic = if s0.is_finite() {
        lps_fracture_energy(s0, k_mod, delta, state_cfg.influence)
    } else {
        0.0
    };
    let g0_target = ts_cfg.fracture_energy;
    let rel_err = if g0_analytic > 0.0 {
        (g0_measured - g0_analytic).abs() / g0_analytic
    } else {
        0.0
    };

    let dt = thermal_cfg.active_dt(&atoms, &run_config);
    let dt_th_max = compute_min_stable_dt(
        &atoms,
        &pd,
        &th,
        &bond_store,
        &table,
        &thermal_cfg,
        &domain,
        &th_map,
    );
    let dt_th_max = comm.all_reduce_min_f64(dt_th_max);
    let ratio = if dt_th_max.is_finite() && dt_th_max > 0.0 {
        dt / dt_th_max
    } else {
        0.0
    };

    if comm.rank() == 0 {
        println!(
            "GRIFFITH s0={s0:.8e} K={k_mod:.6e} nu={:.4} delta={delta:.6e} \
             G0_target={g0_target:.6} G0_analytic={g0_analytic:.6} \
             G0_measured={g0_measured:.6} rel_err={rel_err:.6}",
            mat.poisson_ratio
        );
        println!(
            "THERMAL_STABILITY dt={dt:.6e} dt_th_max={dt_th_max:.6e} ratio={ratio:.6}"
        );
    }
}

/// Carves the straight surface edge flaw along `y = slab_y / 2` for `x <= notch_len`,
/// skipping periodic-y wrapped bonds, then refreshes damage and weighted volume.
fn introduce_surface_flaw(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    ts_cfg: Res<ThermalShockConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.notch_done || !tracker.init_checks_done {
        return;
    }
    tracker.notch_done = true;

    if ts_cfg.notch_len <= 0.0 {
        return;
    }

    let mut bond_store = registry.expect_mut::<BondStore>("introduce_surface_flaw");
    let mut pd = registry.expect_mut::<PeriAtom>("introduce_surface_flaw");
    let mut st = registry.expect_mut::<PeriStateAtom>("introduce_surface_flaw");
    let nlocal = atoms.nlocal() as usize;
    let map = tag_index_map(&atoms);
    let y_mid = 0.5 * ts_cfg.slab_y;

    let mut nbroken_total = 0u64;
    for i in 0..nlocal {
        let xi = pd.ref_pos[i];
        for bond in bond_store.bonds[i].iter_mut() {
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let xj = pd.ref_pos[j];
            // Never sever bonds wrapped across the periodic y-boundary.
            if (xj[1] - xi[1]).abs() > 0.5 * ts_cfg.slab_y {
                continue;
            }
            if (xi[1] - y_mid) * (xj[1] - y_mid) >= 0.0 {
                continue;
            }
            let t = (y_mid - xi[1]) / (xj[1] - xi[1]);
            let x_cross = xi[0] + t * (xj[0] - xi[0]);
            if x_cross <= ts_cfg.notch_len && bond.bond_type != BOND_BROKEN {
                bond.bond_type = BOND_BROKEN;
                nbroken_total += 1;
            }
        }
    }

    refresh_state_damage_and_weighted_volume_in_domain(
        &atoms,
        &mut pd,
        &mut st,
        &bond_store,
        &table,
        &state_cfg,
        &domain,
        &map,
    );

    let total = comm.all_reduce_sum_f64(nbroken_total as f64) as u64;
    if comm.rank() == 0 {
        println!(
            "NOTCH severed={total} y_mid={y_mid:.6} notch_len={:.6}",
            ts_cfg.notch_len
        );
    }
}

/// Applies light mass-proportional viscous damping `F_i -= gamma * m_i * v_i`
/// to suppress acoustic ringing from the instantaneous `t = 0` surface quench.
fn apply_viscous_damping(mut atoms: ResMut<Atom>, ts_cfg: Res<ThermalShockConfig>) {
    let gamma = ts_cfg.damping;
    if gamma <= 0.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let c = gamma * atoms.mass[i];
        atoms.force[i][0] -= c * atoms.vel[i][0];
        atoms.force[i][1] -= c * atoms.vel[i][1];
        atoms.force[i][2] -= c * atoms.vel[i][2];
    }
}

/// Dumps the pre-onset far-from-flaw 1-D T(x) and virial sigma_yy(x) profile once.
#[allow(clippy::too_many_arguments)]
fn dump_preonset_profile(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    ts_cfg: Res<ThermalShockConfig>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.profile_dumped || ts_cfg.profile_csv.is_empty() || ts_cfg.profile_time <= 0.0 {
        return;
    }
    let step = run_state.total_cycle;
    let dt = run_config.current_stage(0).dt;
    let time = step as f64 * dt;
    if time < ts_cfg.profile_time {
        return;
    }
    tracker.profile_dumped = true;

    let pd = registry.expect::<PeriAtom>("dump_preonset_profile");
    let st = registry.expect::<PeriStateAtom>("dump_preonset_profile");
    let th = registry.expect::<PeriThermalAtom>("dump_preonset_profile");
    let bond_store = registry.expect::<BondStore>("dump_preonset_profile");
    let map = tag_index_map(&atoms);
    let nlocal = atoms.nlocal() as usize;
    let y_mid = 0.5 * ts_cfg.slab_y;
    let dx = ts_cfg.dx;

    let mut bins: BTreeMap<i64, (f64, f64, f64, usize)> = BTreeMap::new();
    for i in 0..nlocal {
        let r = pd.ref_pos[i];
        if (r[1] - y_mid).abs() <= 0.35 * ts_cfg.slab_y {
            continue;
        }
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
        let key = (r[0] / dx).floor() as i64;
        let entry = bins.entry(key).or_insert((0.0, 0.0, 0.0, 0));
        entry.0 += r[0];
        entry.1 += th.temperature[i];
        entry.2 += sigma[1]; // sigma_yy
        entry.3 += 1;
    }
    let path = Path::new(&ts_cfg.profile_csv);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = File::create(path) {
        let _ = writeln!(f, "# time={time:.8e}");
        let _ = writeln!(f, "x,T_mean,sigma_yy_mean,count");
        for (_k, (sx, st_sum, ss_sum, cnt)) in bins {
            if cnt > 0 {
                let c = cnt as f64;
                let _ = writeln!(
                    f,
                    "{:.6},{:.6},{:.6e},{cnt}",
                    sx / c,
                    st_sum / c,
                    ss_sum / c
                );
            }
        }
    }
    println!(
        "PROFILE_DUMP step={step} time={time:.6e} path={}",
        ts_cfg.profile_csv
    );
}

/// Prints coupled thermal/crack diagnostics and dumps the final mid-thickness field slice.
fn report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    ts_cfg: Res<ThermalShockConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let step = run_state.total_cycle;
    let steps_total = run_config.current_stage(0).steps as usize;
    let dt = run_config.current_stage(0).dt;
    let time = step as f64 * dt;
    let thermo = ts_cfg.thermo.max(1);
    let elapsed = tracker.start_time.elapsed().as_secs_f64();
    let hit_wall = ts_cfg.max_secs > 0.0 && elapsed >= ts_cfg.max_secs;
    let is_last = step + 1 >= steps_total || hit_wall;

    let pd = registry.expect::<PeriAtom>("report");
    let th = registry.expect::<PeriThermalAtom>("report");
    let nlocal = atoms.nlocal() as usize;
    let y_mid = 0.5 * ts_cfg.slab_y;
    let dx = ts_cfg.dx;

    // Track crack tip every step (cheap O(nlocal) scan) so onset time is exact to 1 step.
    // Onset is defined as the first step where any point strictly ahead of the initial
    // surface flaw (x > notch_len, |y - y_mid| < 0.75*dx) reaches damage >= 0.25.
    let mut tip_x = 0.0f64;
    let mut max_damage_ahead = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        let y0 = pd.ref_pos[i][1];
        if (y0 - y_mid).abs() < 0.75 * dx {
            let d = pd.damage[i];
            if d > ts_cfg.crack_damage {
                tip_x = tip_x.max(x0);
            }
            if x0 > ts_cfg.notch_len && d > max_damage_ahead {
                max_damage_ahead = d;
            }
        }
    }
    let tip_x = -comm.all_reduce_min_f64(-tip_x);
    let max_damage_ahead = -comm.all_reduce_min_f64(-max_damage_ahead);

    if !tracker.onset_recorded && ts_cfg.notch_len > 0.0 && max_damage_ahead >= 0.25 {
        tracker.onset_recorded = true;
        tracker.onset_step = step;
        tracker.onset_time = time;
        if comm.rank() == 0 {
            println!("ONSET step={step} time={time:.6e} tip_x={tip_x:.6} d_ahead={max_damage_ahead:.4}");
        }
    }

    let crack_finished = ts_cfg.notch_len > 0.0 && tip_x >= ts_cfg.slab_x - 1.5 * dx;
    if step % thermo != 0 && !is_last && !crack_finished {
        return;
    }

    let mut n_crack = 0.0f64;
    let mut sum_damage = 0.0f64;
    let mut max_damage = 0.0f64;
    let mut max_damage_far = 0.0f64;
    let mut ke = 0.0f64;
    let mut band_abs_y_sum = 0.0f64;
    let mut band_count = 0.0f64;
    let mut t_min = f64::INFINITY;
    let mut t_mid_sum = 0.0f64;
    let mut t_mid_cnt = 0.0f64;

    for i in 0..nlocal {
        let v = atoms.vel[i];
        ke += 0.5 * atoms.mass[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        let d = pd.damage[i];
        sum_damage += d;
        if d > max_damage {
            max_damage = d;
        }
        let x0 = pd.ref_pos[i][0];
        let y0 = pd.ref_pos[i][1];
        if (y0 - y_mid).abs() > 0.25 * ts_cfg.slab_y && d > max_damage_far {
            max_damage_far = d;
        }
        if (y0 - y_mid).abs() < 0.75 * dx && d > ts_cfg.crack_damage {
            n_crack += 1.0;
        }
        if x0 > ts_cfg.notch_len + dx && d > ts_cfg.crack_damage {
            band_abs_y_sum += (y0 - y_mid).abs();
            band_count += 1.0;
        }
        let ti = th.temperature[i];
        if ti < t_min {
            t_min = ti;
        }
        if (x0 - ts_cfg.notch_len).abs() < 0.6 * dx && (y0 - y_mid).abs() > 0.35 * ts_cfg.slab_y {
            t_mid_sum += ti;
            t_mid_cnt += 1.0;
        }
    }

    let ke = comm.all_reduce_sum_f64(ke);
    let sum_damage = comm.all_reduce_sum_f64(sum_damage);
    let max_damage = -comm.all_reduce_min_f64(-max_damage);
    let max_damage_far = -comm.all_reduce_min_f64(-max_damage_far);
    let n_crack = comm.all_reduce_sum_f64(n_crack);
    let band_abs_y_sum = comm.all_reduce_sum_f64(band_abs_y_sum);
    let band_count = comm.all_reduce_sum_f64(band_count);
    let band_width = if band_count > 0.0 {
        2.0 * band_abs_y_sum / band_count
    } else {
        0.0
    };
    let t_min = comm.all_reduce_min_f64(t_min);
    let t_mid_sum = comm.all_reduce_sum_f64(t_mid_sum);
    let t_mid_cnt = comm.all_reduce_sum_f64(t_mid_cnt);
    let t_at_a0 = if t_mid_cnt > 0.0 {
        t_mid_sum / t_mid_cnt
    } else {
        0.0
    };

    if comm.rank() == 0 {
        println!(
            "CRACKROW step={step} time={time:.6e} tip_x={tip_x:.6} n_crack={:.0} \
             sum_damage={sum_damage:.3} max_damage={max_damage:.4} \
             max_damage_far={max_damage_far:.4} band_width={band_width:.6} \
             t_min={t_min:.3} t_a0={t_at_a0:.3} ke={ke:.6e}",
            n_crack
        );
    }

    let should_stop = is_last || crack_finished;
    if should_stop && !tracker.dumped {
        tracker.dumped = true;
        if hit_wall {
            tracker.stop_reason = "wall_clock_cap";
        } else if crack_finished {
            tracker.stop_reason = "crack_reached_edge";
        }
        if !ts_cfg.field_csv.is_empty() && comm.rank() == 0 {
            let path = Path::new(&ts_cfg.field_csv);
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut f) = File::create(path) {
                let _ = writeln!(f, "x,y,temperature,damage");
                let z_mid = 0.5 * ts_cfg.slab_z;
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
                 onset_step={} onset_time={:.6e} final_tip_x={tip_x:.6} \
                 max_damage={max_damage:.4} max_damage_far={max_damage_far:.4} \
                 sum_damage={sum_damage:.3} band_width={band_width:.6}",
                tracker.stop_reason,
                step + 1,
                elapsed,
                tracker.onset_step,
                tracker.onset_time,
            );
        }
        if crack_finished || hit_wall {
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
    }
}
