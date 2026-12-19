//! 1:1 Kalthoff–Winkler (1987) dynamic notched-plate impact benchmark for
//! ordinary state-based peridynamics (`soil_peri_state`, LPS, Silling et al. 2007).
//!
//! A 3-D 18Ni1900 maraging steel plate (`200 × 100 × 9 mm`, `E = 190 GPa`,
//! `ν = 0.30 ≠ ¼`, `ρ = 8000 kg/m³`, `G₀ = 22170 J/m²`) carries two symmetric
//! parallel edge pre-notches (`a₀ = 50 mm` long, spaced `50 mm` apart at
//! `x = W/2 ± 25 mm`, extending from the impacted face `y = 0`). The ligament
//! between the notches (`|x − W/2| < 25 mm`, `y < impact_depth`) is driven at
//! prescribed impact velocity `v_y = 16.5 m/s` (steel-on-steel half-velocity
//! for a `v₀ = 33 m/s` projectile, ramped smoothly over `t_ramp = 1 μs`).
//!
//! Under Mode-II shear loading at both notch tips, brittle tensile cracks
//! nucleate and propagate outward and upward at `θ ≈ 70°` (Kalthoff, ECF8 1990, p. 1744) from the notch
//! axis (`+y`) in the experiment; compare the
//! LEFM maximum-hoop-stress prediction (`arccos(1/3) ≈ 70.53°`).
//!
//! References:
//! - J. F. Kalthoff, "Transition in the failure behaviour of dynamically shear
//!   loaded cracks", Proc. ECF8, Torino (1990) 1742–1752 (angle quoted from p. 1744)
//! - J. F. Kalthoff & S. Winkler, "Failure mode transition at high rates of
//!   shear loading", Impact Loading and Dynamic Behavior of Materials, Vol. 1
//!   (1987) 185–195
//! - J. F. Kalthoff, "Modes of dynamic shear failure in solids", Int. J. Fract.
//!   101 (2000) 1–31
//! - S. A. Silling, "Dynamic fracture modeling with a meshfree peridynamic
//!   code", Computational Fluid and Solid Mechanics (2003) 641–644
//! - S. A. Silling, M. Epton, O. Weckner, J. Xu & E. Askari, "Peridynamic
//!   states and constitutive modeling", J. Elasticity 88 (2007) 151–184
//! - M. L. Parks, D. J. Littlewood, J. A. Mitchell & S. A. Silling, Peridigm
//!   Users' Guide v1.0.0, SAND2012-7800 (2012)
//!
//! ```bash
//! cargo run --release --example bench_kalthoff_winkler --no-default-features \
//!     --features precision-double -- examples/bench_kalthoff_winkler/config.toml
//! ```

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use serde::Deserialize;
use soil_peri_core::prelude::*;

#[derive(Deserialize, Clone, Debug)]
struct KalthoffConfig {
    /// Plate width in x (perpendicular to notches) [m]. Default 200 mm.
    #[serde(default = "default_plate_x")]
    plate_x: f64,
    /// Plate height in y (along notch axis) [m]. Default 100 mm.
    #[serde(default = "default_plate_y")]
    plate_y: f64,
    /// Plate thickness in z [m]. Default 9 mm.
    #[serde(default = "default_plate_z")]
    plate_z: f64,
    /// Lattice spacing dx [m].
    #[serde(default = "default_dx")]
    dx: f64,
    /// Center-to-center spacing between the two parallel edge notches [m]. Default 50 mm.
    #[serde(default = "default_notch_spacing")]
    notch_spacing: f64,
    /// Length of each edge pre-notch from y = 0 [m]. Default 50 mm.
    #[serde(default = "default_notch_len")]
    notch_len: f64,
    /// Prescribed impact velocity v_y on the impacted ligament [m/s]. Default 16.5 m/s.
    #[serde(default = "default_impact_vel")]
    impact_vel: f64,
    /// Linear ramp duration for impact velocity [s]. Default 1.0 us.
    #[serde(default = "default_impact_ramp")]
    impact_ramp: f64,
    /// Depth of the prescribed-velocity impact collar along y [m].
    #[serde(default = "default_impact_depth")]
    impact_depth: f64,
    /// Damage threshold defining a cracked material point.
    #[serde(default = "default_crack_damage")]
    crack_damage: f64,
    /// Diagnostic print cadence [steps].
    #[serde(default = "default_thermo")]
    thermo: usize,
    /// Optional path to write mid-thickness final damage field CSV (serial runs).
    #[serde(default)]
    field_csv: String,
    /// Optional directory to dump per-rank final atom state CSVs (for MPI invariance).
    #[serde(default)]
    state_dir: String,
    /// Wall-clock cap [s] (0 = unlimited).
    #[serde(default)]
    max_secs: f64,
}

fn default_plate_x() -> f64 {
    0.200
}
fn default_plate_y() -> f64 {
    0.100
}
fn default_plate_z() -> f64 {
    0.009
}
fn default_dx() -> f64 {
    0.00225
}
fn default_notch_spacing() -> f64 {
    0.050
}
fn default_notch_len() -> f64 {
    0.050
}
fn default_impact_vel() -> f64 {
    16.5
}
fn default_impact_ramp() -> f64 {
    1.0e-6
}
fn default_impact_depth() -> f64 {
    0.0045
}
fn default_crack_damage() -> f64 {
    0.35
}
fn default_thermo() -> usize {
    50
}

impl Default for KalthoffConfig {
    fn default() -> Self {
        Self {
            plate_x: default_plate_x(),
            plate_y: default_plate_y(),
            plate_z: default_plate_z(),
            dx: default_dx(),
            notch_spacing: default_notch_spacing(),
            notch_len: default_notch_len(),
            impact_vel: default_impact_vel(),
            impact_ramp: default_impact_ramp(),
            impact_depth: default_impact_depth(),
            crack_damage: default_crack_damage(),
            thermo: default_thermo(),
            field_csv: String::new(),
            state_dir: String::new(),
            max_secs: 0.0,
        }
    }
}

impl KalthoffConfig {
    #[inline]
    fn x_left(&self) -> f64 {
        0.5 * self.plate_x - 0.5 * self.notch_spacing
    }

    #[inline]
    fn x_right(&self) -> f64 {
        0.5 * self.plate_x + 0.5 * self.notch_spacing
    }

    #[inline]
    fn impact_velocity_at(&self, t: f64) -> f64 {
        if self.impact_ramp <= 0.0 {
            self.impact_vel
        } else {
            self.impact_vel * (t / self.impact_ramp).clamp(0.0, 1.0)
        }
    }

    #[inline]
    fn impact_disp_at(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        if self.impact_ramp <= 0.0 {
            self.impact_vel * t
        } else if t <= self.impact_ramp {
            0.5 * self.impact_vel * t * t / self.impact_ramp
        } else {
            0.5 * self.impact_vel * self.impact_ramp + self.impact_vel * (t - self.impact_ramp)
        }
    }

    #[inline]
    fn in_impact_collar(&self, x0: f64, y0: f64) -> bool {
        x0 > self.x_left() && x0 < self.x_right() && y0 < self.impact_depth
    }
}

struct RunTracker {
    notches_done: bool,
    dumped: bool,
    start_time: Instant,
    stop_reason: &'static str,
}

impl Default for RunTracker {
    fn default() -> Self {
        Self {
            notches_done: false,
            dumped: false,
            start_time: Instant::now(),
            stop_reason: "steps_completed",
        }
    }
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins)
        .add_plugins(SyncTimestepPlugin);

    let _cfg = Config::load::<KalthoffConfig>(&mut app, "kalthoff_winkler");
    app.add_resource(RunTracker::default());

    app.add_update_system(
        carve_notches
            .after("peri_state_ref_ghost_sync")
            .label("kalthoff_carve_notches"),
        ParticleSimScheduleSet::Neighbor,
    );
    app.add_update_system(
        apply_impact_velocity_bc.label("kalthoff_impact_bc"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        enforce_impact_disp_and_report.label("kalthoff_report"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Carves the two symmetric vertical edge pre-notches at `x = W/2 ± d/2`
/// extending from `y = 0` to `y = notch_len`, then refreshes damage and
/// weighted-volume bookkeeping.
#[allow(clippy::too_many_arguments)]
fn carve_notches(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    cfg: Res<KalthoffConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.notches_done {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let local_ready = {
        let st = registry.expect::<PeriStateAtom>("carve_notches");
        if st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
            1.0
        } else {
            0.0
        }
    };
    if comm.all_reduce_sum_f64(local_ready) == 0.0 {
        return;
    }
    tracker.notches_done = true;

    let mut bond_store = registry.expect_mut::<BondStore>("carve_notches");
    let mut pd = registry.expect_mut::<PeriAtom>("carve_notches");
    let mut st = registry.expect_mut::<PeriStateAtom>("carve_notches");
    let map = tag_index_map(&atoms);

    let x_left = cfg.x_left();
    let x_right = cfg.x_right();
    let left_notch = PlanarNotch::new(
        0,
        x_left,
        [0.0, 0.0, f64::NEG_INFINITY],
        [0.0, cfg.notch_len, f64::INFINITY],
    );
    let right_notch = PlanarNotch::new(
        0,
        x_right,
        [0.0, 0.0, f64::NEG_INFINITY],
        [0.0, cfg.notch_len, f64::INFINITY],
    );

    let sev_left_local = introduce_state_notch_in_domain(
        &atoms,
        &mut pd,
        &mut st,
        &mut bond_store,
        &table,
        &state_cfg,
        &domain,
        &left_notch,
        &map,
    );
    let sev_right_local = introduce_state_notch_in_domain(
        &atoms,
        &mut pd,
        &mut st,
        &mut bond_store,
        &table,
        &state_cfg,
        &domain,
        &right_notch,
        &map,
    );

    let sev_left = comm.all_reduce_sum_f64(sev_left_local as f64) as u64;
    let sev_right = comm.all_reduce_sum_f64(sev_right_local as f64) as u64;
    let n_global = comm.all_reduce_sum_f64(nlocal as f64) as u64;
    let mat = &table.materials[0];
    let s0 = table.critical_stretch_ij(0, 0);
    let c_p = ((mat.bulk_modulus + 4.0 * mat.shear_modulus / 3.0) / mat.density).sqrt();
    let c_s = (mat.shear_modulus / mat.density).sqrt();

    if comm.rank() == 0 {
        println!(
            "SETUP ranks={} n_atoms={} plate=({:.6},{:.6},{:.6}) dx={:.6} delta={:.6} \
             E={:.6e} nu={:.4} rho={:.2} K={:.6e} mu={:.6e} s0={:.8e} c_p={:.2} c_s={:.2} \
             x_left={:.6} x_right={:.6} notch_len={:.6} sev_left={} sev_right={} \
             v_imp={:.3} t_ramp={:.3e} impact_depth={:.6}",
            comm.size(),
            n_global,
            cfg.plate_x,
            cfg.plate_y,
            cfg.plate_z,
            cfg.dx,
            table.horizon,
            mat.youngs_mod,
            mat.poisson_ratio,
            mat.density,
            mat.bulk_modulus,
            mat.shear_modulus,
            s0,
            c_p,
            c_s,
            x_left,
            x_right,
            cfg.notch_len,
            sev_left,
            sev_right,
            cfg.impact_vel,
            cfg.impact_ramp,
            cfg.impact_depth,
        );
    }
}

/// Prescribes frictionless impact velocity `v_y(t)` on the ligament between
/// the two notches (`x_left < x0 < x_right`, `y0 < impact_depth`).
fn apply_impact_velocity_bc(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<KalthoffConfig>,
    run_state: Res<RunState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_impact_velocity_bc");
    let t = (run_state.total_cycle as f64 + 1.0) * atoms.dt;
    let vy = cfg.impact_velocity_at(t);
    for i in 0..nlocal {
        let r0 = pd.ref_pos[i];
        if cfg.in_impact_collar(r0[0], r0[1]) {
            atoms.force[i][1] = 0.0;
            atoms.vel[i][1] = vy;
        }
    }
}

/// Enforces exact analytical impact displacement `u_y(t)` on the impact collar,
/// reports step diagnostics, and writes final field/state dumps.
#[allow(clippy::too_many_arguments)]
fn enforce_impact_disp_and_report(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<KalthoffConfig>,
    mut run_state: ResMut<RunState>,
    run_config: Res<RunConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let nlocal = atoms.nlocal() as usize;
    let step = run_state.total_cycle + 1;
    let steps_total = run_config.current_stage(0).steps as usize;
    let t = step as f64 * atoms.dt;
    let uy = cfg.impact_disp_at(t);
    let vy = cfg.impact_velocity_at(t);

    {
        let pd = registry.expect::<PeriAtom>("enforce_impact_disp_and_report");
        for i in 0..nlocal {
            let r0 = pd.ref_pos[i];
            if cfg.in_impact_collar(r0[0], r0[1]) {
                atoms.pos[i][1] = r0[1] + uy;
                atoms.vel[i][1] = vy;
            }
        }
    }

    let elapsed = tracker.start_time.elapsed().as_secs_f64();
    let cap_hit = cfg.max_secs > 0.0 && elapsed >= cfg.max_secs;
    let cap_hit_global = comm.all_reduce_sum_f64(if cap_hit { 1.0 } else { 0.0 }) > 0.0;
    if cap_hit_global {
        tracker.stop_reason = "wall_clock_cap";
        run_state.cycle_remaining.fill(0);
    }

    let is_last = cap_hit_global || step >= steps_total;
    let should_print = (cfg.thermo > 0 && step.is_multiple_of(cfg.thermo)) || is_last;

    if should_print {
        let pd = registry.expect::<PeriAtom>("report");
        let bond_store = registry.expect::<BondStore>("report");
        let x_left = cfg.x_left();
        let x_right = cfg.x_right();
        let y_tip = cfg.notch_len;
        let r_min = 1.5 * table.horizon;

        let mut ke_local = 0.0f64;
        let mut broken_local = 0u64;
        let mut max_dmg_local = 0.0f64;
        let mut r_left_local = 0.0f64;
        let mut r_right_local = 0.0f64;
        let mut sum_dx_l = 0.0f64;
        let mut sum_dy_l = 0.0f64;
        let mut sum_dx_r = 0.0f64;
        let mut sum_dy_r = 0.0f64;

        for i in 0..nlocal {
            let v = atoms.vel[i];
            let m = atoms.mass[i];
            ke_local += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            let dmg = pd.damage[i];
            if dmg > max_dmg_local {
                max_dmg_local = dmg;
            }
            if i < bond_store.bonds.len() {
                for b in &bond_store.bonds[i] {
                    if b.bond_type != BOND_INTACT {
                        broken_local += 1;
                    }
                }
            }
            if dmg >= cfg.crack_damage {
                let r0 = pd.ref_pos[i];
                if r0[1] > y_tip {
                    if r0[0] < x_left {
                        let dx = x_left - r0[0];
                        let dy = r0[1] - y_tip;
                        let dist = dx.hypot(dy);
                        if dist > r_left_local {
                            r_left_local = dist;
                        }
                        if dist >= r_min {
                            sum_dx_l += dmg * dx;
                            sum_dy_l += dmg * dy;
                        }
                    } else if r0[0] > x_right {
                        let dx = r0[0] - x_right;
                        let dy = r0[1] - y_tip;
                        let dist = dx.hypot(dy);
                        if dist > r_right_local {
                            r_right_local = dist;
                        }
                        if dist >= r_min {
                            sum_dx_r += dmg * dx;
                            sum_dy_r += dmg * dy;
                        }
                    }
                }
            }
        }

        let ke = comm.all_reduce_sum_f64(ke_local);
        let broken = comm.all_reduce_sum_f64(broken_local as f64) as u64;
        let max_dmg = -comm.all_reduce_min_f64(-max_dmg_local);
        let r_left = -comm.all_reduce_min_f64(-r_left_local);
        let r_right = -comm.all_reduce_min_f64(-r_right_local);
        let g_dx_l = comm.all_reduce_sum_f64(sum_dx_l);
        let g_dy_l = comm.all_reduce_sum_f64(sum_dy_l);
        let g_dx_r = comm.all_reduce_sum_f64(sum_dx_r);
        let g_dy_r = comm.all_reduce_sum_f64(sum_dy_r);

        let angle_left = if g_dx_l + g_dy_l > 0.0 {
            g_dx_l.atan2(g_dy_l).to_degrees()
        } else {
            0.0
        };
        let angle_right = if g_dx_r + g_dy_r > 0.0 {
            g_dx_r.atan2(g_dy_r).to_degrees()
        } else {
            0.0
        };

        if comm.rank() == 0 {
            println!(
                "STEP step={step} t={t:.6e} ke={ke:.6e} broken={broken} \
                 max_dmg={max_dmg:.4} r_left={r_left:.6} r_right={r_right:.6} \
                 angle_left={angle_left:.3} angle_right={angle_right:.3} wall={elapsed:.2}"
            );
        }
    }

    if is_last && !tracker.dumped {
        tracker.dumped = true;
        let pd = registry.expect::<PeriAtom>("dump");
        let st = registry.expect::<PeriStateAtom>("dump");

        if !cfg.field_csv.is_empty() {
            // Global mid-plane selection so every rank writes the same z-layer.
            let nlocal = atoms.nlocal() as usize;
            let z_mid = 0.5 * cfg.plate_z;
            let mut best_dz = f64::INFINITY;
            for i in 0..nlocal {
                best_dz = best_dz.min((pd.ref_pos[i][2] - z_mid).abs());
            }
            let best_dz = comm.all_reduce_min_f64(best_dz);
            let path = if comm.size() == 1 {
                cfg.field_csv.clone()
            } else {
                format!("{}.rank{}", cfg.field_csv, comm.rank())
            };
            dump_midplane_csv(&path, &cfg, best_dz, &atoms, &pd, &st);
        }
        if !cfg.state_dir.is_empty() {
            dump_rank_state_csv(&cfg.state_dir, comm.rank(), &atoms, &pd, &st);
        }
        if comm.rank() == 0 {
            println!(
                "DONE step={step} t={t:.6e} wall={elapsed:.2} stop_reason={}",
                tracker.stop_reason
            );
        }
    }
}

fn dump_midplane_csv(
    path: &str,
    cfg: &KalthoffConfig,
    best_dz: f64,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
) {
    let path = Path::new(path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let mut f = File::create(path).expect("create field_csv");
    writeln!(f, "tag,x0,y0,z0,x,y,z,ux,uy,uz,damage,theta").expect("write csv header");

    // The single z-layer closest to the plate mid-thickness z = plate_z / 2
    // (`best_dz` is the global minimum over all ranks).
    let nlocal = atoms.nlocal() as usize;
    let z_mid = 0.5 * cfg.plate_z;
    let tol = best_dz + 0.1 * cfg.dx;
    for i in 0..nlocal {
        let r0 = pd.ref_pos[i];
        if (r0[2] - z_mid).abs() <= tol {
            let p = atoms.pos[i];
            writeln!(
                f,
                "{},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}",
                atoms.tag[i],
                r0[0],
                r0[1],
                r0[2],
                p[0],
                p[1],
                p[2],
                p[0] - r0[0],
                p[1] - r0[1],
                p[2] - r0[2],
                pd.damage[i],
                st.theta[i],
            )
            .expect("write csv row");
        }
    }
}

fn dump_rank_state_csv(
    state_dir: &str,
    rank: i32,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
) {
    let dir = Path::new(state_dir);
    fs::create_dir_all(dir).expect("create state_dir");
    let path = dir.join(format!("state_r{rank}.csv"));
    let mut f = File::create(&path).expect("create rank state csv");
    writeln!(
        f,
        "tag,atom_type,x,y,z,vx,vy,vz,fx,fy,fz,theta,weighted_volume,damage"
    )
    .expect("write state header");
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let p = atoms.pos[i];
        let v = atoms.vel[i];
        let fo = atoms.force[i];
        writeln!(
            f,
            "{},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
            atoms.tag[i],
            atoms.atom_type[i],
            p[0],
            p[1],
            p[2],
            v[0],
            v[1],
            v[2],
            fo[0],
            fo[1],
            fo[2],
            st.theta[i],
            st.weighted_volume[i],
            pd.damage[i],
        )
        .expect("write state row");
    }
}
