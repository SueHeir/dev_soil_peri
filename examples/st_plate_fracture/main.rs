//! Ordinary state-based (LPS) peridynamic mode-I fracture of a pre-notched plate.
//!
//! A rectangular brittle elastic plate (default soda-lime glass: E = 72 GPa,
//! nu = 0.22 != 1/4, rho = 2440 kg/m^3, G0 = 135 J/m^2, periodic in z for
//! 3-D plane-strain) carries a horizontal edge pre-notch at mid-height
//! (`y = plate_y / 2`, `0 <= x <= notch_len`). Top and bottom grip layers are
//! held at a prescribed far-field mode-I pre-strain while the interior
//! fractures freely via `peri_state`'s allocation-free SoA critical-stretch
//! bond breakage (`mechanical_stretch = stretch - thermal_stretch > s0`).
//!
//! Configured via `[plate_fracture]` in TOML so `sweep.py` can drive the
//! baseline run, Griffith threshold bracket, delta-convergence ladder,
//! m-convergence ladder, non-quarter Poisson's ratio check, and
//! thermal-stretch-aware fracture checks from one binary.
//!
//! References:
//! - Silling, Epton, Weckner, Xu & Askari, J. Elasticity 88 (2007) 151-184
//! - Silling & Askari, Comput. Struct. 83 (2005) 1526-1535
//! - Bobaru, Yang, Alves, Silling, Askari & Xu, Int. J. Numer. Meth. Engng 77 (2009) 852-877
//! - Ha & Bobaru, Int. J. Fract. 162 (2010) 229-244
//! - Oterkus, Madenci & Agwai, J. Mech. Phys. Solids 64 (2014) 1-23
//!
//! ```bash
//! cargo run --release --example st_plate_fracture --no-default-features \
//!     --features precision-double -- examples/st_plate_fracture/config.toml
//! ```

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use peri_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct PlateFractureConfig {
    /// Plate extent in x (crack-propagation direction) [m].
    #[serde(default = "default_plate_x")]
    plate_x: f64,
    /// Plate extent in y (loading direction) [m].
    #[serde(default = "default_plate_y")]
    plate_y: f64,
    /// Plate extent in z (thickness) [m].
    #[serde(default = "default_plate_z")]
    plate_z: f64,
    /// Lattice spacing dx [m].
    #[serde(default = "default_dx")]
    dx: f64,
    /// Pre-notch length a0 along x at y = plate_y / 2 [m]. Set <= 0 for unnotched.
    #[serde(default = "default_notch_len")]
    notch_len: f64,
    /// Grip thickness at top and bottom y-edges [m].
    #[serde(default = "default_grip")]
    grip: f64,
    /// Applied far-field mode-I pre-strain eps_yy (displacement control).
    #[serde(default = "default_prestrain")]
    prestrain: f64,
    /// Reference fracture energy G0 [J/m^2] used for the discrete Griffith check.
    #[serde(default = "default_g0")]
    fracture_energy: f64,
    /// Damage threshold defining a cracked point.
    #[serde(default = "default_crack_damage")]
    crack_damage: f64,
    /// Optional uniform isotropic thermal stretch applied to every point.
    #[serde(default)]
    thermal_stretch: f64,
    /// If true, apply stress-free affine expansion `pos = ref_pos * (1 + thermal_stretch)`
    /// and leave grips free (tests that free thermal expansion produces zero breakage).
    #[serde(default)]
    free_thermal_expansion: bool,
    /// Diagnostic print cadence [steps].
    #[serde(default = "default_thermo")]
    thermo: usize,
    /// Optional path to write mid-thickness final damage field CSV.
    #[serde(default)]
    field_csv: String,
    /// Wall-clock cap [s] (0 = unlimited).
    #[serde(default)]
    max_secs: f64,
}

fn default_plate_x() -> f64 {
    0.045
}
fn default_plate_y() -> f64 {
    0.036
}
fn default_plate_z() -> f64 {
    0.012
}
fn default_dx() -> f64 {
    0.001
}
fn default_notch_len() -> f64 {
    0.018
}
fn default_grip() -> f64 {
    0.003
}
fn default_prestrain() -> f64 {
    5.0e-4
}
fn default_g0() -> f64 {
    135.0
}
fn default_crack_damage() -> f64 {
    0.35
}
fn default_thermo() -> usize {
    50
}

impl Default for PlateFractureConfig {
    fn default() -> Self {
        Self {
            plate_x: default_plate_x(),
            plate_y: default_plate_y(),
            plate_z: default_plate_z(),
            dx: default_dx(),
            notch_len: default_notch_len(),
            grip: default_grip(),
            prestrain: default_prestrain(),
            fracture_energy: default_g0(),
            crack_damage: default_crack_damage(),
            thermal_stretch: 0.0,
            free_thermal_expansion: false,
            thermo: default_thermo(),
            field_csv: String::new(),
            max_secs: 0.0,
        }
    }
}

struct RunTracker {
    griffith_done: bool,
    notch_done: bool,
    load_done: bool,
    dumped: bool,
    start_time: Instant,
    stop_reason: &'static str,
}

impl Default for RunTracker {
    fn default() -> Self {
        Self {
            griffith_done: false,
            notch_done: false,
            load_done: false,
            dumped: false,
            start_time: Instant::now(),
            stop_reason: "steps_completed",
        }
    }
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins);

    Config::load::<PlateFractureConfig>(&mut app, "plate_fracture");
    app.add_resource(RunTracker::default());

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);

    app.add_update_system(
        griffith_energy_check
            .after("peri_state_ref_ghost_sync")
            .label("st_griffith_check"),
        ParticleSimScheduleSet::Neighbor,
    );
    app.add_update_system(
        introduce_notch
            .after("st_griffith_check")
            .label("st_notch"),
        ParticleSimScheduleSet::Neighbor,
    );
    app.add_update_system(
        apply_initial_loading
            .after("st_notch")
            .label("st_loading"),
        ParticleSimScheduleSet::Neighbor,
    );

    app.add_update_system(hold_grips, ParticleSimScheduleSet::PostForce);
    app.add_update_system(report, ParticleSimScheduleSet::PostFinalIntegration);

    app.start();
}

fn set_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }
}

/// Independent discrete evaluation of the 3-D LPS Griffith fracture energy on
/// the intact reference family before the pre-notch is carved.
///
/// Under uniform isotropic stretch `s0`, `theta = 3 s0` and `e^d = 0`, so the
/// pairwise LPS bond force density is
/// `t_ij + t_ji = (9 K_i / m_i + 9 K_j / m_j) omega(r0) r0 s0`.
/// Integrating from `0` to `s0 r0` yields the stored energy per crossing bond:
/// `U_ij = 0.5 * (9 K_i / m_i + 9 K_j / m_j) * omega(r0) * r0^2 * s0^2 * V_i * w_j * V_j`.
/// Summing over all bonds crossing an interior patch of `y = plate_y / 2` and
/// dividing by patch area yields `G0_measured`, compared against
/// `G0_analytic = lps_fracture_energy(s0, K, delta, influence)`.
fn griffith_energy_check(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    plate_cfg: Res<PlateFractureConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.griffith_done {
        return;
    }
    let st = registry.expect::<PeriStateAtom>("griffith_energy_check");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
        return;
    }
    tracker.griffith_done = true;

    let bond_store = registry.expect::<BondStore>("griffith_energy_check");
    let pd = registry.expect::<PeriAtom>("griffith_energy_check");
    let map = tag_index_map(&atoms);

    let delta = table.horizon;
    let y_mid = 0.5 * plate_cfg.plate_y;
    let mat = &table.materials[0];
    let s0 = mat.critical_stretch;
    let k_mod = mat.bulk_modulus;

    // Interior sampling patch on the crack plane: >= delta from x-faces and notch,
    // full z-span when z is periodic or >= delta from z-faces when z is free.
    let x0 = (plate_cfg.notch_len + delta).max(delta);
    let x1 = (plate_cfg.plate_x - delta).max(x0 + plate_cfg.dx);
    let z_periodic = domain.periodic_flags()[2];
    let (z0, z1) = if z_periodic {
        (0.0, plate_cfg.plate_z)
    } else {
        (delta, (plate_cfg.plate_z - delta).max(delta + plate_cfg.dx))
    };
    let area = (x1 - x0) * (z1 - z0);

    let mut energy = 0.0f64;
    if s0.is_finite() && area > 0.0 {
        for i in 0..nlocal {
            let xi = pd.ref_pos[i];
            if xi[1] >= y_mid {
                continue;
            }
            if xi[0] < x0 || xi[0] > x1 || xi[2] < z0 || xi[2] > z1 {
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
                if pd.ref_pos[j][1] <= y_mid {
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
    let g0_target = plate_cfg.fracture_energy;
    let rel_err = if g0_analytic > 0.0 {
        (g0_measured - g0_analytic).abs() / g0_analytic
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
    }
}

/// Carves the horizontal edge pre-notch along `y = plate_y / 2` for `x <= notch_len`,
/// then refreshes damage and weighted-volume bookkeeping.
fn introduce_notch(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    plate_cfg: Res<PlateFractureConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.notch_done || !tracker.griffith_done {
        return;
    }
    tracker.notch_done = true;

    if plate_cfg.notch_len <= 0.0 || plate_cfg.free_thermal_expansion {
        return;
    }

    let mut bond_store = registry.expect_mut::<BondStore>("introduce_notch");
    let mut pd = registry.expect_mut::<PeriAtom>("introduce_notch");
    let mut st = registry.expect_mut::<PeriStateAtom>("introduce_notch");
    let nlocal = atoms.nlocal() as usize;
    let map = tag_index_map(&atoms);
    let y_mid = 0.5 * plate_cfg.plate_y;

    let mut nbroken_total = 0u64;
    for i in 0..nlocal {
        let xi = pd.ref_pos[i];
        for bond in bond_store.bonds[i].iter_mut() {
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let xj = pd.ref_pos[j];
            if (xi[1] - y_mid) * (xj[1] - y_mid) >= 0.0 {
                continue;
            }
            let t = (y_mid - xi[1]) / (xj[1] - xi[1]);
            let x_cross = xi[0] + t * (xj[0] - xi[0]);
            if x_cross <= plate_cfg.notch_len && bond.bond_type != BOND_BROKEN {
                bond.bond_type = BOND_BROKEN;
                nbroken_total += 1;
            }
        }
    }

    refresh_state_damage_and_weighted_volume_in_domain(
        &atoms, &mut pd, &mut st, &bond_store, &table, &state_cfg, &domain, &map,
    );

    let total = comm.all_reduce_sum_f64(nbroken_total as f64) as u64;
    if comm.rank() == 0 {
        println!(
            "NOTCH severed={total} y_mid={y_mid:.6} notch_len={:.6}",
            plate_cfg.notch_len
        );
    }
}

/// Applies initial mode-I pre-strain and/or uniform thermal stretch.
fn apply_initial_loading(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    plate_cfg: Res<PlateFractureConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.load_done || !tracker.notch_done {
        return;
    }
    tracker.load_done = true;

    let eps = std::env::var("PERI_PRESTRAIN")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(plate_cfg.prestrain);
    let th_stretch = std::env::var("PERI_THERMAL_STRETCH")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(plate_cfg.thermal_stretch);

    let pd = registry.expect::<PeriAtom>("apply_initial_loading");
    let mut st = registry.expect_mut::<PeriStateAtom>("apply_initial_loading");
    let y_mid = 0.5 * plate_cfg.plate_y;
    let x_mid = 0.5 * plate_cfg.plate_x;
    let z_mid = 0.5 * plate_cfg.plate_z;

    for i in 0..atoms.len() {
        st.thermal_stretch[i] = th_stretch;
        let r0 = pd.ref_pos[i];
        if plate_cfg.free_thermal_expansion {
            atoms.pos[i] = [
                x_mid + (1.0 + th_stretch) * (r0[0] - x_mid),
                y_mid + (1.0 + th_stretch) * (r0[1] - y_mid),
                z_mid + (1.0 + th_stretch) * (r0[2] - z_mid),
            ];
        } else {
            atoms.pos[i][1] = r0[1] + eps * (r0[1] - y_mid);
        }
        atoms.vel[i] = [0.0; 3];
    }

    if comm.rank() == 0 {
        println!(
            "LOADING prestrain={eps:.6e} thermal_stretch={th_stretch:.6e} free_thermal={}",
            plate_cfg.free_thermal_expansion
        );
    }
}

/// Holds top and bottom grip layers fixed at their pre-stretched positions.
fn hold_grips(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    plate_cfg: Res<PlateFractureConfig>,
) {
    if plate_cfg.free_thermal_expansion {
        return;
    }
    let pd = registry.expect::<PeriAtom>("hold_grips");
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let y0 = pd.ref_pos[i][1];
        if y0 > plate_cfg.plate_y - plate_cfg.grip || y0 < plate_cfg.grip {
            atoms.force[i] = [0.0; 3];
            atoms.vel[i] = [0.0; 3];
        }
    }
}

/// Prints crack-front diagnostics and dumps the final mid-thickness damage slice.
fn report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    plate_cfg: Res<PlateFractureConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let step = run_state.total_cycle;
    let steps_total = run_config.current_stage(0).steps as usize;
    let dt = run_config.current_stage(0).dt;
    let thermo = plate_cfg.thermo.max(1);
    let elapsed = tracker.start_time.elapsed().as_secs_f64();
    let hit_wall = plate_cfg.max_secs > 0.0 && elapsed >= plate_cfg.max_secs;
    let is_last = step + 1 >= steps_total || hit_wall;

    if step % thermo != 0 && !is_last {
        return;
    }

    let pd = registry.expect::<PeriAtom>("report");
    let nlocal = atoms.nlocal() as usize;
    let y_mid = 0.5 * plate_cfg.plate_y;
    let dx = plate_cfg.dx;

    let mut tip_x = 0.0f64;
    let mut n_crack = 0.0f64;
    let mut sum_damage = 0.0f64;
    let mut max_damage = 0.0f64;
    let mut ke = 0.0f64;
    let mut band_abs_y_sum = 0.0f64;
    let mut band_count = 0.0f64;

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
        if (y0 - y_mid).abs() < 0.75 * dx && d > plate_cfg.crack_damage {
            n_crack += 1.0;
            tip_x = tip_x.max(x0);
        }
        if x0 > plate_cfg.notch_len + dx && d > plate_cfg.crack_damage {
            band_abs_y_sum += (y0 - y_mid).abs();
            band_count += 1.0;
        }
    }

    let ke = comm.all_reduce_sum_f64(ke);
    let sum_damage = comm.all_reduce_sum_f64(sum_damage);
    let max_damage = -comm.all_reduce_min_f64(-max_damage);
    let n_crack = comm.all_reduce_sum_f64(n_crack);
    let tip_x = -comm.all_reduce_min_f64(-tip_x);
    let band_abs_y_sum = comm.all_reduce_sum_f64(band_abs_y_sum);
    let band_count = comm.all_reduce_sum_f64(band_count);
    let band_width = if band_count > 0.0 {
        2.0 * band_abs_y_sum / band_count
    } else {
        0.0
    };
    let time = step as f64 * dt;

    let crack_finished = !plate_cfg.free_thermal_expansion
        && plate_cfg.notch_len > 0.0
        && tip_x >= plate_cfg.plate_x - 1.5 * dx;

    if comm.rank() == 0 {
        println!(
            "CRACKROW step={step} time={time:.6e} tip_x={tip_x:.6} n_crack={:.0} \
             sum_damage={sum_damage:.3} max_damage={max_damage:.4} \
             band_width={band_width:.6} ke={ke:.6e}",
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
        if !plate_cfg.field_csv.is_empty() && comm.rank() == 0 {
            let path = Path::new(&plate_cfg.field_csv);
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut f) = File::create(path) {
                let _ = writeln!(f, "x,y,damage");
                let z_mid = 0.5 * plate_cfg.plate_z;
                for i in 0..nlocal {
                    let r = pd.ref_pos[i];
                    if (r[2] - z_mid).abs() < 0.6 * dx {
                        let _ = writeln!(f, "{:.6},{:.6},{:.6}", r[0], r[1], pd.damage[i]);
                    }
                }
            }
        }
        if comm.rank() == 0 {
            println!(
                "SUMMARY stop_reason={} steps_run={} wall_secs={:.2} \
                 final_tip_x={tip_x:.6} max_damage={max_damage:.4} \
                 sum_damage={sum_damage:.3} band_width={band_width:.6}",
                tracker.stop_reason,
                step + 1,
                elapsed
            );
        }
        if crack_finished || hit_wall {
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
    }
}
