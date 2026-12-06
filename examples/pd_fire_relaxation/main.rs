//! Generic 3-D cantilever bending bar quasi-static relaxation benchmark and
//! 1/2/4-rank MPI decomposition invariance driver for [`FirePlugin`].
//!
//! Solves a clamped-free 3-D ordinary state-based peridynamic bar
//! (`StateBasedDefaultPlugins`, `nu = 0.30`, `weighted_volume = "discrete"`,
//! `surface_correction = "energy"`) subjected to a transverse tip load along
//! `-y` distributed over the tip collar layer (`x > tip_x_min`) with the root
//! collar (`x < clamp_x_max`) clamped in all three directions.
//!
//! Supports two relaxation modes via `[fire_bench] relaxer`:
//! - `"fire"`: global MPI-invariant FIRE (`FirePlugin::from_toml("peri_fire")`)
//! - `"quickmin"`: per-point `QuickminPlugin` with optional linear viscous
//!   damping (`viscous_gamma` [1/s]) on free points.
//!
//! Both modes measure the identical static-equilibrium residual
//! `f_mech_norm = sqrt(sum_{free} |F_mech_i|^2)` (internal PD force plus
//! external tip load, excluding viscous drag and clamped collar reactions) so
//! convergence rates are directly comparable.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct FireBenchConfig {
    /// `"fire"` or `"quickmin"`.
    #[serde(default = "default_relaxer")]
    relaxer: String,
    /// Linear viscous damping rate gamma [1/s] applied when `relaxer == "quickmin"`.
    #[serde(default)]
    viscous_gamma: f64,
    /// Clamped root collar upper x-coordinate [m].
    #[serde(default = "default_clamp_x_max")]
    clamp_x_max: f64,
    /// Tip loading layer lower x-coordinate [m].
    #[serde(default = "default_tip_x_min")]
    tip_x_min: f64,
    /// Total downward transverse load applied along `-y` over the tip layer [N].
    #[serde(default = "default_tip_load_n")]
    tip_load_n: f64,
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Optional directory for final per-rank `state_r{rank}.csv` dumps.
    #[serde(default)]
    state_dir: String,
}

fn default_relaxer() -> String {
    "fire".to_string()
}

fn default_clamp_x_max() -> f64 {
    0.0061
}

fn default_tip_x_min() -> f64 {
    0.0419
}

fn default_tip_load_n() -> f64 {
    40.0
}

fn default_sample_every() -> usize {
    50
}

impl Default for FireBenchConfig {
    fn default() -> Self {
        Self {
            relaxer: default_relaxer(),
            viscous_gamma: 0.0,
            clamp_x_max: default_clamp_x_max(),
            tip_x_min: default_tip_x_min(),
            tip_load_n: default_tip_load_n(),
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

#[derive(Default)]
struct BenchTracker {
    step: usize,
    total_steps: usize,
    setup_printed: bool,
    global_tip_vol: f64,
    global_tip_count: usize,
    global_clamp_count: usize,
    global_free_count: usize,
    last_f_mech_norm: f64,
    dumped: bool,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins)
        .add_plugins(SyncTimestepPlugin);

    let cfg = Config::load::<FireBenchConfig>(&mut app, "fire_bench");
    let use_fire = match cfg.relaxer.as_str() {
        "fire" => true,
        "quickmin" => false,
        other => panic!("fire_bench.relaxer must be \"fire\" or \"quickmin\", got {other:?}"),
    };

    if use_fire {
        app.add_plugins(FirePlugin::from_toml(DEFAULT_FIRE_TOML_SECTION));
        // Insert a disabled QuickminState so the diagnostic system can read a
        // uniform set of resources without branching on missing resources.
        app.add_resource(QuickminState {
            enabled: false,
            last_quenched: 0,
        });
    } else {
        app.add_plugins(QuickminPlugin);
        app.add_resource(FireState {
            enabled: false,
            ..FireState::default()
        });
    }

    app.add_resource(BenchTracker::default());

    app.add_setup_system(
        init_tracker.after(SYNC_TIMESTEP_LABEL),
        ScheduleSetupSet::PostSetup,
    );

    // Enforce clamped root collar kinematics after Verlet drift.
    app.add_update_system(
        enforce_clamp_kinematics.label("bench_clamp_kinematics"),
        ParticleSimScheduleSet::PostInitialIntegration,
    );

    // Apply tip load, record static equilibrium force residual, optionally apply
    // viscous damping (QuickMin mode), and zero clamped-collar forces.
    app.add_update_system(
        apply_tip_load_and_clamp_forces.label("bench_post_force"),
        ParticleSimScheduleSet::PostForce,
    );

    // Ensure clamped collar velocities remain strictly zero before relaxation.
    let relax_label = if use_fire {
        FIRE_STEP_LABEL
    } else {
        QUICKMIN_QUENCH_LABEL
    };
    app.add_update_system(
        zero_clamp_velocities
            .before(relax_label)
            .label("bench_clamp_vel"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.add_update_system(
        sample_and_dump
            .after(relax_label)
            .label("bench_sample_and_dump"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn init_tracker(run_config: Res<RunConfig>, mut tracker: ResMut<BenchTracker>) {
    tracker.total_steps = run_config.current_stage(0).steps as usize;
}

fn enforce_clamp_kinematics(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<FireBenchConfig>,
) {
    let peri = registry.expect::<PeriAtom>("bench_clamp_kinematics");
    let nlocal = atoms.nlocal() as usize;
    let atoms_ref = &mut *atoms;
    for i in 0..nlocal {
        if peri.ref_pos[i][0] < cfg.clamp_x_max {
            atoms_ref.pos[i] = peri.ref_pos[i];
            atoms_ref.vel[i] = [0.0; 3];
        }
    }
}

fn apply_tip_load_and_clamp_forces(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    comm: Res<CommResource>,
    cfg: Res<FireBenchConfig>,
    mut tracker: ResMut<BenchTracker>,
) {
    let peri = registry.expect::<PeriAtom>("bench_post_force");
    let nlocal = atoms.nlocal() as usize;

    // Cache global tip layer volume & collar counts once on the first step.
    if tracker.global_tip_vol == 0.0 {
        let mut local_tip_vol = 0.0f64;
        let mut local_tip_n = 0usize;
        let mut local_clamp_n = 0usize;
        let mut local_free_n = 0usize;
        for i in 0..nlocal {
            let rx = peri.ref_pos[i][0];
            if rx < cfg.clamp_x_max {
                local_clamp_n += 1;
            } else {
                local_free_n += 1;
                if rx > cfg.tip_x_min {
                    local_tip_vol += peri.volume[i] as f64;
                    local_tip_n += 1;
                }
            }
        }
        tracker.global_tip_vol = comm.all_reduce_sum_f64(local_tip_vol);
        tracker.global_tip_count = comm.all_reduce_sum_f64(local_tip_n as f64).round() as usize;
        tracker.global_clamp_count =
            comm.all_reduce_sum_f64(local_clamp_n as f64).round() as usize;
        tracker.global_free_count = comm.all_reduce_sum_f64(local_free_n as f64).round() as usize;
    }

    let body_force_y = if tracker.global_tip_vol > 0.0 {
        -cfg.tip_load_n / tracker.global_tip_vol
    } else {
        0.0
    };

    let mut local_f_mech2 = 0.0f64;
    let atoms_ref = &mut *atoms;
    for i in 0..nlocal {
        let rx = peri.ref_pos[i][0];
        if rx < cfg.clamp_x_max {
            atoms_ref.force[i] = [0.0; 3];
            continue;
        }
        if rx > cfg.tip_x_min {
            atoms_ref.force[i][1] += (body_force_y * peri.volume[i] as f64) as Real;
        }
        let f = atoms_ref.force[i];
        local_f_mech2 += (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64;
    }

    let global_f_mech2 = comm.all_reduce_sum_f64(local_f_mech2);
    tracker.last_f_mech_norm = global_f_mech2.max(0.0).sqrt();

    // Optional viscous damping for viscous-damped QuickMin comparison mode.
    if cfg.relaxer == "quickmin" && cfg.viscous_gamma > 0.0 {
        let gamma = cfg.viscous_gamma;
        for i in 0..nlocal {
            if peri.ref_pos[i][0] < cfg.clamp_x_max {
                continue;
            }
            let c = gamma * atoms_ref.mass[i] as f64;
            let v = atoms_ref.vel[i];
            atoms_ref.force[i][0] -= (c * v[0] as f64) as Real;
            atoms_ref.force[i][1] -= (c * v[1] as f64) as Real;
            atoms_ref.force[i][2] -= (c * v[2] as f64) as Real;
        }
    }
}

fn zero_clamp_velocities(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<FireBenchConfig>,
) {
    let peri = registry.expect::<PeriAtom>("bench_clamp_vel");
    let nlocal = atoms.nlocal() as usize;
    let atoms_ref = &mut *atoms;
    for i in 0..nlocal {
        if peri.ref_pos[i][0] < cfg.clamp_x_max {
            atoms_ref.vel[i] = [0.0; 3];
        }
    }
}

fn sample_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    comm: Res<CommResource>,
    cfg: Res<FireBenchConfig>,
    fire_state: Res<FireState>,
    mut tracker: ResMut<BenchTracker>,
) {
    tracker.step += 1;
    let step = tracker.step;
    let nlocal = atoms.nlocal() as usize;
    let peri = registry.expect::<PeriAtom>("bench_sample_and_dump");

    if !tracker.setup_printed {
        let total_atoms = comm.all_reduce_sum_f64(nlocal as f64).round() as usize;
        let local_bonds: usize = (0..nlocal).map(|i| peri.n0[i] as usize).sum();
        let total_bonds = comm.all_reduce_sum_f64(local_bonds as f64).round() as usize;
        if comm.rank() == 0 {
            println!(
                "SETUP ranks={} relaxer={} viscous_gamma={:.6e} n_atoms={} n_clamp={} n_tip={} n_free={} family_entries={} dt_init={:.12e} steps={}",
                comm.size(),
                cfg.relaxer,
                cfg.viscous_gamma,
                total_atoms,
                tracker.global_clamp_count,
                tracker.global_tip_count,
                tracker.global_free_count,
                total_bonds,
                atoms.dt,
                tracker.total_steps,
            );
        }
        tracker.setup_printed = true;
    }

    let is_final = step >= tracker.total_steps;
    let should_sample = step == 1
        || is_final
        || (cfg.sample_every > 0 && step % cfg.sample_every == 0);

    if should_sample {
        let mut local_ke = 0.0f64;
        let mut local_tip_uy_sum = 0.0f64;
        let mut local_max_disp = 0.0f64;
        let mut local_nonfinite = 0.0f64;

        for i in 0..nlocal {
            let p = atoms.pos[i];
            let v = atoms.vel[i];
            let f = atoms.force[i];
            let r = peri.ref_pos[i];
            if !p[0].is_finite()
                || !p[1].is_finite()
                || !p[2].is_finite()
                || !v[0].is_finite()
                || !v[1].is_finite()
                || !v[2].is_finite()
                || !f[0].is_finite()
                || !f[1].is_finite()
                || !f[2].is_finite()
            {
                local_nonfinite += 1.0;
            }
            let v2 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64;
            local_ke += 0.5 * (atoms.mass[i] as f64) * v2;

            let dx = (p[0] - r[0]) as f64;
            let dy = (p[1] - r[1]) as f64;
            let dz = (p[2] - r[2]) as f64;
            let disp = (dx * dx + dy * dy + dz * dz).sqrt();
            if disp > local_max_disp {
                local_max_disp = disp;
            }
            if r[0] > cfg.tip_x_min {
                local_tip_uy_sum += dy;
            }
        }

        let global_ke = comm.all_reduce_sum_f64(local_ke);
        let global_tip_uy = if tracker.global_tip_count > 0 {
            comm.all_reduce_sum_f64(local_tip_uy_sum) / (tracker.global_tip_count as f64)
        } else {
            comm.all_reduce_sum_f64(local_tip_uy_sum)
        };
        let global_max_disp = -comm.all_reduce_min_f64(-local_max_disp);
        let all_finite = comm.all_reduce_sum_f64(local_nonfinite) == 0.0;

        if comm.rank() == 0 {
            println!(
                "SAMPLE step={} dt={:.12e} alpha={:.12e} resets={} power={:.12e} f_mech={:.12e} ke={:.12e} tip_uy={:.12e} max_disp={:.12e} all_finite={}",
                step,
                atoms.dt,
                fire_state.alpha,
                fire_state.reset_count,
                fire_state.last_power,
                tracker.last_f_mech_norm,
                global_ke,
                global_tip_uy,
                global_max_disp,
                all_finite,
            );
        }
    }

    if is_final && !tracker.dumped && !cfg.state_dir.is_empty() {
        let dir = Path::new(&cfg.state_dir);
        fs::create_dir_all(dir).expect("create state_dir");
        let path = dir.join(format!("state_r{}.csv", comm.rank()));
        let file = File::create(&path).expect("create per-rank state CSV");
        let mut w = BufWriter::new(file);
        writeln!(w, "tag,x,y,z,vx,vy,vz,fx,fy,fz").expect("write csv header");
        for i in 0..nlocal {
            let p = atoms.pos[i];
            let v = atoms.vel[i];
            let f = atoms.force[i];
            writeln!(
                w,
                "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                atoms.tag[i], p[0], p[1], p[2], v[0], v[1], v[2], f[0], f[1], f[2]
            )
            .expect("write csv row");
        }
        w.flush().expect("flush csv");
        tracker.dumped = true;
    }
}
