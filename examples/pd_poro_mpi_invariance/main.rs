//! 1/2/4/8-rank MPI decomposition invariance verification for coupled peridynamic
//! poroelasticity (`peri_poro`, `PeriPoroPlugin`), including `2x2x2` z-split
//! and cross-rank particle migration.
//!
//! Runs a 3-D poroelastic prism (`16 x 16 x 8 = 2048` material points, periodic
//! in `x`, free surfaces in `y` and `z` with asymmetric `y` padding) under
//! `PeriStatePlugin` + `PeriPoroPlugin` + `VelocityVerletPlugin` with:
//! - non-uniform 3-D initial pore pressure `p(x, y, z, 0)` with steep gradients
//!   across `x = L_x / 2` and `y = 7.5 mm`;
//! - smooth 3-D non-affine displacement and velocity perturbations;
//! - strain-dependent exponential permeability (`k(theta) = k0 * exp(beta_k * theta)`)
//!   so both `#[forward]` columns of `PeriPoroAtom` (`pore_pressure` and
//!   `mobility`) vary dynamically in space and time across every MPI rank
//!   boundary;
//! - global `build_poro_mobility_norm` bulk discrete-moment reduction across
//!   asymmetric rank partitions (`2x2x1` splits `y` into 7 vs 9 lattice layers).
//!
//! Companion `sweep.py` executes this binary at `1x1x1`, `2x1x1`, `2x2x1`, and
//! `2x2x2` MPI decompositions for both `undrained_explicit` and
//! `fixed_stress_implicit` coupling schemes (at `beta = 2.0 > 1`, above the
//! drained-split ceiling) and both `surface_correction = "energy"` and
//! `surface_correction = "directional"`, with a superposed rigid-body drift
//! velocity that drives cross-rank particle migration across `x`, `y`, and `z`
//! rank boundaries, and verifies exact atom/tag/family identity, global linear
//! momentum conservation, trajectory invariants, and per-atom final-step
//! agreement of `pore_pressure`, `mobility`, `pressure_rate`, `theta`,
//! `surface_directional`, `pos`, `vel`, and `force` matched by global tag.

#![allow(clippy::unnecessary_cast)]

use std::collections::HashSet;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::peri_state::state_ghost_sync;
use peri_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct PoroMpiConfig {
    /// Smooth 3-D non-affine displacement amplitude [m].
    #[serde(default = "default_wave_disp")]
    wave_disp: f64,
    /// Smooth 3-D velocity amplitude [m/s].
    #[serde(default = "default_wave_vel")]
    wave_vel: f64,
    /// Uniform rigid-body drift velocity [m/s] superposed on the initial wave
    /// to drive cross-rank particle migration across x, y, and z rank boundaries.
    #[serde(default)]
    drift_vel: [f64; 3],
    /// Initial non-uniform pore-pressure amplitude [Pa].
    #[serde(default = "default_pressure_amp")]
    pressure_amp: f64,
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    #[serde(default)]
    state_dir: String,
}

fn default_wave_disp() -> f64 {
    1.0e-4
}
fn default_wave_vel() -> f64 {
    1.0
}
fn default_pressure_amp() -> f64 {
    1.0e5
}
fn default_sample_every() -> usize {
    20
}

impl Default for PoroMpiConfig {
    fn default() -> Self {
        Self {
            wave_disp: default_wave_disp(),
            wave_vel: default_wave_vel(),
            drift_vel: [0.0; 3],
            pressure_amp: default_pressure_amp(),
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

#[derive(Default)]
struct RunTracker {
    perturbed: bool,
    vel_compensated: bool,
    init_step: usize,
    total_steps: usize,
    setup_printed: bool,
    dumped: bool,
    initial_tags: HashSet<u32>,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriStatePlugin)
        .add_plugins(PeriPoroPlugin);

    let _cfg = Config::load::<PoroMpiConfig>(&mut app, "poro_mpi");
    app.add_resource(RunTracker::default());

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);

    // Perturb once after reference families and discrete mobility norm are built,
    // then sync updated positions and pressures to periodic/MPI ghosts before
    // peri_state_dilatation evaluates theta.
    app.add_update_system(
        apply_initial_fields
            .before("peri_state_dilatation")
            .label("poro_mpi_perturb"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        state_ghost_sync
            .after("poro_mpi_perturb")
            .before("peri_state_dilatation")
            .label("poro_mpi_perturb_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        compensate_initial_half_kick.before("peri_poro_darcy"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        sample_and_dump,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn set_timestep(
    mut atoms: ResMut<Atom>,
    run_config: Res<RunConfig>,
    mut tracker: ResMut<RunTracker>,
) {
    let stage = run_config.current_stage(0);
    if stage.dt > 0.0 {
        atoms.dt = stage.dt;
    }
    tracker.total_steps = stage.steps as usize;
}

fn apply_initial_fields(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<PoroMpiConfig>,
    comm: Res<CommResource>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.perturbed {
        return;
    }
    let bond_store = registry.expect::<BondStore>("apply_initial_fields");
    let nlocal = atoms.nlocal() as usize;
    let local_bonds: usize = if bond_store.bonds.len() >= nlocal {
        bond_store.bonds.iter().take(nlocal).map(Vec::len).sum()
    } else {
        0
    };
    let total_bonds = comm.all_reduce_sum_f64(local_bonds as f64);
    if total_bonds <= 0.0 {
        return;
    }

    let pd = registry.expect::<PeriAtom>("apply_initial_fields");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("apply_initial_fields");

    let lx = 0.016_f64;
    let ly = 0.016_f64;
    let lz = 0.008_f64;
    let a_u = cfg.wave_disp;
    let a_v = cfg.wave_vel;
    let a_p = cfg.pressure_amp;

    for i in 0..nlocal {
        let [rx, ry, rz] = pd.ref_pos[i];
        let sx = (2.0 * PI * rx / lx).sin();
        let cx = (2.0 * PI * rx / lx).cos();
        let sy = (PI * ry / ly).sin();
        let cy = (PI * ry / ly).cos();
        let sz = (PI * rz / lz).sin();
        let cz = (PI * rz / lz).cos();

        let ux = a_u * (sx * (0.6 + 0.4 * cy) + 0.25 * cx * sz);
        let uy = a_u * (0.7 * sy * (0.5 + 0.5 * cx) + 0.2 * sx * cz);
        let uz = a_u * (0.6 * sz * (0.5 + 0.5 * cy) + 0.15 * cx * sy);

        atoms.pos[i][0] = (rx + ux) as Real;
        atoms.pos[i][1] = (ry + uy) as Real;
        atoms.pos[i][2] = (rz + uz) as Real;

        atoms.vel[i][0] = (a_v * cx * (0.7 + 0.3 * sy)) as Real;
        atoms.vel[i][1] = (a_v * 0.6 * cy * (0.6 + 0.4 * sx)) as Real;
        atoms.vel[i][2] = (a_v * 0.5 * cz * (0.5 + 0.5 * cx)) as Real;

        // Smooth 3-D initial pore pressure with strong gradients across
        // x = L_x/2 and y = L_y/2 so every rank boundary carries non-zero flux.
        let p0 = a_p * (1.0 + 0.7 * sx * (0.6 + 0.4 * cy) + 0.5 * cy * (0.5 + 0.5 * cz) + 0.3 * cx * sy);
        poro.pore_pressure[i] = p0;
        poro.prev_pressure[i] = p0;
    }

    // Remove any net linear momentum from the initial velocity field.
    let mut local_p = [0.0f64; 3];
    let mut local_m = 0.0f64;
    for i in 0..nlocal {
        let m = atoms.mass[i] as f64;
        local_m += m;
        local_p[0] += m * atoms.vel[i][0] as f64;
        local_p[1] += m * atoms.vel[i][1] as f64;
        local_p[2] += m * atoms.vel[i][2] as f64;
    }
    let total_m = comm.all_reduce_sum_f64(local_m);
    let v_cm = [
        comm.all_reduce_sum_f64(local_p[0]) / total_m,
        comm.all_reduce_sum_f64(local_p[1]) / total_m,
        comm.all_reduce_sum_f64(local_p[2]) / total_m,
    ];
    for i in 0..nlocal {
        atoms.vel[i][0] += (cfg.drift_vel[0] - v_cm[0]) as Real;
        atoms.vel[i][1] += (cfg.drift_vel[1] - v_cm[1]) as Real;
        atoms.vel[i][2] += (cfg.drift_vel[2] - v_cm[2]) as Real;
    }

    tracker.initial_tags = atoms.tag[..nlocal].iter().copied().collect();
    tracker.perturbed = true;
    tracker.init_step = run_state.total_cycle;
}

fn compensate_initial_half_kick(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed || tracker.vel_compensated {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let half_dt = 0.5 * atoms.dt;
    for i in 0..nlocal {
        let inv_m = 1.0 / (atoms.mass[i] as f64);
        atoms.vel[i][0] -= (half_dt * atoms.force[i][0] as f64 * inv_m) as Real;
        atoms.vel[i][1] -= (half_dt * atoms.force[i][1] as f64 * inv_m) as Real;
        atoms.vel[i][2] -= (half_dt * atoms.force[i][2] as f64 * inv_m) as Real;
    }
    // Seed prev_theta = theta on step 0 so the first Darcy step sees d(theta)/dt = 0.
    let st = registry.expect::<PeriStateAtom>("compensate_initial_half_kick");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("compensate_initial_half_kick");
    for i in 0..nlocal {
        poro.prev_theta[i] = st.theta[i];
    }
    tracker.vel_compensated = true;
}

#[allow(clippy::too_many_arguments)]
fn sample_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    comm: Res<CommResource>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<PoroMpiConfig>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed {
        return;
    }
    let step = run_state.total_cycle - tracker.init_step;
    let nlocal = atoms.nlocal() as usize;

    let pd = registry.expect::<PeriAtom>("sample_and_dump");
    let st = registry.expect::<PeriStateAtom>("sample_and_dump");
    let poro = registry.expect::<PeriPoroAtom>("sample_and_dump");
    let bond_store = registry.expect::<BondStore>("sample_and_dump");

    if !tracker.setup_printed {
        let local_bonds: usize = if bond_store.bonds.len() >= nlocal {
            bond_store.bonds.iter().take(nlocal).map(Vec::len).sum()
        } else {
            0
        };
        let total_atoms = comm.all_reduce_sum_f64(nlocal as f64).round() as usize;
        let total_bonds = comm.all_reduce_sum_f64(local_bonds as f64).round() as usize;
        let j_ref = poro.reference_moment.first().copied().unwrap_or(0.0);
        let j_max = -comm.all_reduce_min_f64(-j_ref);
        if comm.rank() == 0 {
            println!(
                "SETUP ranks={} total_atoms={} family_entries={} sc={:?} scheme={:?} j_bulk={:.17e}",
                comm.size(),
                total_atoms,
                total_bonds,
                state_cfg.surface_correction,
                poro_cfg.coupling_scheme,
                j_max
            );
        }
        tracker.setup_printed = true;
    }

    let is_final = run_state.total_cycle + 1 >= tracker.total_steps;
    let should_sample = step == 0 || step % cfg.sample_every == 0 || is_final;

    if should_sample {
        let mut ke_loc = 0.0f64;
        let mut px_loc = 0.0f64;
        let mut py_loc = 0.0f64;
        let mut pz_loc = 0.0f64;
        let mut f_sq_loc = 0.0f64;
        let mut th_sq_loc = 0.0f64;
        let mut p_sq_loc = 0.0f64;
        let mut mob_sq_loc = 0.0f64;
        let mut dpdt_sq_loc = 0.0f64;
        let mut mob_min_loc = f64::INFINITY;
        let mut mob_max_loc = f64::NEG_INFINITY;
        let mut all_finite_loc = 1.0f64;
        let mut local_migrated = 0.0f64;

        for i in 0..nlocal {
            if !tracker.initial_tags.contains(&atoms.tag[i]) {
                local_migrated += 1.0;
            }
            let m = atoms.mass[i] as f64;
            let vx = atoms.vel[i][0] as f64;
            let vy = atoms.vel[i][1] as f64;
            let vz = atoms.vel[i][2] as f64;
            let fx = atoms.force[i][0] as f64;
            let fy = atoms.force[i][1] as f64;
            let fz = atoms.force[i][2] as f64;
            let th = st.theta[i];
            let sdir = st.surface_directional[i];
            let p = poro.pore_pressure[i];
            let mob = poro.mobility[i];
            let dpdt = poro.pressure_rate[i];

            if !(vx.is_finite()
                && vy.is_finite()
                && vz.is_finite()
                && fx.is_finite()
                && fy.is_finite()
                && fz.is_finite()
                && th.is_finite()
                && sdir[0].is_finite()
                && sdir[1].is_finite()
                && sdir[2].is_finite()
                && p.is_finite()
                && mob.is_finite()
                && dpdt.is_finite())
            {
                all_finite_loc = 0.0;
            }

            ke_loc += 0.5 * m * (vx * vx + vy * vy + vz * vz);
            px_loc += m * vx;
            py_loc += m * vy;
            pz_loc += m * vz;
            f_sq_loc += fx * fx + fy * fy + fz * fz;
            th_sq_loc += th * th;
            p_sq_loc += p * p;
            mob_sq_loc += mob * mob;
            dpdt_sq_loc += dpdt * dpdt;
            mob_min_loc = mob_min_loc.min(mob);
            mob_max_loc = mob_max_loc.max(mob);
        }

        let ke = comm.all_reduce_sum_f64(ke_loc);
        let px = comm.all_reduce_sum_f64(px_loc);
        let py = comm.all_reduce_sum_f64(py_loc);
        let pz = comm.all_reduce_sum_f64(pz_loc);
        let f_l2 = comm.all_reduce_sum_f64(f_sq_loc).sqrt();
        let th_l2 = comm.all_reduce_sum_f64(th_sq_loc).sqrt();
        let p_l2 = comm.all_reduce_sum_f64(p_sq_loc).sqrt();
        let mob_l2 = comm.all_reduce_sum_f64(mob_sq_loc).sqrt();
        let dpdt_l2 = comm.all_reduce_sum_f64(dpdt_sq_loc).sqrt();
        let mob_min = comm.all_reduce_min_f64(mob_min_loc);
        let mob_max = -comm.all_reduce_min_f64(-mob_max_loc);
        let all_finite = comm.all_reduce_min_f64(all_finite_loc) > 0.5;
        let n_migrated = comm.all_reduce_sum_f64(local_migrated).round() as usize;

        if comm.rank() == 0 {
            println!(
                "SAMPLE step={step} n_migrated={n_migrated} ke={ke:.17e} px={px:.17e} py={py:.17e} pz={pz:.17e} f_l2={f_l2:.17e} th_l2={th_l2:.17e} p_l2={p_l2:.17e} mob_l2={mob_l2:.17e} dpdt_l2={dpdt_l2:.17e} mob_min={mob_min:.17e} mob_max={mob_max:.17e} all_finite={all_finite}"
            );
        }
    }

    if is_final && !tracker.dumped {
        if !cfg.state_dir.is_empty() {
            let dir = Path::new(&cfg.state_dir);
            fs::create_dir_all(dir).expect("create state_dir");
            let path = dir.join(format!("state_r{}.csv", comm.rank()));
            let file = File::create(&path).expect("create state csv");
            let mut w = BufWriter::new(file);
            writeln!(
                w,
                "tag,rx,ry,rz,x,y,z,vx,vy,vz,fx,fy,fz,theta,sdir_x,sdir_y,sdir_z,pore_pressure,mobility,pressure_rate"
            )
            .unwrap();
            for i in 0..nlocal {
                let sdir = st.surface_directional[i];
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    atoms.tag[i],
                    pd.ref_pos[i][0],
                    pd.ref_pos[i][1],
                    pd.ref_pos[i][2],
                    atoms.pos[i][0],
                    atoms.pos[i][1],
                    atoms.pos[i][2],
                    atoms.vel[i][0],
                    atoms.vel[i][1],
                    atoms.vel[i][2],
                    atoms.force[i][0],
                    atoms.force[i][1],
                    atoms.force[i][2],
                    st.theta[i],
                    sdir[0],
                    sdir[1],
                    sdir[2],
                    poro.pore_pressure[i],
                    poro.mobility[i],
                    poro.pressure_rate[i],
                )
                .unwrap();
            }
            w.flush().unwrap();
        }
        if comm.rank() == 0 {
            println!("MPI_INVARIANCE_DONE step={step}");
        }
        tracker.dumped = true;
    }
}
