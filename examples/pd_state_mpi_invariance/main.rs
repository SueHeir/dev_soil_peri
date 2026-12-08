//! MPI decomposition invariance verification for ordinary state-based
//! peridynamics (`soil_peri_state`).
//!
//! Runs a 3-D elastic prism (periodic in `x`, free surfaces in `y` and `z`)
//! under linear peridynamic solid (LPS) dynamics (`PeriStatePlugin` +
//! `VelocityVerletPlugin`, `nu = 0.30 != 1/4`) with a smooth coupled 3-D
//! non-affine displacement and velocity perturbation.
//!
//! Because `nu != 1/4` (`3K - 5mu != 0`) and `y`/`z` are free surfaces:
//! - `theta` varies spatially and drives the dilatational force state across
//!   every rank boundary via `state_ghost_sync`;
//! - `weighted_volume` (`discrete` mode) and `surface_dilatation` (`analytic`
//!   mode) plus `surface_deviatoric` (both modes) vary across the free-surface
//!   skin and are forwarded across rank boundaries;
//! - the discrete-bulk surface-correction reductions (`m_max`, `dil_sum`,
//!   `dev_sum`, `count`) run across asymmetric rank partitions (`2x2x1` splits
//!   `y` into 7 vs 9 lattice layers).
//!
//! The companion `sweep.py` executes this same binary at `1x1x1`, `2x1x1`, and
//! `2x2x1` MPI decompositions for both `weighted_volume = "discrete"` and
//! `weighted_volume = "analytic"` and compares both global rank-reduced
//! trajectories and full per-atom final state (matched by global tag).

use std::f64::consts::PI;
use std::io::Write;

use soil_peri_core::soil_peri_state::state_ghost_sync;
use soil_peri_core::prelude::*;
use soil_peri_test_utils::{
    compensate_initial_half_kick, reduce_max_f64, summarize_and_reduce_kinematics,
    write_rank_state_csv, MpiInvarianceConfig, MpiRunTracker,
};

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriStatePlugin)
        .add_plugins(SyncTimestepPlugin);

    let _cfg = Config::load::<MpiInvarianceConfig>(&mut app, "mpi_invariance");
    app.add_resource(MpiRunTracker::default());

    // Perturb once after build_state_families builds the reference family and
    // surface-correction factors on the undeformed lattice, then forward updated
    // positions to periodic/MPI ghosts before peri_state_dilatation evaluates theta.
    app.add_update_system(
        apply_initial_perturbation
            .before("peri_state_dilatation")
            .label("mpi_inv_perturb"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        state_ghost_sync
            .after("mpi_inv_perturb")
            .before("peri_state_dilatation")
            .label("mpi_inv_perturb_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    // Cancel step-0 FinalIntegration's +0.5*dt*a(0) kick so step 0 ends at
    // exact (x(0), v(0), f(0)).
    app.add_update_system(
        compensate_initial_half_kick,
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        sample_and_dump,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn apply_initial_perturbation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<MpiInvarianceConfig>,
    run_state: Res<RunState>,
    mut tracker: ResMut<MpiRunTracker>,
) {
    if tracker.perturbed {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    {
        let st = registry.expect::<PeriStateAtom>("apply_initial_perturbation");
        if !st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
            return;
        }
    }

    let pd = registry.expect::<PeriAtom>("apply_initial_perturbation");
    // Fixed reference wavelengths tied to the lattice extent [0, 0.016]^3,
    // so the initial condition is an identical function of reference coordinate across all ranks.
    let kx = 2.0 * PI / domain.size[0];
    let ky = 2.0 * PI / 0.016;
    let kz = 2.0 * PI / 0.016;

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let xr = x0[0] - domain.boundaries_low[0];
        let yr = x0[1];
        let zr = x0[2];

        let ux = cfg.wave_disp * (kx * xr).sin() * (1.0 + 0.35 * (ky * yr).cos());
        let uy = cfg.wave_disp * 0.8 * (ky * yr).sin() * (1.0 + 0.35 * (kx * xr).cos());
        let uz = cfg.wave_disp * 0.5 * (kz * zr).sin() * (1.0 + 0.30 * (kx * xr).cos());

        let vx = cfg.drift_vel[0] + cfg.wave_vel * (kx * xr).cos() * (ky * yr).sin();
        let vy = cfg.drift_vel[1] + cfg.wave_vel * 0.75 * (kx * xr).sin() * (ky * yr).cos();
        let vz = cfg.drift_vel[2] + cfg.wave_vel * 0.5 * (kz * zr).cos() * (ky * yr).sin();

        atoms.pos[i] = [x0[0] + ux, x0[1] + uy, x0[2] + uz];
        atoms.vel[i] = [vx, vy, vz];
    }

    tracker.record_initial_tags(&atoms);

    tracker.perturbed = true;
    tracker.init_step = run_state.total_cycle;
}

#[allow(clippy::too_many_arguments)]
fn sample_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    cfg: Res<MpiInvarianceConfig>,
    domain: Res<Domain>,
    run_config: Res<RunConfig>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<MpiRunTracker>,
) {
    if !tracker.perturbed || !tracker.vel_compensated {
        return;
    }

    let Some(sample) = tracker.should_sample(&run_config, &run_state, cfg.sample_every) else {
        return;
    };

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("sample_and_dump");
    let st = registry.expect::<PeriStateAtom>("sample_and_dump");
    let bond_store = registry.expect::<BondStore>("sample_and_dump");
    let box_size = domain.size;

    let kin = summarize_and_reduce_kinematics(
        &atoms,
        &bond_store,
        &domain,
        &comm,
        &tracker.initial_tags,
        |i| pd.ref_pos[i],
    );

    let mut local_theta_sq = 0.0f64;
    let mut local_nonfinite = 0.0f64;
    let mut local_n_interior = 0.0f64;
    let mut local_m_min = f64::INFINITY;
    let mut local_m_max = 0.0f64;
    let mut local_gdil_min = f64::INFINITY;
    let mut local_gdil_max = 0.0f64;
    let mut local_gdev_min = f64::INFINITY;
    let mut local_gdev_max = 0.0f64;
    let mut local_sdir_min = f64::INFINITY;
    let mut local_sdir_max = 0.0f64;

    for i in 0..nlocal {
        let m_i = st.weighted_volume[i];
        let gdil = st.surface_dilatation[i];
        let gdev = st.surface_deviatoric[i];
        let sdir = st.surface_directional[i];
        let theta = st.theta[i];
        let is_interior = match state_cfg.surface_correction {
            SurfaceCorrection::Directional => {
                (sdir[0] - 1.0).abs() <= 1.0e-9
                    && (sdir[1] - 1.0).abs() <= 1.0e-9
                    && (sdir[2] - 1.0).abs() <= 1.0e-9
            }
            _ => (gdil - 1.0).abs() <= 1.0e-9 && (gdev - 1.0).abs() <= 1.0e-9,
        };
        if is_interior {
            local_n_interior += 1.0;
        }
        local_m_min = local_m_min.min(m_i);
        local_m_max = local_m_max.max(m_i);
        local_gdil_min = local_gdil_min.min(gdil);
        local_gdil_max = local_gdil_max.max(gdil);
        local_gdev_min = local_gdev_min.min(gdev);
        local_gdev_max = local_gdev_max.max(gdev);
        for &c_a in &sdir {
            local_sdir_min = local_sdir_min.min(c_a);
            local_sdir_max = local_sdir_max.max(c_a);
            if !c_a.is_finite() {
                local_nonfinite += 1.0;
            }
        }
        if !(theta.is_finite() && m_i.is_finite() && gdil.is_finite() && gdev.is_finite()) {
            local_nonfinite += 1.0;
        }
        local_theta_sq += theta * theta;
    }

    let n_interior = comm.all_reduce_sum_f64(local_n_interior);
    let theta_l2 = comm.all_reduce_sum_f64(local_theta_sq).sqrt();
    let all_finite = kin.all_finite && comm.all_reduce_sum_f64(local_nonfinite) == 0.0;

    let m_min = comm.all_reduce_min_f64(local_m_min);
    let m_max = reduce_max_f64(&comm, local_m_max);
    let gdil_min = comm.all_reduce_min_f64(local_gdil_min);
    let gdil_max = reduce_max_f64(&comm, local_gdil_max);
    let gdev_min = comm.all_reduce_min_f64(local_gdev_min);
    let gdev_max = reduce_max_f64(&comm, local_gdev_max);
    let sdir_min = comm.all_reduce_min_f64(local_sdir_min);
    let sdir_max = reduce_max_f64(&comm, local_sdir_max);

    let t = (sample.rel_step as f64) * atoms.dt;

    if sample.is_first && !tracker.setup_printed {
        tracker.setup_printed = true;
        let dx = if nlocal > 0 {
            cell_spacing(pd.volume[0])
        } else {
            0.0
        };
        let wv_mode = match state_cfg.weighted_volume {
            WeightedVolumeMode::Discrete => "discrete",
            WeightedVolumeMode::Analytic => "analytic",
        };
        let sc_mode = match state_cfg.surface_correction {
            SurfaceCorrection::None => "none",
            SurfaceCorrection::Energy => "energy",
            SurfaceCorrection::Directional => "directional",
        };
        if comm.rank() == 0 {
            println!(
                "SETUP ranks={} n_atoms={:.0} ntypes={} family_entries={:.0} n_interior={:.0} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} wv_mode={} sc_mode={} m_min={:.17e} m_max={:.17e} gdil_min={:.17e} gdil_max={:.17e} gdev_min={:.17e} gdev_max={:.17e} sdir_min={:.17e} sdir_max={:.17e} dt={:.17e} steps={}",
                comm.size(),
                kin.n_atoms,
                table.materials.len(),
                kin.family_entries,
                n_interior,
                dx,
                table.horizon,
                box_size[0],
                box_size[1],
                box_size[2],
                wv_mode,
                sc_mode,
                m_min,
                m_max,
                gdil_min,
                gdil_max,
                gdev_min,
                gdev_max,
                sdir_min,
                sdir_max,
                atoms.dt,
                sample.total_steps,
            );
        }
    }

    if comm.rank() == 0 {
        println!(
            "SAMPLE step={} t={:.17e} n_atoms={:.0} n_migrated={:.0} ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} theta_l2={:.17e} force_l2={:.17e} max_disp={:.17e} all_finite={}",
            sample.rel_step,
            t,
            kin.n_atoms,
            kin.n_migrated,
            kin.ke,
            kin.momentum[0],
            kin.momentum[1],
            kin.momentum[2],
            theta_l2,
            kin.force_l2,
            kin.max_disp,
            all_finite,
        );
    }

    if sample.is_last && !tracker.dumped && !cfg.state_dir.is_empty() {
        tracker.dumped = true;
        write_rank_state_csv(
            &cfg.state_dir,
            comm.rank(),
            "tag,atom_type,x,y,z,vx,vy,vz,fx,fy,fz,theta,weighted_volume,surface_dilatation,surface_deviatoric,sdir_x,sdir_y,sdir_z",
            nlocal,
            |w, i| {
                let tag = atoms.tag[i];
                let atype = atoms.atom_type[i];
                let p = atoms.pos[i];
                let v = atoms.vel[i];
                let f = atoms.force[i];
                let sdir = st.surface_directional[i];
                writeln!(
                    w,
                    "{},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    tag,
                    atype,
                    p[0], p[1], p[2],
                    v[0], v[1], v[2],
                    f[0], f[1], f[2],
                    st.theta[i],
                    st.weighted_volume[i],
                    st.surface_dilatation[i],
                    st.surface_deviatoric[i],
                    sdir[0], sdir[1], sdir[2],
                )
            },
        )
        .expect("write per-rank state CSV");
    }
}
