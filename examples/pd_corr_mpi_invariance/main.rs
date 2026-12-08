//! MPI decomposition invariance verification for correspondence peridynamics
//! (`soil_peri_corr`).
//!
//! Runs a 3-D periodic cubic lattice under stabilised compressible neo-Hookean
//! correspondence dynamics (`PeriCorrPlugin` + `VelocityVerletPlugin`) with a
//! coupled 3-D non-affine wave and checkerboard perturbation. Because the
//! perturbation is non-affine and multi-axis, every rank boundary exchanges
//! non-trivial `PeriCorrAtom` halo fields (`def_grad`, `pk_inv`, `ref_pos`,
//! `valid`) at every timestep for both correspondence (`T_corr`) and
//! Littlewood-style stabilisation (`T_stab`) force evaluation.
//!
//! The companion `sweep.py` executes this same binary at `1x1x1`, `2x1x1`, and
//! `2x2x1` MPI decompositions and compares both the global rank-reduced
//! trajectories and the full per-atom final state (matched by global tag).

use std::f64::consts::PI;
use std::io::Write;

use soil_peri_core::prelude::*;
use soil_peri_corr::tensor::{frob, identity, sub};
use soil_peri_corr::{corr_ghost_sync, flat_to_mat3, CorrConfig, PeriCorrAtom, PeriCorrPlugin};
use soil_peri_test_utils::{
    checkerboard_sign, compensate_initial_half_kick, lattice_index,
    summarize_and_reduce_kinematics, write_rank_state_csv, MpiInvarianceConfig, MpiRunTracker,
};

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin)
        .add_plugins(SyncTimestepPlugin);

    let _cfg = Config::load::<MpiInvarianceConfig>(&mut app, "mpi_invariance");
    app.add_resource(MpiRunTracker::default());

    // Perturb once after build_corr_families builds the reference family on the
    // undeformed lattice, then forward updated positions to periodic/MPI ghosts
    // before peri_corr_kinematics evaluates F.
    app.add_update_system(
        apply_initial_perturbation
            .before("peri_corr_kinematics")
            .label("mpi_inv_perturb"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        corr_ghost_sync
            .after("mpi_inv_perturb")
            .before("peri_corr_kinematics")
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

#[inline]
fn is_invalid_seed_cell(idx: [i64; 3]) -> bool {
    let [ix, iy, iz] = idx;
    // 12 deterministic points adjacent to the x = L/2 (ix = 7), y = L/2 (iy = 7),
    // and z = L/2 (iz = 7) rank-split planes on the 16x16x16 lattice.
    (ix == 7 && (3..5).contains(&iy) && (3..5).contains(&iz))
        || (iy == 7 && (11..13).contains(&ix) && (3..5).contains(&iz))
        || (iz == 7 && (3..5).contains(&ix) && (11..13).contains(&iy))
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
        let corr = registry.expect::<PeriCorrAtom>("apply_initial_perturbation");
        if !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
            return;
        }
    }

    let pd = registry.expect::<PeriAtom>("apply_initial_perturbation");
    let mut bond_store = registry.expect_mut::<BondStore>("apply_initial_perturbation");
    let dx = cell_spacing(pd.volume[0]);
    let kx = 2.0 * PI / domain.size[0];
    let ky = 2.0 * PI / domain.size[1];
    let kz = 2.0 * PI / domain.size[2];

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let idx = lattice_index(x0, domain.boundaries_low, dx);
        let sgn = checkerboard_sign(x0, domain.boundaries_low, dx);
        let xr = x0[0] - domain.boundaries_low[0];
        let yr = x0[1] - domain.boundaries_low[1];
        let zr = x0[2] - domain.boundaries_low[2];

        let ux = cfg.wave_disp * (kx * xr).sin() * (1.0 + 0.35 * (ky * yr).cos())
            + cfg.hourglass_disp * sgn;
        let uy = cfg.wave_disp * 0.8 * (ky * yr).sin() * (1.0 + 0.35 * (kx * xr).cos())
            - 0.5 * cfg.hourglass_disp * sgn;
        let uz = cfg.wave_disp * 0.5 * (kz * zr).sin() * (kx * xr).cos();

        let vx = cfg.drift_vel[0]
            + cfg.wave_vel * (kx * xr).cos() * (ky * yr).sin()
            + cfg.hourglass_vel * sgn;
        let vy = cfg.drift_vel[1]
            + cfg.wave_vel * 0.75 * (kx * xr).sin() * (ky * yr).cos()
            - 0.5 * cfg.hourglass_vel * sgn;
        let vz = cfg.drift_vel[2] + cfg.wave_vel * 0.5 * (kz * zr).cos() * (ky * yr).sin();

        atoms.pos[i] = [x0[0] + ux, x0[1] + uy, x0[2] + uz];
        atoms.vel[i] = [vx, vy, vz];

        if cfg.invalid_seed_bands && is_invalid_seed_cell(idx) && i < bond_store.bonds.len() {
            // Sever only this point's outgoing bonds so F_i = 0 => det(F_i) = 0 => valid[i] = 0.0
            // while cross-rank neighbours still carry intact bonds to i and must take the
            // `corr.valid[j] <= 0.0` ghost branch in `corr_force_on_point`.
            for b in &mut bond_store.bonds[i] {
                b.bond_type = 1;
            }
        }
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
    corr_cfg: Res<CorrConfig>,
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
    let corr = registry.expect::<PeriCorrAtom>("sample_and_dump");
    let bond_store = registry.expect::<BondStore>("sample_and_dump");
    let box_size = domain.size;
    let id = identity();

    let kin = summarize_and_reduce_kinematics(
        &atoms,
        &bond_store,
        &domain,
        &comm,
        &tracker.initial_tags,
        |i| corr.ref_pos[i],
    );

    let mut local_valid = 0.0f64;
    let mut local_f_dev_sq = 0.0f64;
    let mut local_pk_inv_sq = 0.0f64;
    let mut local_nonfinite = 0.0f64;

    for i in 0..nlocal {
        if corr.valid[i] > 0.5 {
            local_valid += 1.0;
        }
        let f_mat = flat_to_mat3(&corr.def_grad[i]);
        let fd = frob(&sub(&f_mat, &id));
        let pk_mat = flat_to_mat3(&corr.pk_inv[i]);
        let pk = frob(&pk_mat);
        if !(fd.is_finite() && pk.is_finite()) {
            local_nonfinite += 1.0;
        }
        local_f_dev_sq += fd * fd;
        local_pk_inv_sq += pk * pk;
    }

    let n_valid = comm.all_reduce_sum_f64(local_valid);
    let f_dev_l2 = comm.all_reduce_sum_f64(local_f_dev_sq).sqrt();
    let pk_inv_l2 = comm.all_reduce_sum_f64(local_pk_inv_sq).sqrt();
    let all_finite = kin.all_finite && comm.all_reduce_sum_f64(local_nonfinite) == 0.0;

    let t = (sample.rel_step as f64) * atoms.dt;

    if sample.is_first && !tracker.setup_printed {
        tracker.setup_printed = true;
        let dx = if nlocal > 0 {
            cell_spacing(pd.volume[0])
        } else {
            0.0
        };
        if comm.rank() == 0 {
            println!(
                "SETUP ranks={} n_atoms={:.0} family_entries={:.0} n_valid={:.0} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} g={:.17e} dt={:.17e} steps={}",
                comm.size(),
                kin.n_atoms,
                kin.family_entries,
                n_valid,
                dx,
                table.horizon,
                box_size[0],
                box_size[1],
                box_size[2],
                corr_cfg.stabilisation_coeff,
                atoms.dt,
                sample.total_steps,
            );
        }
    }

    if comm.rank() == 0 {
        println!(
            "SAMPLE step={} t={:.17e} n_atoms={:.0} n_valid={:.0} n_migrated={:.0} ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} f_dev_l2={:.17e} pk_inv_l2={:.17e} force_l2={:.17e} max_disp={:.17e} all_finite={}",
            sample.rel_step,
            t,
            kin.n_atoms,
            n_valid,
            kin.n_migrated,
            kin.ke,
            kin.momentum[0],
            kin.momentum[1],
            kin.momentum[2],
            f_dev_l2,
            pk_inv_l2,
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
            "tag,x,y,z,vx,vy,vz,fx,fy,fz,rx,ry,rz,valid,shape_trace,k0,k1,k2,k3,k4,k5,k6,k7,k8,f0,f1,f2,f3,f4,f5,f6,f7,f8,p0,p1,p2,p3,p4,p5,p6,p7,p8",
            nlocal,
            |w, i| {
                let tag = atoms.tag[i];
                let p = atoms.pos[i];
                let v = atoms.vel[i];
                let f = atoms.force[i];
                let r = corr.ref_pos[i];
                let val = corr.valid[i];
                let st = corr.shape_trace[i];
                let ki = corr.k_inv[i];
                let dg = corr.def_grad[i];
                let pk = corr.pk_inv[i];
                writeln!(
                    w,
                    "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                    tag,
                    p[0], p[1], p[2],
                    v[0], v[1], v[2],
                    f[0], f[1], f[2],
                    r[0], r[1], r[2],
                    val,
                    st,
                    ki[0], ki[1], ki[2], ki[3], ki[4], ki[5], ki[6], ki[7], ki[8],
                    dg[0], dg[1], dg[2], dg[3], dg[4], dg[5], dg[6], dg[7], dg[8],
                    pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8],
                )
            },
        )
        .expect("write per-rank state CSV");
    }
}
