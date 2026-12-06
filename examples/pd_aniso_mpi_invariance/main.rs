//! 1/2/4/8-rank MPI decomposition invariance verification for spatially varying
//! anisotropic peridynamic direction fields (`peri_aniso` and `peri_corr`).
//!
//! Supports three modes selected by `[mpi_invariance].mode`:
//! - `"aniso_bond"`: direction-dependent bond-based peridynamics
//!   (`PeriAnisoPlugin`, smooth micromodulus law) with a spatially varying 3-D
//!   `PeriAnisoAtom::direction` field, forwarded `PeriAnisoAtom::ref_pos`, and
//!   cross-rank particle migration across x, y, and z rank boundaries.
//! - `"corr_ti"`: 5-constant transversely isotropic correspondence peridynamics
//!   (`PeriCorrPlugin` + `[peri_corr.transversely_isotropic]`, stabilised) with
//!   a spatially varying 3-D `PeriCorrAtom::direction` field, forwarded
//!   `def_grad`/`pk_inv`/`ref_pos`/`valid`, and cross-rank particle migration
//!   across x, y, and z rank boundaries.
//! - `"corr_ortho"`: 9-constant orthotropic correspondence peridynamics
//!   (`PeriCorrPlugin` + built-in `law = "orthotropic"`, stabilised) with a
//!   spatially varying 3-D orthonormal frame field `(d1(X), d2(X))` stored in
//!   `PeriCorrAtom::direction` and `PeriCorrAtom::direction2`, gating `#[forward]`
//!   halo exchange and cross-rank migration across x, y, and z rank boundaries.
//!
//! The companion `sweep.py` executes all three modes at `1x1x1`, `2x1x1`,
//! `2x2x1`, and `2x2x2` (8-rank z-split) MPI decompositions and compares both
//! global rank-reduced trajectories and full per-atom final state matched by
//! global tag.

use std::collections::HashSet;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::peri_aniso::{
    aniso_direction_ghost_sync, set_direction_field, PeriAnisoAtom, PeriAnisoPlugin,
};
use peri_core::prelude::*;
use peri_corr::tensor::{frob, identity, norm, sub};
use peri_corr::{
    corr_ghost_sync, flat_to_mat3, set_corr_direction_field, set_corr_frame_field, CorrConfig,
    CorrMaterialLaws, PeriCorrAtom, PeriCorrPlugin, ORTHOTROPIC_CONSTITUTIVE_LAW,
};
use serde::Deserialize;

/// The `[mpi_invariance]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
struct MpiInvarianceConfig {
    /// Mode: `"aniso_bond"` (peri_aniso), `"corr_ti"` (peri_corr TI), or
    /// `"corr_ortho"` (peri_corr built-in 9-constant orthotropic).
    #[serde(default = "default_mode")]
    mode: String,
    /// Smooth 3-D non-affine displacement amplitude [m].
    #[serde(default = "default_wave_disp")]
    wave_disp: f64,
    /// Smooth 3-D velocity amplitude [m/s].
    #[serde(default = "default_wave_vel")]
    wave_vel: f64,
    /// 3-D checkerboard displacement amplitude [m].
    #[serde(default = "default_hourglass_disp")]
    hourglass_disp: f64,
    /// 3-D checkerboard velocity amplitude [m/s].
    #[serde(default = "default_hourglass_vel")]
    hourglass_vel: f64,
    /// Uniform rigid-body drift velocity [m/s] superposed on the initial wave to
    /// drive cross-rank particle migration across x, y, and z rank boundaries.
    #[serde(default)]
    drift_vel: [f64; 3],
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    /// Empty string disables per-atom CSV output.
    #[serde(default)]
    state_dir: String,
}

fn default_mode() -> String {
    "aniso_bond".to_string()
}

fn default_wave_disp() -> f64 {
    1.5e-4
}

fn default_wave_vel() -> f64 {
    15.0
}

fn default_hourglass_disp() -> f64 {
    1.0e-5
}

fn default_hourglass_vel() -> f64 {
    5.0
}

fn default_sample_every() -> usize {
    20
}

impl Default for MpiInvarianceConfig {
    fn default() -> Self {
        Self {
            mode: default_mode(),
            wave_disp: default_wave_disp(),
            wave_vel: default_wave_vel(),
            hourglass_disp: default_hourglass_disp(),
            hourglass_vel: default_hourglass_vel(),
            drift_vel: [0.0; 3],
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

/// Runtime tracking state for exact t = 0 initialisation and final dump.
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
    app.add_plugins(CorePlugins);

    let cfg = Config::load::<MpiInvarianceConfig>(&mut app, "mpi_invariance");
    app.add_resource(RunTracker::default());
    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);

    match cfg.mode.as_str() {
        "aniso_bond" => {
            app.add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(VelocityVerletPlugin::new())
                .add_plugins(PeriAnisoPlugin);

            app.add_update_system(
                apply_initial_perturbation_aniso.label("mpi_inv_perturb"),
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                aniso_direction_ghost_sync
                    .after("mpi_inv_perturb")
                    .label("mpi_inv_perturb_ghost_sync"),
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                compensate_initial_half_kick,
                ParticleSimScheduleSet::PostForce,
            );
            app.add_update_system(
                sample_and_dump_aniso,
                ParticleSimScheduleSet::PostFinalIntegration,
            );
        }
        "corr_ti" | "corr_ortho" => {
            app.add_plugins(PeriAtomPlugin)
                .add_plugins(PeriLatticePlugin)
                .add_plugins(VelocityVerletPlugin::new())
                .add_plugins(PeriCorrPlugin);

            app.add_update_system(
                apply_initial_perturbation_corr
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
            app.add_update_system(
                compensate_initial_half_kick,
                ParticleSimScheduleSet::PostForce,
            );
            app.add_update_system(
                sample_and_dump_corr,
                ParticleSimScheduleSet::PostFinalIntegration,
            );
        }
        other => panic!(
            "unknown [mpi_invariance].mode '{other}'; expected 'aniso_bond', 'corr_ti', or 'corr_ortho'"
        ),
    }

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

/// Smooth 3-D periodic unit direction field `d(X)` varying across x, y, and z
/// rank boundaries.
#[inline]
fn direction_field(x0: [f64; 3], low: [f64; 3], size: [f64; 3]) -> [f64; 3] {
    let tx = 2.0 * PI * (x0[0] - low[0]) / size[0];
    let ty = 2.0 * PI * (x0[1] - low[1]) / size[1];
    let tz = 2.0 * PI * (x0[2] - low[2]) / size[2];
    let phi = tx + 0.65 * ty.sin() + 0.35 * tz.cos();
    let elev = 0.55 * tz.sin() * (0.7 + 0.3 * tx.cos()) + 0.25 * ty.cos();
    let ce = elev.cos();
    [ce * phi.cos(), ce * phi.sin(), elev.sin()]
}

/// Smooth 3-D periodic right-handed orthonormal frame field `(d1(X), d2(X))`
/// varying across x, y, and z rank boundaries, with an independent spatially
/// varying roll angle `psi(X)` around `d1(X)` so `d2(X)` is not a fixed
/// function of `d1(X)`.
#[inline]
fn frame_field(x0: [f64; 3], low: [f64; 3], size: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let tx = 2.0 * PI * (x0[0] - low[0]) / size[0];
    let ty = 2.0 * PI * (x0[1] - low[1]) / size[1];
    let tz = 2.0 * PI * (x0[2] - low[2]) / size[2];
    let phi = tx + 0.65 * ty.sin() + 0.35 * tz.cos();
    let elev = 0.55 * tz.sin() * (0.7 + 0.3 * tx.cos()) + 0.25 * ty.cos();
    let ce = elev.cos();
    let se = elev.sin();
    let cp = phi.cos();
    let sp = phi.sin();
    let d1 = [ce * cp, ce * sp, se];

    // Smooth tangent basis (u, v) orthogonal to d1 (|elev| <= 0.80 rad < pi/2).
    let u = [-sp, cp, 0.0];
    let v = [-se * cp, -se * sp, ce];

    let psi = ty + 0.70 * tz.sin() + 0.45 * tx.cos();
    let cpsi = psi.cos();
    let spsi = psi.sin();
    let d2 = [
        cpsi * u[0] + spsi * v[0],
        cpsi * u[1] + spsi * v[1],
        cpsi * u[2] + spsi * v[2],
    ];
    (d1, d2)
}

#[inline]
fn lattice_index(x0: [f64; 3], low: [f64; 3], dx: f64) -> [i64; 3] {
    [
        ((x0[0] - low[0]) / dx - 0.5).round() as i64,
        ((x0[1] - low[1]) / dx - 0.5).round() as i64,
        ((x0[2] - low[2]) / dx - 0.5).round() as i64,
    ]
}

#[inline]
fn checkerboard_sign(x0: [f64; 3], low: [f64; 3], dx: f64) -> f64 {
    let [ix, iy, iz] = lattice_index(x0, low, dx);
    if (ix + iy + iz).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn disp_min_image(
    pos: [f64; 3],
    ref_pos: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    let mut d = [
        pos[0] - ref_pos[0],
        pos[1] - ref_pos[1],
        pos[2] - ref_pos[2],
    ];
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

fn apply_wave_perturbation(
    atoms: &mut Atom,
    pd: &PeriAtom,
    domain: &Domain,
    cfg: &MpiInvarianceConfig,
    tracker: &mut RunTracker,
) {
    let nlocal = atoms.nlocal() as usize;
    let dx = cell_spacing(pd.volume[0]);
    let kx = 2.0 * PI / domain.size[0];
    let ky = 2.0 * PI / domain.size[1];
    let kz = 2.0 * PI / domain.size[2];

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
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
    }

    tracker.initial_tags.clear();
    for i in 0..nlocal {
        tracker.initial_tags.insert(atoms.tag[i]);
    }
}

fn apply_initial_perturbation_aniso(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<MpiInvarianceConfig>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.perturbed {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_initial_perturbation_aniso");
    let mut aniso = registry.expect_mut::<PeriAnisoAtom>("apply_initial_perturbation_aniso");
    if !aniso
        .surface_correction
        .iter()
        .take(nlocal)
        .any(|g| g[0] > 0.0)
    {
        return;
    }

    let low = domain.boundaries_low;
    let size = domain.size;
    set_direction_field(&atoms, &pd, &mut aniso, |x0| direction_field(x0, low, size));
    apply_wave_perturbation(&mut atoms, &pd, &domain, &cfg, &mut tracker);

    tracker.perturbed = true;
    tracker.init_step = run_state.total_cycle;
}

#[allow(clippy::too_many_arguments)]
fn apply_initial_perturbation_corr(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    corr_cfg: Res<CorrConfig>,
    corr_laws: Res<CorrMaterialLaws>,
    cfg: Res<MpiInvarianceConfig>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    if tracker.perturbed {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_initial_perturbation_corr");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("apply_initial_perturbation_corr");
    if !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
        return;
    }

    let low = domain.boundaries_low;
    let size = domain.size;
    if cfg.mode == "corr_ortho" {
        assert!(
            corr_cfg.transversely_isotropic.is_none(),
            "corr_ortho mode requires [peri_corr.transversely_isotropic] to be unset"
        );
        let mat_id = atoms.atom_type[0] as usize;
        assert_eq!(
            corr_laws.law_name(mat_id),
            ORTHOTROPIC_CONSTITUTIVE_LAW,
            "corr_ortho mode requires built-in law = \"orthotropic\""
        );
        set_corr_frame_field(&atoms, &pd, &mut corr, |x0| frame_field(x0, low, size));
    } else {
        set_corr_direction_field(&atoms, &pd, &mut corr, |x0| {
            direction_field(x0, low, size)
        });
    }
    apply_wave_perturbation(&mut atoms, &pd, &domain, &cfg, &mut tracker);

    tracker.perturbed = true;
    tracker.init_step = run_state.total_cycle;
}

fn compensate_initial_half_kick(mut atoms: ResMut<Atom>, mut tracker: ResMut<RunTracker>) {
    if !tracker.perturbed || tracker.vel_compensated {
        return;
    }
    let dt = atoms.dt;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let half_dt_over_m = 0.5 * dt * atoms.inv_mass[i];
        atoms.vel[i][0] -= half_dt_over_m * atoms.force[i][0];
        atoms.vel[i][1] -= half_dt_over_m * atoms.force[i][1];
        atoms.vel[i][2] -= half_dt_over_m * atoms.force[i][2];
    }
    tracker.vel_compensated = true;
}

#[allow(clippy::too_many_arguments)]
fn sample_and_dump_aniso(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<MpiInvarianceConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed || !tracker.vel_compensated {
        return;
    }

    let rel_step = run_state.total_cycle.saturating_sub(tracker.init_step);
    let sample_every = cfg.sample_every.max(1);
    let is_first = rel_step == 0;
    let is_last = run_state.total_cycle + 1 >= tracker.total_steps;

    if !(is_first || is_last || rel_step.is_multiple_of(sample_every)) {
        return;
    }

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("sample_and_dump_aniso");
    let aniso = registry.expect::<PeriAnisoAtom>("sample_and_dump_aniso");
    let bond_store = registry.expect::<BondStore>("sample_and_dump_aniso");
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    let mut local_ke = 0.0f64;
    let mut local_p = [0.0f64; 3];
    let mut local_force_sq = 0.0f64;
    let mut local_max_disp = 0.0f64;
    let mut local_nonfinite = 0.0f64;
    let mut local_family_entries = 0.0f64;
    let mut local_migrated = 0.0f64;

    for i in 0..nlocal {
        if !tracker.initial_tags.contains(&atoms.tag[i]) {
            local_migrated += 1.0;
        }
        if i < bond_store.bonds.len() {
            local_family_entries += bond_store.bonds[i].len() as f64;
        }

        let u = disp_min_image(atoms.pos[i], aniso.ref_pos[i], pflags, box_size);
        let v = atoms.vel[i];
        let f = atoms.force[i];
        let d = aniso.direction[i];
        local_max_disp = local_max_disp.max(norm(&u));

        let m = atoms.mass[i];
        local_ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for c in 0..3 {
            local_p[c] += m * v[c];
            if !(u[c].is_finite() && v[c].is_finite() && f[c].is_finite() && d[c].is_finite()) {
                local_nonfinite += 1.0;
            }
        }
        local_force_sq += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
    }

    let low = domain.boundaries_low;
    let nghost = atoms.len().saturating_sub(nlocal);
    let mut local_ghost_dir_err = 0.0f64;
    for j in nlocal..atoms.len() {
        let exp_d = direction_field(aniso.ref_pos[j], low, box_size);
        let dj = aniso.direction[j];
        let e1 = [dj[0] - exp_d[0], dj[1] - exp_d[1], dj[2] - exp_d[2]];
        local_ghost_dir_err = local_ghost_dir_err.max(norm(&e1));
        for &comp in &dj {
            if !comp.is_finite() {
                local_nonfinite += 1.0;
            }
        }
    }

    let n_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    let n_ghosts = comm.all_reduce_sum_f64(nghost as f64);
    let family_entries = comm.all_reduce_sum_f64(local_family_entries);
    let ke = comm.all_reduce_sum_f64(local_ke);
    let px = comm.all_reduce_sum_f64(local_p[0]);
    let py = comm.all_reduce_sum_f64(local_p[1]);
    let pz = comm.all_reduce_sum_f64(local_p[2]);
    let force_l2 = comm.all_reduce_sum_f64(local_force_sq).sqrt();
    let max_disp = -comm.all_reduce_min_f64(-local_max_disp);
    let n_migrated = comm.all_reduce_sum_f64(local_migrated);
    let ghost_dir_err = -comm.all_reduce_min_f64(-local_ghost_dir_err);
    let nonfinite = comm.all_reduce_sum_f64(local_nonfinite);
    let all_finite = nonfinite == 0.0;

    let t = (rel_step as f64) * atoms.dt;

    if is_first && !tracker.setup_printed {
        tracker.setup_printed = true;
        let dx = if nlocal > 0 {
            cell_spacing(pd.volume[0])
        } else {
            0.0
        };
        if comm.rank() == 0 {
            println!(
                "SETUP mode=aniso_bond ranks={} n_atoms={:.0} family_entries={:.0} n_valid={:.0} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} g=0.0 dt={:.17e} steps={}",
                comm.size(),
                n_atoms,
                family_entries,
                n_atoms,
                dx,
                table.horizon,
                box_size[0],
                box_size[1],
                box_size[2],
                atoms.dt,
                tracker.total_steps,
            );
        }
    }

    if comm.rank() == 0 {
        println!(
            "SAMPLE step={} t={:.17e} n_atoms={:.0} n_valid={:.0} n_migrated={:.0} n_ghosts={:.0} ghost_dir_err={:.17e} ghost_dir2_err=0.0 ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} f_dev_l2=0.0 pk_inv_l2=0.0 force_l2={:.17e} max_disp={:.17e} all_finite={}",
            rel_step,
            t,
            n_atoms,
            n_atoms,
            n_migrated,
            n_ghosts,
            ghost_dir_err,
            ke,
            px,
            py,
            pz,
            force_l2,
            max_disp,
            all_finite,
        );
    }

    if is_last && !tracker.dumped && !cfg.state_dir.is_empty() {
        tracker.dumped = true;
        let dir = Path::new(&cfg.state_dir);
        fs::create_dir_all(dir).expect("create state_dir for per-rank state dump");
        let path = dir.join(format!("state_r{}.csv", comm.rank()));
        let file = File::create(&path).expect("create per-rank state CSV");
        let mut w = BufWriter::new(file);
        writeln!(
            w,
            "tag,x,y,z,vx,vy,vz,fx,fy,fz,rx,ry,rz,dx,dy,dz,gx,gy,gz"
        )
        .expect("write CSV header");
        for i in 0..nlocal {
            let p = atoms.pos[i];
            let v = atoms.vel[i];
            let f = atoms.force[i];
            let r = aniso.ref_pos[i];
            let d = aniso.direction[i];
            let g = aniso.surface_correction[i];
            writeln!(
                w,
                "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                atoms.tag[i],
                p[0], p[1], p[2],
                v[0], v[1], v[2],
                f[0], f[1], f[2],
                r[0], r[1], r[2],
                d[0], d[1], d[2],
                g[0], g[1], g[2],
            )
            .expect("write CSV row");
        }
        w.flush().expect("flush state CSV");
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_and_dump_corr(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    corr_cfg: Res<CorrConfig>,
    cfg: Res<MpiInvarianceConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed || !tracker.vel_compensated {
        return;
    }

    let rel_step = run_state.total_cycle.saturating_sub(tracker.init_step);
    let sample_every = cfg.sample_every.max(1);
    let is_first = rel_step == 0;
    let is_last = run_state.total_cycle + 1 >= tracker.total_steps;

    if !(is_first || is_last || rel_step.is_multiple_of(sample_every)) {
        return;
    }

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("sample_and_dump_corr");
    let corr = registry.expect::<PeriCorrAtom>("sample_and_dump_corr");
    let bond_store = registry.expect::<BondStore>("sample_and_dump_corr");
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let id = identity();

    let mut local_valid = 0.0f64;
    let mut local_ke = 0.0f64;
    let mut local_p = [0.0f64; 3];
    let mut local_f_dev_sq = 0.0f64;
    let mut local_pk_inv_sq = 0.0f64;
    let mut local_force_sq = 0.0f64;
    let mut local_max_disp = 0.0f64;
    let mut local_nonfinite = 0.0f64;
    let mut local_family_entries = 0.0f64;
    let mut local_migrated = 0.0f64;

    for i in 0..nlocal {
        if !tracker.initial_tags.contains(&atoms.tag[i]) {
            local_migrated += 1.0;
        }
        if corr.valid[i] > 0.5 {
            local_valid += 1.0;
        }
        if i < bond_store.bonds.len() {
            local_family_entries += bond_store.bonds[i].len() as f64;
        }

        let u = disp_min_image(atoms.pos[i], corr.ref_pos[i], pflags, box_size);
        let v = atoms.vel[i];
        let f = atoms.force[i];
        let d = corr.direction[i];
        let d2 = corr.direction2[i];
        local_max_disp = local_max_disp.max(norm(&u));

        let m = atoms.mass[i];
        local_ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for c in 0..3 {
            local_p[c] += m * v[c];
            if !(u[c].is_finite()
                && v[c].is_finite()
                && f[c].is_finite()
                && d[c].is_finite()
                && d2[c].is_finite())
            {
                local_nonfinite += 1.0;
            }
        }
        local_force_sq += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];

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

    let low = domain.boundaries_low;
    let nghost = atoms.len().saturating_sub(nlocal);
    let mut local_ghost_dir_err = 0.0f64;
    let mut local_ghost_dir2_err = 0.0f64;
    for j in nlocal..atoms.len() {
        let (exp_d1, exp_d2) = frame_field(corr.ref_pos[j], low, box_size);
        let dj = corr.direction[j];
        let e1 = [dj[0] - exp_d1[0], dj[1] - exp_d1[1], dj[2] - exp_d1[2]];
        local_ghost_dir_err = local_ghost_dir_err.max(norm(&e1));
        for &comp in &dj {
            if !comp.is_finite() {
                local_nonfinite += 1.0;
            }
        }
        if cfg.mode == "corr_ortho" {
            let d2j = corr.direction2[j];
            let e2 = [d2j[0] - exp_d2[0], d2j[1] - exp_d2[1], d2j[2] - exp_d2[2]];
            local_ghost_dir2_err = local_ghost_dir2_err.max(norm(&e2));
            for &comp in &d2j {
                if !comp.is_finite() {
                    local_nonfinite += 1.0;
                }
            }
        }
    }

    let n_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    let n_ghosts = comm.all_reduce_sum_f64(nghost as f64);
    let n_valid = comm.all_reduce_sum_f64(local_valid);
    let family_entries = comm.all_reduce_sum_f64(local_family_entries);
    let ke = comm.all_reduce_sum_f64(local_ke);
    let px = comm.all_reduce_sum_f64(local_p[0]);
    let py = comm.all_reduce_sum_f64(local_p[1]);
    let pz = comm.all_reduce_sum_f64(local_p[2]);
    let f_dev_l2 = comm.all_reduce_sum_f64(local_f_dev_sq).sqrt();
    let pk_inv_l2 = comm.all_reduce_sum_f64(local_pk_inv_sq).sqrt();
    let force_l2 = comm.all_reduce_sum_f64(local_force_sq).sqrt();
    let max_disp = -comm.all_reduce_min_f64(-local_max_disp);
    let n_migrated = comm.all_reduce_sum_f64(local_migrated);
    let ghost_dir_err = -comm.all_reduce_min_f64(-local_ghost_dir_err);
    let ghost_dir2_err = -comm.all_reduce_min_f64(-local_ghost_dir2_err);
    let nonfinite = comm.all_reduce_sum_f64(local_nonfinite);
    let all_finite = nonfinite == 0.0;

    let t = (rel_step as f64) * atoms.dt;

    if is_first && !tracker.setup_printed {
        tracker.setup_printed = true;
        let dx = if nlocal > 0 {
            cell_spacing(pd.volume[0])
        } else {
            0.0
        };
        if comm.rank() == 0 {
            println!(
                "SETUP mode={} ranks={} n_atoms={:.0} family_entries={:.0} n_valid={:.0} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} g={:.17e} dt={:.17e} steps={}",
                cfg.mode,
                comm.size(),
                n_atoms,
                family_entries,
                n_valid,
                dx,
                table.horizon,
                box_size[0],
                box_size[1],
                box_size[2],
                corr_cfg.stabilisation_coeff,
                atoms.dt,
                tracker.total_steps,
            );
        }
    }

    if comm.rank() == 0 {
        println!(
            "SAMPLE step={} t={:.17e} n_atoms={:.0} n_valid={:.0} n_migrated={:.0} n_ghosts={:.0} ghost_dir_err={:.17e} ghost_dir2_err={:.17e} ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} f_dev_l2={:.17e} pk_inv_l2={:.17e} force_l2={:.17e} max_disp={:.17e} all_finite={}",
            rel_step,
            t,
            n_atoms,
            n_valid,
            n_migrated,
            n_ghosts,
            ghost_dir_err,
            ghost_dir2_err,
            ke,
            px,
            py,
            pz,
            f_dev_l2,
            pk_inv_l2,
            force_l2,
            max_disp,
            all_finite,
        );
    }

    if is_last && !tracker.dumped && !cfg.state_dir.is_empty() {
        tracker.dumped = true;
        let dir = Path::new(&cfg.state_dir);
        fs::create_dir_all(dir).expect("create state_dir for per-rank state dump");
        let path = dir.join(format!("state_r{}.csv", comm.rank()));
        let file = File::create(&path).expect("create per-rank state CSV");
        let mut w = BufWriter::new(file);
        writeln!(
            w,
            "tag,x,y,z,vx,vy,vz,fx,fy,fz,rx,ry,rz,dx,dy,dz,d2x,d2y,d2z,valid,shape_trace,k0,k1,k2,k3,k4,k5,k6,k7,k8,f0,f1,f2,f3,f4,f5,f6,f7,f8,p0,p1,p2,p3,p4,p5,p6,p7,p8"
        )
        .expect("write CSV header");
        for i in 0..nlocal {
            let p = atoms.pos[i];
            let v = atoms.vel[i];
            let f = atoms.force[i];
            let r = corr.ref_pos[i];
            let d = corr.direction[i];
            let d2 = corr.direction2[i];
            let ki = corr.k_inv[i];
            let dg = corr.def_grad[i];
            let pk = corr.pk_inv[i];
            writeln!(
                w,
                "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                atoms.tag[i],
                p[0], p[1], p[2],
                v[0], v[1], v[2],
                f[0], f[1], f[2],
                r[0], r[1], r[2],
                d[0], d[1], d[2],
                d2[0], d2[1], d2[2],
                corr.valid[i],
                corr.shape_trace[i],
                ki[0], ki[1], ki[2], ki[3], ki[4], ki[5], ki[6], ki[7], ki[8],
                dg[0], dg[1], dg[2], dg[3], dg[4], dg[5], dg[6], dg[7], dg[8],
                pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8],
            )
            .expect("write CSV row");
        }
        w.flush().expect("flush state CSV");
    }
}
