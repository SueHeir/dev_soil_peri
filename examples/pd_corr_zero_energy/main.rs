//! Zero-energy (hourglass) mode stabilisation and accuracy trade-off in
//! correspondence peridynamics (`peri_corr`).
//!
//! A 3-D periodic cubic lattice of material points is initialised with one of
//! three test fields controlled by the `[zero_energy]` TOML section:
//!
//! * `mode = "hourglass"` — a pure 3-D checkerboard (hourglass) perturbation
//!   `u_x = (-1)^(ix+iy+iz) * a0`, `v_x = (-1)^(ix+iy+iz) * v0`. Because the
//!   periodic lattice has a centrosymmetric family at every point, this mode
//!   lies in the exact nullspace of the correspondence deformation gradient
//!   (`F = I`, `P(F) = 0`, `T_corr = 0`). With `stabilisation_coeff = 0`, the
//!   hourglass amplitude grows unboundedly as `a0 + v0 * t`; with
//!   `stabilisation_coeff > 0`, the Littlewood-style stabilisation force
//!   restores the mode as a bounded harmonic oscillation at the exact lattice
//!   frequency `omega_hg(g)`.
//! * `mode = "smooth_wave"` — a small-amplitude 1-D longitudinal standing wave
//!   `u_x = A * sin(k * x)` with `k = 2*pi*n_x / L_x` and `k*A << 1`. Because
//!   the field is smooth yet non-affine (`u_x'' != 0`), the stabilisation term
//!   introduces an `O(g * (k*delta)^2)` dispersive stiffness that shifts the
//!   wave frequency upward as `g` increases.
//! * `mode = "combined"` — the smooth standing wave superposed with a small
//!   hourglass velocity seed, demonstrating how an unstabilised run is swamped
//!   by spatial checkerboard growth while moderate stabilisation preserves the
//!   smooth wave.
//!
//! ```bash
//! cargo run --release --example pd_corr_zero_energy --no-default-features \
//!   --features precision-double -- examples/pd_corr_zero_energy/config.toml
//! ```

use std::f64::consts::PI;

use peri_core::prelude::*;
use peri_corr::tensor::{frob, identity, norm, sub};
use peri_corr::{corr_ghost_sync, flat_to_mat3, CorrConfig, PeriCorrAtom, PeriCorrPlugin};
use serde::Deserialize;

/// The `[zero_energy]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
struct ZeroEnergyConfig {
    /// Test mode label ("hourglass", "smooth_wave", or "combined").
    #[serde(default = "default_mode")]
    mode: String,
    /// Initial 3-D checkerboard displacement amplitude a_0 [m].
    #[serde(default)]
    hourglass_disp: f64,
    /// Initial 3-D checkerboard velocity amplitude v_0 [m/s].
    #[serde(default)]
    hourglass_vel: f64,
    /// Smooth 1-D longitudinal standing wave amplitude A [m].
    #[serde(default)]
    wave_amp: f64,
    /// Integer wavenumber n_x so k = 2*pi*n_x / L_x.
    #[serde(default = "default_wave_mode_x")]
    wave_mode_x: usize,
    /// Steps between diagnostic sample lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
}

fn default_mode() -> String {
    "hourglass".to_string()
}

fn default_wave_mode_x() -> usize {
    1
}

fn default_sample_every() -> usize {
    10
}

impl Default for ZeroEnergyConfig {
    fn default() -> Self {
        Self {
            mode: default_mode(),
            hourglass_disp: 1.0e-7,
            hourglass_vel: 0.05,
            wave_amp: 0.0,
            wave_mode_x: default_wave_mode_x(),
            sample_every: default_sample_every(),
        }
    }
}

/// Runtime tracking state for exact t = 0 initialisation and summary reporting.
#[derive(Default)]
struct RunTracker {
    perturbed: bool,
    vel_compensated: bool,
    init_step: usize,
    total_steps: usize,
    hg_amp_init: f64,
    hg_vel_init: f64,
    hg_amp_max: f64,
    hg_amp_end: f64,
    wave_amp_init: f64,
    wave_amp_max: f64,
    wave_amp_end: f64,
    max_f_dev_init: f64,
    max_com_vel: f64,
    all_finite: bool,
    summary_printed: bool,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriCorrPlugin);

    let _cfg = Config::load::<ZeroEnergyConfig>(&mut app, "zero_energy");
    app.add_resource(RunTracker {
        all_finite: true,
        ..Default::default()
    });

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);

    // Perturb once after build_corr_families has constructed the reference
    // family on the undeformed lattice, then immediately forward positions to
    // periodic ghosts before peri_corr_kinematics evaluates F.
    app.add_update_system(
        apply_initial_perturbation
            .before("peri_corr_kinematics")
            .label("zero_energy_perturb"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        corr_ghost_sync
            .after("zero_energy_perturb")
            .before("peri_corr_kinematics")
            .label("zero_energy_perturb_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );
    // Cancel step-0 FinalIntegration's +0.5*dt*a(0) kick so that at the end of
    // step 0 (t = 0) we have exact (x(0), v(0), f(0)) for Velocity-Verlet.
    app.add_update_system(
        compensate_initial_half_kick,
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(sample_and_report, ParticleSimScheduleSet::PostFinalIntegration);

    app.start();
}

fn set_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>, mut tracker: ResMut<RunTracker>) {
    let stage = run_config.current_stage(0);
    if stage.dt > 0.0 {
        atoms.dt = stage.dt;
    }
    tracker.total_steps = stage.steps as usize;
}

/// Returns the 3-D checkerboard sign `(-1)^(ix + iy + iz)` for a cell-centred
/// lattice point `x0` in a domain with lower corner `low` and spacing `dx`.
#[inline]
fn checkerboard_sign(x0: [f64; 3], low: [f64; 3], dx: f64) -> f64 {
    let ix = ((x0[0] - low[0]) / dx - 0.5).round() as i64;
    let iy = ((x0[1] - low[1]) / dx - 0.5).round() as i64;
    let iz = ((x0[2] - low[2]) / dx - 0.5).round() as i64;
    if (ix + iy + iz).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Minimum-image displacement `pos - ref_pos` on a periodic box.
#[inline]
fn disp_min_image(pos: [f64; 3], ref_pos: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    let mut d = [pos[0] - ref_pos[0], pos[1] - ref_pos[1], pos[2] - ref_pos[2]];
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

fn apply_initial_perturbation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<ZeroEnergyConfig>,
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
    {
        let corr = registry.expect::<PeriCorrAtom>("apply_initial_perturbation");
        if !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
            return;
        }
    }

    let pd = registry.expect::<PeriAtom>("apply_initial_perturbation");
    let dx = cell_spacing(pd.volume[0]);
    let lx = domain.size[0];
    let k_wave = 2.0 * PI * (cfg.wave_mode_x as f64) / lx;

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let sgn = checkerboard_sign(x0, domain.boundaries_low, dx);
        let x_rel = x0[0] - domain.boundaries_low[0];
        let u_x = sgn * cfg.hourglass_disp + cfg.wave_amp * (k_wave * x_rel).sin();
        let v_x = sgn * cfg.hourglass_vel;

        atoms.pos[i][0] = x0[0] + u_x;
        atoms.pos[i][1] = x0[1];
        atoms.pos[i][2] = x0[2];
        atoms.vel[i] = [v_x, 0.0, 0.0];
    }

    tracker.perturbed = true;
    tracker.init_step = run_state.total_cycle;
}

fn compensate_initial_half_kick(
    mut atoms: ResMut<Atom>,
    mut tracker: ResMut<RunTracker>,
) {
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
fn sample_and_report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    corr_cfg: Res<CorrConfig>,
    cfg: Res<ZeroEnergyConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    if !tracker.perturbed || !tracker.vel_compensated {
        return;
    }
    assert_eq!(
        comm.size(),
        1,
        "pd_corr_zero_energy is a single-process validation example"
    );

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("sample_and_report");
    let corr = registry.expect::<PeriCorrAtom>("sample_and_report");
    let dx = cell_spacing(pd.volume[0]);
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let k_wave = 2.0 * PI * (cfg.wave_mode_x as f64) / box_size[0];

    let rel_step = run_state.total_cycle.saturating_sub(tracker.init_step);
    let t = (rel_step as f64) * atoms.dt;
    let sample_every = cfg.sample_every.max(1);
    let is_first = rel_step == 0;
    let is_last = run_state.total_cycle + 1 >= tracker.total_steps;

    let id = identity();
    let mut hg_disp_sum = 0.0f64;
    let mut hg_vel_sum = 0.0f64;
    let mut wave_disp_sum = 0.0f64;
    let mut wave_vel_sum = 0.0f64;
    let mut max_f_dev = 0.0f64;
    let mut max_disp = 0.0f64;
    let mut ke = 0.0f64;
    let mut momentum = [0.0f64; 3];
    let mut total_mass = 0.0f64;
    let mut n_valid = 0usize;

    for i in 0..nlocal {
        if corr.valid[i] > 0.5 {
            n_valid += 1;
        }
        let x0 = pd.ref_pos[i];
        let u = disp_min_image(atoms.pos[i], x0, pflags, box_size);
        let v = atoms.vel[i];
        let f = atoms.force[i];
        for c in 0..3 {
            if !(u[c].is_finite() && v[c].is_finite() && f[c].is_finite()) {
                tracker.all_finite = false;
            }
        }

        let sgn = checkerboard_sign(x0, domain.boundaries_low, dx);
        let x_rel = x0[0] - domain.boundaries_low[0];
        let sin_kx = (k_wave * x_rel).sin();

        hg_disp_sum += sgn * u[0];
        hg_vel_sum += sgn * v[0];
        wave_disp_sum += u[0] * sin_kx;
        wave_vel_sum += v[0] * sin_kx;

        let f_i = flat_to_mat3(&corr.def_grad[i]);
        max_f_dev = max_f_dev.max(frob(&sub(&f_i, &id)));
        max_disp = max_disp.max(norm(&u));

        let m = atoms.mass[i];
        total_mass += m;
        ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for c in 0..3 {
            momentum[c] += m * v[c];
        }
    }

    let n_f = nlocal as f64;
    let hg_amp = hg_disp_sum / n_f;
    let hg_vel = hg_vel_sum / n_f;
    let wave_amp = 2.0 * wave_disp_sum / n_f;
    let wave_vel = 2.0 * wave_vel_sum / n_f;
    let com_vel = norm(&momentum) / total_mass;

    let mut non_wave_sq = 0.0f64;
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let u = disp_min_image(atoms.pos[i], x0, pflags, box_size);
        let x_rel = x0[0] - domain.boundaries_low[0];
        let res = u[0] - wave_amp * (k_wave * x_rel).sin();
        non_wave_sq += res * res;
    }
    let non_wave_rms = (non_wave_sq / n_f).sqrt();

    if is_first {
        let mat = &table.materials[0];
        println!(
            "setup nlocal={} n_valid={} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} E={:.17e} nu={:.17e} rho={:.17e} g={:.17e} dt={:.17e} steps={} mode={}",
            nlocal,
            n_valid,
            dx,
            table.horizon,
            box_size[0],
            box_size[1],
            box_size[2],
            mat.youngs_mod,
            mat.poisson_ratio,
            mat.density,
            corr_cfg.stabilisation_coeff,
            atoms.dt,
            tracker.total_steps,
            cfg.mode
        );
        tracker.hg_amp_init = hg_amp;
        tracker.hg_vel_init = hg_vel;
        tracker.wave_amp_init = wave_amp;
        tracker.max_f_dev_init = max_f_dev;
    }

    tracker.hg_amp_max = tracker.hg_amp_max.max(hg_amp.abs());
    tracker.hg_amp_end = hg_amp;
    tracker.wave_amp_max = tracker.wave_amp_max.max(wave_amp.abs());
    tracker.wave_amp_end = wave_amp;
    tracker.max_com_vel = tracker.max_com_vel.max(com_vel);

    if is_first || is_last || rel_step % sample_every == 0 {
        println!(
            "sample step={} t={:.17e} hg_amp={:.17e} hg_vel={:.17e} wave_amp={:.17e} wave_vel={:.17e} non_wave_rms={:.17e} max_f_dev={:.17e} max_disp={:.17e} ke={:.17e} com_vel={:.17e}",
            rel_step,
            t,
            hg_amp,
            hg_vel,
            wave_amp,
            wave_vel,
            non_wave_rms,
            max_f_dev,
            max_disp,
            ke,
            com_vel
        );
    }

    if is_last && !tracker.summary_printed {
        tracker.summary_printed = true;
        println!(
            "summary steps={} t_end={:.17e} hg_amp_init={:.17e} hg_amp_end={:.17e} hg_amp_max={:.17e} hg_vel_init={:.17e} wave_amp_init={:.17e} wave_amp_end={:.17e} wave_amp_max={:.17e} max_f_dev_init={:.17e} max_com_vel={:.17e} all_finite={}",
            rel_step,
            t,
            tracker.hg_amp_init,
            tracker.hg_amp_end,
            tracker.hg_amp_max,
            tracker.hg_vel_init,
            tracker.wave_amp_init,
            tracker.wave_amp_end,
            tracker.wave_amp_max,
            tracker.max_f_dev_init,
            tracker.max_com_vel,
            tracker.all_finite
        );
    }
}
