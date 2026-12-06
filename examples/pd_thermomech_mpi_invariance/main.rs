//! MPI decomposition invariance verification for coupled state-based
//! thermo-mechanics (`peri_thermal` + `peri_state` via
//! [`ThermoMechDefaultPlugins`]).
//!
//! Runs a 3-D thermoelastic prism (`16 x 16 x 10 = 2560` points, `m = 3`,
//! periodic in `x` with free `y` and `z` faces) with:
//! - non-uniform 3-D initial temperature `T_0(x, y, z)` evolving dynamically
//!   via explicit heat conduction (`update_temperature = true`);
//! - temperature-dependent conductivity `k(T)` via [`ConductivityLaw::Linear`];
//! - thermal surface correction (`surface_correction = true`) and state-based
//!   energy surface correction (`surface_correction = "energy"`);
//! - space- and temperature-dependent isotropic eigenstrain via
//!   [`EigenstrainHook`];
//! - ordinary state-based thermo-mechanical coupling (`nu = 0.30 != 1/4`)
//!   computing `inelastic_theta` and forwarding all five `#[forward]`
//!   [`PeriThermalAtom`] columns (`temperature`, `conductivity`,
//!   `surface_correction`, `eigenstrain`, `inelastic_theta`) across rank
//!   boundaries every step.
//!
//! At the final step, per-atom virial Cauchy stress is also evaluated via
//! [`state_virial_stress_on_point_in_domain_with_inelastic`].

use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::prelude::*;
use serde::Deserialize;

/// The `[thermomech_mpi_invariance]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
struct ThermoMechMpiConfig {
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    /// Empty string disables per-atom CSV output.
    #[serde(default)]
    state_dir: String,
}

fn default_sample_every() -> usize {
    20
}

impl Default for ThermoMechMpiConfig {
    fn default() -> Self {
        Self {
            sample_every: default_sample_every(),
            state_dir: String::new(),
        }
    }
}

/// Runtime tracking state for baseline energy/momentum and final dump.
#[derive(Default)]
struct RunTracker {
    energy0: f64,
    total_steps: usize,
    dt: f64,
    setup_printed: bool,
    dumped: bool,
    final_stress: Vec<[f64; 6]>,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermoMechDefaultPlugins);

    let _cfg = Config::load::<ThermoMechMpiConfig>(&mut app, "thermomech_mpi_invariance");
    app.add_resource(RunTracker::default());

    // Space- and temperature-dependent eigenstrain exercising EigenstrainHook
    // and cross-rank forwarding of `eigenstrain` and `inelastic_theta`.
    app.add_resource(EigenstrainHook::new(|_i, ref_pos, temp| {
        let kx = 2.0 * PI * ref_pos[0] / 0.016;
        let ky = PI * ref_pos[1] / 0.016;
        let kz = PI * ref_pos[2] / 0.010;
        let spatial = 0.5 + 0.35 * kx.sin() * ky.cos() + 0.15 * kz.cos();
        -1.5e-4 * spatial * (1.0 + 2.0e-3 * (temp - 300.0))
    }));

    app.add_setup_system(init_fields_and_timestep, ScheduleSetupSet::PostSetup);
    app.add_update_system(capture_final_stress, ParticleSimScheduleSet::PostForce);
    app.add_update_system(
        sample_and_dump,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Evaluates per-atom virial Cauchy stress on the final step in `PostForce`,
/// when all ghost columns (`pos`, `theta`, `temperature`, `eigenstrain`,
/// `inelastic_theta`) are freshly synchronized and match `Force`.
#[allow(clippy::too_many_arguments)]
fn capture_final_stress(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    cfg: Res<ThermoMechMpiConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    mut tracker: ResMut<RunTracker>,
) {
    let step = run_state.total_cycle + 1;
    if step < tracker.total_steps || cfg.state_dir.is_empty() {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("capture_final_stress");
    let st = registry.expect::<PeriStateAtom>("capture_final_stress");
    let th = registry.expect::<PeriThermalAtom>("capture_final_stress");
    let bond_store = registry.expect::<BondStore>("capture_final_stress");
    let tag_map = TagIndex::build(&atoms);
    let alpha_cfg = thermal_cfg.thermal_expansion;
    let t_ref_cfg = thermal_cfg.ref_temperature();

    tracker.final_stress.clear();
    tracker.final_stress.reserve(nlocal);
    for i in 0..nlocal {
        let sig = state_virial_stress_on_point_in_domain_with_inelastic(
            i,
            &atoms,
            &pd,
            &st,
            &bond_store,
            &table,
            &state_cfg,
            &domain,
            &tag_map,
            Some(&th.inelastic_theta),
            |ii, jj| {
                peri_core::peri_thermal::coupling::bond_inelastic_stretch(
                    alpha_cfg,
                    th.temperature[ii] - t_ref_cfg,
                    th.temperature[jj] - t_ref_cfg,
                    th.eigenstrain[ii],
                    th.eigenstrain[jj],
                )
            },
        );
        tracker.final_stress.push(sig);
    }
}

#[allow(clippy::too_many_arguments)]
fn init_fields_and_timestep(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    thermal_cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let stage = run_config.current_stage(0);
    if stage.dt > 0.0 {
        atoms.dt = stage.dt;
    }
    tracker.total_steps = stage.steps as usize;
    tracker.dt = thermal_cfg.dt.unwrap_or(atoms.dt);

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("init_fields_and_timestep");
    let mut th = registry.expect_mut::<PeriThermalAtom>("init_fields_and_timestep");

    let lx = domain.size[0];
    let x0 = domain.boundaries_low[0];

    for i in 0..nlocal {
        let xr = (pd.ref_pos[i][0] - x0) / lx;
        let yr = pd.ref_pos[i][1] / 0.016;
        let zr = pd.ref_pos[i][2] / 0.010;

        // Periodic in x (2*pi*xr), smooth non-uniform variation in y and z.
        let t0 = 300.0
            + 90.0 * (2.0 * PI * xr).cos()
            + 50.0 * (PI * yr).cos()
            + 30.0 * (zr - 0.5)
            + 20.0 * (2.0 * PI * xr).sin() * (2.0 * PI * yr).sin();
        th.temperature[i] = t0;
        if let Some(law) = &thermal_cfg.conductivity_law {
            th.conductivity[i] = law.eval(t0);
        }
    }

    let local_e0 = compute_thermal_energy(&pd, &th, nlocal);
    tracker.energy0 = comm.all_reduce_sum_f64(local_e0);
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

#[allow(clippy::too_many_arguments)]
fn sample_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    thermal_cfg: Res<ThermalConfig>,
    cfg: Res<ThermoMechMpiConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let step = run_state.total_cycle + 1;
    let sample_every = cfg.sample_every.max(1);
    let is_first = run_state.total_cycle == 0;
    let is_last = step >= tracker.total_steps;

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("sample_and_dump");
    let st = registry.expect::<PeriStateAtom>("sample_and_dump");
    let th = registry.expect::<PeriThermalAtom>("sample_and_dump");
    let bond_store = registry.expect::<BondStore>("sample_and_dump");
    let pflags = domain.periodic_flags();
    let box_size = domain.size;

    if is_first && !tracker.setup_printed {
        tracker.setup_printed = true;
        let map = ThermalTagIndex::build(&atoms);
        let local_dt_max = compute_min_stable_dt(
            &atoms,
            &pd,
            &th,
            &bond_store,
            &table,
            &thermal_cfg,
            &domain,
            &map,
        );
        let dt_max = comm.all_reduce_min_f64(local_dt_max);

        let local_family_entries: f64 = (0..nlocal)
            .map(|i| {
                if i < bond_store.bonds.len() {
                    bond_store.bonds[i].len() as f64
                } else {
                    0.0
                }
            })
            .sum();
        let n_atoms = comm.all_reduce_sum_f64(nlocal as f64);
        let family_entries = comm.all_reduce_sum_f64(local_family_entries);
        let dx = if nlocal > 0 {
            cell_spacing(pd.volume[0])
        } else {
            0.0
        };
        if comm.rank() == 0 {
            println!(
                "SETUP ranks={} n_atoms={:.0} family_entries={:.0} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} dt={:.17e} dt_max={:.17e} steps={} energy0={:.17e}",
                comm.size(),
                n_atoms,
                family_entries,
                dx,
                table.horizon,
                box_size[0],
                box_size[1],
                box_size[2],
                tracker.dt,
                dt_max,
                tracker.total_steps,
                tracker.energy0,
            );
        }
    }

    if !(is_first || is_last || step.is_multiple_of(sample_every)) {
        return;
    }

    let mut local_ke = 0.0f64;
    let mut local_p = [0.0f64; 3];
    let mut local_theta_sq = 0.0f64;
    let mut local_inel_theta_sq = 0.0f64;
    let mut local_force_sq = 0.0f64;
    let mut local_max_disp = 0.0f64;
    let mut local_t_min = f64::INFINITY;
    let mut local_t_max = f64::NEG_INFINITY;
    let mut local_t_sq = 0.0f64;
    let mut local_q_sq = 0.0f64;
    let mut local_nonfinite = 0.0f64;

    for i in 0..nlocal {
        let u = disp_min_image(atoms.pos[i], pd.ref_pos[i], pflags, box_size);
        let v = atoms.vel[i];
        let f = atoms.force[i];
        let mass = atoms.mass[i];
        local_ke += 0.5 * mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for c in 0..3 {
            local_p[c] += mass * v[c];
            if !(u[c].is_finite() && v[c].is_finite() && f[c].is_finite()) {
                local_nonfinite += 1.0;
            }
        }
        let disp_mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        local_max_disp = local_max_disp.max(disp_mag);

        let theta = st.theta[i];
        let inel_theta = th.inelastic_theta[i];
        let t = th.temperature[i];
        let q = th.heat_rate[i];
        let sc = th.surface_correction[i];
        let sdir = st.surface_directional[i];
        if !(theta.is_finite()
            && inel_theta.is_finite()
            && t.is_finite()
            && q.is_finite()
            && th.conductivity[i].is_finite()
            && th.eigenstrain[i].is_finite()
            && sc[0].is_finite()
            && sc[1].is_finite()
            && sc[2].is_finite()
            && sdir[0].is_finite()
            && sdir[1].is_finite()
            && sdir[2].is_finite())
        {
            local_nonfinite += 1.0;
        }
        local_theta_sq += theta * theta;
        local_inel_theta_sq += inel_theta * inel_theta;
        local_force_sq += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        local_t_min = local_t_min.min(t);
        local_t_max = local_t_max.max(t);
        local_t_sq += t * t;
        local_q_sq += q * q;
    }

    let local_energy = compute_thermal_energy(&pd, &th, nlocal);
    let n_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    let energy = comm.all_reduce_sum_f64(local_energy);
    let rel_energy_drift = (energy - tracker.energy0).abs() / tracker.energy0.abs().max(1.0e-30);
    let ke = comm.all_reduce_sum_f64(local_ke);
    let px = comm.all_reduce_sum_f64(local_p[0]);
    let py = comm.all_reduce_sum_f64(local_p[1]);
    let pz = comm.all_reduce_sum_f64(local_p[2]);
    let theta_l2 = comm.all_reduce_sum_f64(local_theta_sq).sqrt();
    let inel_theta_l2 = comm.all_reduce_sum_f64(local_inel_theta_sq).sqrt();
    let force_l2 = comm.all_reduce_sum_f64(local_force_sq).sqrt();
    let max_disp = -comm.all_reduce_min_f64(-local_max_disp);
    let t_min = comm.all_reduce_min_f64(local_t_min);
    let t_max = -comm.all_reduce_min_f64(-local_t_max);
    let t_rms = (comm.all_reduce_sum_f64(local_t_sq) / n_atoms.max(1.0)).sqrt();
    let heat_rate_l2 = comm.all_reduce_sum_f64(local_q_sq).sqrt();
    let all_finite = comm.all_reduce_sum_f64(local_nonfinite) == 0.0;
    let t_sim = (step as f64) * tracker.dt;

    if comm.rank() == 0 {
        println!(
            "SAMPLE step={} t={:.17e} n_atoms={:.0} energy={:.17e} rel_energy_drift={:.17e} ke={:.17e} px={:.17e} py={:.17e} pz={:.17e} theta_l2={:.17e} inel_theta_l2={:.17e} force_l2={:.17e} max_disp={:.17e} t_min={:.17e} t_max={:.17e} t_rms={:.17e} heat_rate_l2={:.17e} all_finite={}",
            step,
            t_sim,
            n_atoms,
            energy,
            rel_energy_drift,
            ke,
            px,
            py,
            pz,
            theta_l2,
            inel_theta_l2,
            force_l2,
            max_disp,
            t_min,
            t_max,
            t_rms,
            heat_rate_l2,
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
            "tag,x,y,z,vx,vy,vz,fx,fy,fz,theta,weighted_volume,surface_dilatation,surface_deviatoric,sdir_x,sdir_y,sdir_z,temp,cond,heat_rate,sc_x,sc_y,sc_z,eigenstrain,inelastic_theta,sig_xx,sig_yy,sig_zz,sig_yz,sig_xz,sig_xy"
        )
        .expect("write header");

        for i in 0..nlocal {
            let tag = atoms.tag[i];
            let p = atoms.pos[i];
            let v = atoms.vel[i];
            let f = atoms.force[i];
            let sdir = st.surface_directional[i];
            let sc = th.surface_correction[i];
            let sig = tracker.final_stress.get(i).copied().unwrap_or([0.0; 6]);
            writeln!(
                w,
                "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                tag,
                p[0], p[1], p[2],
                v[0], v[1], v[2],
                f[0], f[1], f[2],
                st.theta[i],
                st.weighted_volume[i],
                st.surface_dilatation[i],
                st.surface_deviatoric[i],
                sdir[0], sdir[1], sdir[2],
                th.temperature[i],
                th.conductivity[i],
                th.heat_rate[i],
                sc[0], sc[1], sc[2],
                th.eigenstrain[i],
                th.inelastic_theta[i],
                sig[0], sig[1], sig[2], sig[3], sig[4], sig[5],
            )
            .expect("write row");
        }
        w.flush().expect("flush state CSV");
    }
}
