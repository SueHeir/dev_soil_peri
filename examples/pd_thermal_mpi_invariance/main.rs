//! MPI decomposition invariance verification for peridynamic heat conduction
//! (`peri_thermal`).
//!
//! Runs a 3-D cubic block (`16 x 16 x 16 = 4096` points, `m = 3`) with
//! spatially varying conductivity `k(x, y, z)` and volumetric heat capacity
//! `(rho * c)(x, y, z)`, a strongly non-uniform 3-D initial temperature field,
//! and optional `FixedLayer` Dirichlet collars and periodic boundaries under
//! [`PeriThermalPlugin`] (`ThermalDefaultPlugins`).
//!
//! Because points are stationary and `[neighbor] check = true`, SOIL builds
//! ghost borders once on step 0 and does not rebuild them on subsequent steps.
//! Cross-rank bonds therefore depend strictly on [`thermal_ghost_sync`]
//! (`soil_core::forward_comm_borders`) to propagate `surface_correction`,
//! `conductivity`, and the evolving `temperature` field across MPI rank
//! boundaries at every step.
//!
//! The companion `sweep.py` runs this binary across the `1/2/4/8`-rank MPI
//! decomposition ladder (`1x1x1`, `2x1x1`, `2x2x1`, `2x2x2` insulated;
//! `1x1x1`, `1x1x2`, `2x1x2`, `2x2x2` with `FixedLayer` Dirichlet collars and
//! periodic `y`/`z` boundaries) and verifies exact discrete energy
//! conservation, `FixedLayer` cross-rank clamping, periodic ghost indexing in
//! [`ThermalTagIndex`], rank-reduced transient trajectories, and full per-atom
//! final state agreement matched by global tag.

use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::prelude::*;
use serde::Deserialize;

/// The `[thermal_mpi_invariance]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
struct ThermalMpiConfig {
    /// Steps between rank-reduced diagnostic lines.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
    /// Directory where each rank writes `state_r{rank}.csv` at the final step.
    /// Empty string disables per-atom CSV output.
    #[serde(default)]
    state_dir: String,
    /// Peak amplitude [W/m^3] of the spatially varying volumetric heat source
    /// `q(x, y, z)`. Zero (default) leaves `heat_source` identically zero.
    #[serde(default)]
    heat_source_amp: f64,
    /// Optional uniform drift velocity `[vx, vy, vz]` [m/s] applied to
    /// `atoms.pos` in `InitialIntegration` to drive cross-rank particle
    /// migration and dynamic SOIL `exchange`/`borders` rebuilds while
    /// preserving `pd.ref_pos`. Zero (default) keeps points stationary.
    #[serde(default)]
    drift_velocity: [f64; 3],
}

fn default_sample_every() -> usize {
    20
}

impl Default for ThermalMpiConfig {
    fn default() -> Self {
        Self {
            sample_every: default_sample_every(),
            state_dir: String::new(),
            heat_source_amp: 0.0,
            drift_velocity: [0.0; 3],
        }
    }
}

/// Runtime tracking state for exact t = 0 baseline and final dump.
#[derive(Default)]
struct RunTracker {
    energy0: f64,
    t_eq: f64,
    total_steps: usize,
    dt: f64,
    setup_printed: bool,
    dumped: bool,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermalDefaultPlugins);

    let _cfg = Config::load::<ThermalMpiConfig>(&mut app, "thermal_mpi_invariance");
    app.add_resource(RunTracker::default());

    app.add_setup_system(init_fields_and_baseline, ScheduleSetupSet::PostSetup);
    app.add_update_system(drift_positions, ParticleSimScheduleSet::InitialIntegration);
    app.add_update_system(
        sample_and_dump,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Advances local point positions by `cfg.drift_velocity * dt` in
/// `InitialIntegration` (before SOIL's `decide_rebuild` / `exchange` /
/// `borders`) to exercise cross-rank migration and dynamic `FixedLayerTable`
/// rebuilds while leaving `PeriAtom::ref_pos` unchanged.
fn drift_positions(
    mut atoms: ResMut<Atom>,
    cfg: Res<ThermalMpiConfig>,
    tracker: Res<RunTracker>,
) {
    let v = cfg.drift_velocity;
    if v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0 {
        return;
    }
    let dt = tracker.dt;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        atoms.pos[i][0] += (v[0] * dt) as peri_core::soil_core::Real;
        atoms.pos[i][1] += (v[1] * dt) as peri_core::soil_core::Real;
        atoms.pos[i][2] += (v[2] * dt) as peri_core::soil_core::Real;
    }
}

/// Applies a smooth, strongly non-uniform 3-D initial temperature field and
/// spatially varying conductivity `k(x, y, z)` and volumetric heat capacity
/// `(rho * c)(x, y, z)` with steep gradients across the `x = L_x / 2` and
/// `y = L_y / 2` MPI rank boundaries.
#[allow(clippy::too_many_arguments)]
fn init_fields_and_baseline(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    thermal_cfg: Res<ThermalConfig>,
    cfg: Res<ThermalMpiConfig>,
    run_config: Res<RunConfig>,
    comm: Res<CommResource>,
    mut tracker: ResMut<RunTracker>,
) {
    let stage = run_config.current_stage(0);
    tracker.total_steps = stage.steps as usize;
    tracker.dt = thermal_cfg.dt.unwrap_or_else(|| {
        if stage.dt > 0.0 {
            stage.dt
        } else {
            atoms.dt
        }
    });

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("init_fields_and_baseline");
    let mut th = registry.expect_mut::<PeriThermalAtom>("init_fields_and_baseline");

    let low = domain.boundaries_low;
    let size = domain.size;
    let mut local_cap = 0.0f64;

    for i in 0..nlocal {
        let xr = (pd.ref_pos[i][0] - low[0]) / size[0];
        let yr = (pd.ref_pos[i][1] - low[1]) / size[1];
        let zr = (pd.ref_pos[i][2] - low[2]) / size[2];

        // Non-uniform 3-D temperature field with strong gradients across x = 0.5 and y = 0.5.
        let t0 = 300.0
            + 120.0 * (PI * xr).cos()
            + 60.0 * (2.0 * PI * yr).sin()
            + 35.0 * (zr - 0.5)
            + 25.0 * (3.0 * PI * xr).sin() * (PI * yr).cos();
        th.temperature[i] = t0;

        // Spatially varying conductivity k(x, y, z) in [30, 100] W/(m*K)
        // exercising harmonic_conductivity across rank boundaries.
        th.conductivity[i] = 30.0 + 45.0 * xr + 15.0 * yr + 10.0 * zr;

        // Spatially varying volumetric heat capacity (rho * c)(x, y, z).
        th.heat_capacity[i] *= 0.80 + 0.30 * zr + 0.15 * yr;

        // Optional spatially varying volumetric heat source q(x, y, z) [W/m^3].
        if cfg.heat_source_amp != 0.0 {
            th.heat_source[i] = cfg.heat_source_amp
                * (0.60
                    + 0.25 * (2.0 * PI * xr).cos()
                    + 0.15 * (2.0 * PI * yr).sin() * (2.0 * PI * zr).cos());
        }

        local_cap += th.heat_capacity[i] * pd.volume[i];
    }

    // Constant collars can be applied before borders exist; mirror collars
    // require ghost mirror partners when a rank cut coincides with the face
    // plane and are enforced by PeriThermalPlugin once borders are populated.
    for layer in &thermal_cfg.fixed_layers {
        if layer.mode == FixedLayerMode::Constant {
            layer.apply(&pd.ref_pos[..nlocal], &mut th.temperature[..nlocal]);
        }
    }

    let local_e0 = compute_thermal_energy(&pd, &th, nlocal);
    let global_e0 = comm.all_reduce_sum_f64(local_e0);
    let global_cap = comm.all_reduce_sum_f64(local_cap);

    tracker.energy0 = global_e0;
    tracker.t_eq = if global_cap > 0.0 {
        global_e0 / global_cap
    } else {
        0.0
    };
}

#[allow(clippy::too_many_arguments)]
fn sample_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    thermal_cfg: Res<ThermalConfig>,
    thermal_state: Res<PeriThermalState>,
    cfg: Res<ThermalMpiConfig>,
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
    let th = registry.expect::<PeriThermalAtom>("sample_and_dump");
    let bond_store = registry.expect::<BondStore>("sample_and_dump");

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
                "SETUP ranks={} n_atoms={:.0} family_entries={:.0} dx={:.17e} delta={:.17e} lx={:.17e} ly={:.17e} lz={:.17e} dt={:.17e} dt_max={:.17e} steps={} energy0={:.17e} t_eq={:.17e}",
                comm.size(),
                n_atoms,
                family_entries,
                dx,
                table.horizon,
                domain.size[0],
                domain.size[1],
                domain.size[2],
                tracker.dt,
                dt_max,
                tracker.total_steps,
                tracker.energy0,
                tracker.t_eq,
            );
            println!(
                "FIXED_LAYERS any_rank_has_ghost_mirror={}",
                thermal_state.any_rank_has_ghost_mirror,
            );
        }
    }

    if !(is_first || is_last || step.is_multiple_of(sample_every)) {
        return;
    }

    let mut local_t_min = f64::INFINITY;
    let mut local_t_max = f64::NEG_INFINITY;
    let mut local_t_sq = 0.0f64;
    let mut local_q_sq = 0.0f64;
    let mut local_nonfinite = 0.0f64;

    for i in 0..nlocal {
        let t = th.temperature[i];
        let q = th.heat_rate[i];
        let sc = th.surface_correction[i];
        if !(t.is_finite()
            && q.is_finite()
            && th.conductivity[i].is_finite()
            && sc[0].is_finite()
            && sc[1].is_finite()
            && sc[2].is_finite())
        {
            local_nonfinite += 1.0;
        }
        local_t_min = local_t_min.min(t);
        local_t_max = local_t_max.max(t);
        local_t_sq += t * t;
        local_q_sq += q * q;
    }

    let local_energy = compute_thermal_energy(&pd, &th, nlocal);
    let n_atoms = comm.all_reduce_sum_f64(nlocal as f64);
    let energy = comm.all_reduce_sum_f64(local_energy);
    let rel_energy_drift = (energy - tracker.energy0).abs() / tracker.energy0.abs().max(1.0e-30);
    let t_min = comm.all_reduce_min_f64(local_t_min);
    let t_max = -comm.all_reduce_min_f64(-local_t_max);
    let t_rms = (comm.all_reduce_sum_f64(local_t_sq) / n_atoms.max(1.0)).sqrt();
    let heat_rate_l2 = comm.all_reduce_sum_f64(local_q_sq).sqrt();
    let all_finite = comm.all_reduce_sum_f64(local_nonfinite) == 0.0;
    let t_sim = (step as f64) * tracker.dt;

    if comm.rank() == 0 {
        println!(
            "SAMPLE step={} t={:.17e} n_atoms={:.0} energy={:.17e} rel_energy_drift={:.17e} t_min={:.17e} t_max={:.17e} t_rms={:.17e} heat_rate_l2={:.17e} all_finite={}",
            step,
            t_sim,
            n_atoms,
            energy,
            rel_energy_drift,
            t_min,
            t_max,
            t_rms,
            heat_rate_l2,
            all_finite,
        );
        if is_last {
            println!(
                "FIXED_LAYERS_FINAL fixed_layer_rebuilds={} any_rank_has_ghost_mirror={}",
                thermal_state.fixed_layer_rebuilds,
                thermal_state.any_rank_has_ghost_mirror,
            );
        }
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
            "tag,rx,ry,rz,px,py,pz,temp,cond,heat_cap,heat_source,heat_rate,sc_x,sc_y,sc_z"
        )
        .expect("write header");
        for i in 0..nlocal {
            let tag = atoms.tag[i];
            let r = pd.ref_pos[i];
            let p = atoms.pos[i];
            let temp = th.temperature[i];
            let cond = th.conductivity[i];
            let hc = th.heat_capacity[i];
            let hs = th.heat_source[i];
            let hr = th.heat_rate[i];
            let sc = th.surface_correction[i];
            writeln!(
                w,
                "{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
                tag,
                r[0],
                r[1],
                r[2],
                p[0] as f64,
                p[1] as f64,
                p[2] as f64,
                temp,
                cond,
                hc,
                hs,
                hr,
                sc[0],
                sc[1],
                sc[2],
            )
            .expect("write row");
        }
        w.flush().expect("flush state CSV");
    }
}
