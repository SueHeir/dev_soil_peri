//! 1D transient heat conduction validation driver for `peri_thermal`.
//!
//! Wires [`PeriThermalPlugin`] (via [`ThermalDefaultPlugins`]) on a 1D line of
//! material points with volumetric [`FixedLayer`] Dirichlet boundaries and
//! axis-wise surface correction. Supports both the finite transient slab
//! (`0 < x < L`, isothermal faces at `T0`) and the semi-infinite body (`x > 0`,
//! face at `T0`, undisturbed far field at `T1`) against the classical continuum
//! solutions in [`reference.py`](reference.py).
//!
//! Because `PeriLatticePlugin` assigns 3D cell volumes `dx^3`, a `PostSetup`
//! system rescales `PeriAtom::volume` to `dx` (unit cross-sectional area) when
//! `[peri_thermal] dim = 1`, matching `micro_conductivity(k, delta, Dim::One)`.
//!
//! ```bash
//! cargo run --release --example pd_heat_conduction_1d \
//!   --no-default-features --features precision-double -- \
//!   examples/pd_heat_conduction_1d/config.toml
//! ```

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use peri_core::prelude::*;
use serde::Deserialize;

/// The `[pd_heat_1d]` TOML configuration section.
#[derive(Deserialize, Clone, Debug)]
struct Heat1dConfig {
    /// Physical domain start coordinate along x [m].
    x_min: f64,
    /// Physical domain end coordinate along x [m].
    x_max: f64,
    /// Completed step counts at which to record spatial temperature profiles.
    snapshot_steps: Vec<usize>,
    /// Output CSV path for recorded spatial temperature profiles (`step,time,x,T`).
    profile_path: String,
}

impl Default for Heat1dConfig {
    fn default() -> Self {
        Self {
            x_min: 0.0,
            x_max: 1.0,
            snapshot_steps: vec![8000, 32000],
            profile_path: "examples/pd_heat_conduction_1d/out/profiles.csv".to_string(),
        }
    }
}

/// Runtime bookkeeping for one-time diagnostics and CSV output.
#[derive(Default)]
struct RunBookkeeping {
    dt_reported: bool,
    csv_initialized: bool,
    dx: f64,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermalDefaultPlugins);

    let heat_cfg = Config::load::<Heat1dConfig>(&mut app, "pd_heat_1d");
    assert!(
        heat_cfg.x_max > heat_cfg.x_min,
        "[pd_heat_1d] x_max must exceed x_min"
    );
    app.add_resource(RunBookkeeping::default());

    app.add_setup_system(setup_1d_volumes, ScheduleSetupSet::PostSetup);
    app.add_update_system(record_and_report, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();
}

/// Rescales `PeriAtom::volume` from `dx^3` to `dx` for `dim = 1` (unit cross-
/// section) and logs the initial discretisation summary.
fn setup_1d_volumes(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    pond: Res<PondConfig>,
    table: Res<PeriMaterialTable>,
    thermal_cfg: Res<ThermalConfig>,
    heat_cfg: Res<Heat1dConfig>,
    mut book: ResMut<RunBookkeeping>,
) {
    let dx = pond
        .lattice
        .as_ref()
        .and_then(|v| v.first())
        .map(|l| l.spacing)
        .expect("pd_heat_conduction_1d requires at least one [[dev_soil_peri.lattice]] block");
    book.dx = dx;

    let nlocal = atoms.nlocal() as usize;
    let mut pd = registry.expect_mut::<PeriAtom>("setup_1d_volumes");
    let th = registry.expect::<PeriThermalAtom>("setup_1d_volumes");

    if thermal_cfg.dim == ThermalDim::One {
        for i in 0..nlocal {
            pd.volume[i] = dx;
        }
    }

    let mut n_phys = 0usize;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for i in 0..nlocal {
        let x = pd.ref_pos[i][0];
        if x >= heat_cfg.x_min && x <= heat_cfg.x_max {
            n_phys += 1;
            t_min = t_min.min(th.temperature[i]);
            t_max = t_max.max(th.temperature[i]);
        }
    }

    let k = thermal_cfg.conductivity;
    let rho_c = if nlocal > 0 {
        th.heat_capacity[0]
    } else {
        1.0
    };
    let alpha = k / rho_c;

    println!(
        "INITIAL npoints={} n_phys={} dx={:.17e} delta={:.17e} m={:.6} k={:.17e} rho_c={:.17e} alpha={:.17e} t_min={:.17e} t_max={:.17e}",
        nlocal,
        n_phys,
        dx,
        table.horizon,
        table.horizon / dx,
        k,
        rho_c,
        alpha,
        t_min,
        t_max
    );
}

/// Logs the explicit stability bound once families exist, writes spatial
/// temperature snapshots at configured steps, and prints completion status.
#[allow(clippy::too_many_arguments)]
fn record_and_report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    heat_cfg: Res<Heat1dConfig>,
    mut book: ResMut<RunBookkeeping>,
) {
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("record_and_report");
    let th = registry.expect::<PeriThermalAtom>("record_and_report");

    let dt = cfg.dt.unwrap_or_else(|| {
        let stage_dt = run_config.current_stage(0).dt;
        if stage_dt > 0.0 {
            stage_dt
        } else {
            atoms.dt
        }
    });

    if !book.dt_reported {
        let bond_store = registry.expect::<BondStore>("record_and_report");
        let map = ThermalTagIndex::build(&atoms);
        let dt_max =
            compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &cfg, &domain, &map);
        println!(
            "STABLE_DT dt={:.17e} dt_max={:.17e} ratio={:.17e}",
            dt,
            dt_max,
            dt / dt_max
        );

        // Report family size and surface correction at the domain midpoint.
        let x_mid = 0.5 * (heat_cfg.x_min + heat_cfg.x_max);
        let mut best_i = 0usize;
        let mut best_dist = f64::INFINITY;
        for i in 0..nlocal {
            let d = (pd.ref_pos[i][0] - x_mid).abs();
            if d < best_dist {
                best_dist = d;
                best_i = i;
            }
        }
        println!(
            "FAMILY mid_x={:.17e} mid_n0={:.1} mid_sc_x={:.17e}",
            pd.ref_pos[best_i][0], pd.n0[best_i], th.surface_correction[best_i][0]
        );
        book.dt_reported = true;
    }

    let completed_steps = run_state.total_cycle + 1;
    let total_steps = run_config.current_stage(0).steps as usize;

    if heat_cfg.snapshot_steps.contains(&completed_steps) {
        let time = completed_steps as f64 * dt;

        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(nlocal);
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for i in 0..nlocal {
            let x = pd.ref_pos[i][0];
            if x >= heat_cfg.x_min && x <= heat_cfg.x_max {
                let t = th.temperature[i];
                pts.push((x, t));
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));

        let path = Path::new(&heat_cfg.profile_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("failed to create profile output directory");
        }
        let file = if !book.csv_initialized {
            let mut f = File::create(path).expect("failed to create profile CSV");
            writeln!(f, "step,time,x,T").expect("failed to write CSV header");
            book.csv_initialized = true;
            f
        } else {
            fs::OpenOptions::new()
                .append(true)
                .open(path)
                .expect("failed to open profile CSV for append")
        };
        let mut writer = BufWriter::new(file);
        for &(x, t) in &pts {
            writeln!(writer, "{completed_steps},{time:.17e},{x:.17e},{t:.17e}")
                .expect("failed to write profile row");
        }
        writer.flush().expect("failed to flush profile CSV");

        let mid_t = if !pts.is_empty() {
            pts[pts.len() / 2].1
        } else {
            f64::NAN
        };
        println!(
            "SNAPSHOT step={completed_steps} time={time:.17e} n_phys={} t_min={t_min:.17e} t_max={t_max:.17e} t_mid={mid_t:.17e}",
            pts.len()
        );
    }

    if completed_steps >= total_steps {
        println!("HEAT_1D_DONE");
    }
}
