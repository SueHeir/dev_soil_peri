//! Rigid-skeleton 1-D nonlocal Darcy pore-pressure diffusion — δ- and m-convergence.
//!
//! A 3-D porous slab, periodic in `y` and `z` so every point carries a complete
//! transverse horizon with zero lateral surface effect, is held with a rigid
//! skeleton (`couple_dilatation_rate = false`, `apply_effective_stress = false`,
//! no mechanical time integration). Nonlocal pore-pressure diffusion is advanced
//! solely by [`peri_poro::poro_darcy_update`] (with [`peri_poro::PeriPoroDataPlugin`]).
//!
//! The interior `x ∈ [x_min, x_max]` starts at uniform pore pressure `p_right`.
//! Nonlocal Dirichlet collars of thickness `δ` are held at `p_left` on
//! `x < x_min` and `p_right` on `x > x_max` using `PeriPoroAtom::fixed_pressure`.
//! For times with diffusion length `2 sqrt(D t) << (x_max - x_min)`, where
//! `D = k_0 / (mu * S)`, the classical local continuum limit is the semi-infinite
//! error-function solution:
//!
//! ```text
//! p(x, t) = p_left + (p_right - p_left) * erf((x - x_min) / (2 * sqrt(D * t)))
//! ```
//!
//! ```bash
//! cargo run --release --example pd_pressure_diffusion_1d --no-default-features \
//!   --features precision-double -- examples/pd_pressure_diffusion_1d/config.toml
//! ```

use peri_core::peri_state::state_ghost_sync;
use peri_core::prelude::*;
use peri_poro::{compute_stable_dt, poro_darcy_update, PeriPoroAtom, PeriPoroDataPlugin, PoroConfig};
use serde::Deserialize;

/// The `[diffusion]` configuration section: domain, boundary pressures, and reporting.
#[derive(Deserialize, Clone, Copy, Debug)]
struct DiffusionConfig {
    /// Start of the interior 1-D diffusion domain [m]. Points with `x < x_min`
    /// form the left Dirichlet collar.
    x_min: f64,
    /// End of the interior 1-D diffusion domain [m]. Points with `x > x_max`
    /// form the right Dirichlet collar.
    x_max: f64,
    /// Prescribed pore pressure on the left collar (`x < x_min`) [Pa].
    p_left: f64,
    /// Initial interior pore pressure and right-collar pressure (`x > x_max`) [Pa].
    p_right: f64,
    /// Steps between progress reports.
    report_every: usize,
}

impl Default for DiffusionConfig {
    fn default() -> Self {
        Self {
            x_min: 0.0,
            x_max: 1.0,
            p_left: 0.0,
            p_right: 1.0e5,
            report_every: 100,
        }
    }
}

#[derive(Default)]
struct DiffusionMonitor {
    dt_crit: Option<f64>,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);

    let diff = Config::load::<DiffusionConfig>(&mut app, "diffusion");
    assert!(
        diff.x_max > diff.x_min,
        "[diffusion] x_max must be greater than x_min"
    );
    app.add_resource(DiffusionMonitor::default());
    let _ = diff;

    app.add_setup_system(
        init_diffusion_ic_and_bc.after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );
    // Rigid skeleton: skip mechanical dilatation and force passes; forward
    // pore_pressure/mobility to periodic ghosts and advance nonlocal Darcy
    // diffusion via peri_poro::poro_darcy_update.
    app.add_update_system(state_ghost_sync, ParticleSimScheduleSet::PreForce);
    app.add_update_system(poro_darcy_update, ParticleSimScheduleSet::PostForce);
    app.add_update_system(
        monitor_and_report,
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
}

/// Sets `atoms.dt` from `[run]` and applies the step initial condition and
/// nonlocal Dirichlet collar masks on `PeriPoroAtom`.
fn init_diffusion_ic_and_bc(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    run_config: Res<RunConfig>,
    diff: Res<DiffusionConfig>,
) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }

    let pd = registry.expect::<PeriAtom>("init_diffusion_ic_and_bc");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("init_diffusion_ic_and_bc");
    let nlocal = atoms.nlocal() as usize;

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        if x0 < diff.x_min {
            poro.pore_pressure[i] = diff.p_left;
            poro.fixed_pressure[i] = 1.0;
        } else if x0 > diff.x_max {
            poro.pore_pressure[i] = diff.p_right;
            poro.fixed_pressure[i] = 1.0;
        } else {
            poro.pore_pressure[i] = diff.p_right;
            poro.fixed_pressure[i] = 0.0;
        }
    }
}

/// Tracks the critical explicit Darcy timestep, checks transverse uniformity
/// and collar enforcement, and prints the final 1-D pressure profile.
#[allow(clippy::too_many_arguments)]
fn monitor_and_report(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    diff: Res<DiffusionConfig>,
    mut monitor: ResMut<DiffusionMonitor>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }

    let pd = registry.expect::<PeriAtom>("monitor_and_report");
    let poro = registry.expect::<PeriPoroAtom>("monitor_and_report");
    let bond_store = registry.expect::<BondStore>("monitor_and_report");

    if monitor.dt_crit.is_none() && bond_store.bonds.len() >= nlocal {
        let map = tag_index_map(&atoms);
        let dt_crit =
            compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);
        monitor.dt_crit = Some(dt_crit);
    }

    let step = run_state.total_cycle;
    let total_steps = run_config.current_stage(0).steps as usize;
    let last = step + 1 >= total_steps;
    let report_every = diff.report_every.max(1);
    if !step.is_multiple_of(report_every) && !last {
        return;
    }

    let t_now = (step + 1) as f64 * atoms.dt;
    let dx = cell_spacing(pd.volume[0]);
    let delta = table.horizon;
    let p_scale = (diff.p_right - diff.p_left).abs().max(1.0);

    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;
    let mut max_left_err = 0.0f64;
    let mut max_right_err = 0.0f64;
    let mut max_disp = 0.0f64;
    let mut n_interior = 0usize;

    // Bin interior points by integer x-cell index relative to x_min.
    let nx_est = ((diff.x_max - diff.x_min) / dx).round().max(1.0) as usize;
    let mut slice_x_sum = vec![0.0f64; nx_est];
    let mut slice_p_sum = vec![0.0f64; nx_est];
    let mut slice_p_min = vec![f64::INFINITY; nx_est];
    let mut slice_p_max = vec![f64::NEG_INFINITY; nx_est];
    let mut slice_count = vec![0usize; nx_est];

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let p = poro.pore_pressure[i];
        #[allow(clippy::useless_conversion)]
        let disp = ((f64::from(atoms.pos[i][0]) - x0[0]).powi(2)
            + (f64::from(atoms.pos[i][1]) - x0[1]).powi(2)
            + (f64::from(atoms.pos[i][2]) - x0[2]).powi(2))
        .sqrt();
        max_disp = max_disp.max(disp);

        if x0[0] < diff.x_min {
            max_left_err = max_left_err.max((p - diff.p_left).abs() / p_scale);
        } else if x0[0] > diff.x_max {
            max_right_err = max_right_err.max((p - diff.p_right).abs() / p_scale);
        } else {
            n_interior += 1;
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            let ix = (((x0[0] - diff.x_min) / dx).floor() as isize)
                .clamp(0, (nx_est as isize) - 1) as usize;
            slice_x_sum[ix] += x0[0];
            slice_p_sum[ix] += p;
            slice_p_min[ix] = slice_p_min[ix].min(p);
            slice_p_max[ix] = slice_p_max[ix].max(p);
            slice_count[ix] += 1;
        }
    }

    let mut max_transverse_rel = 0.0f64;
    let mut nx_interior = 0usize;
    for ix in 0..nx_est {
        if slice_count[ix] > 0 {
            nx_interior += 1;
            let spread = (slice_p_max[ix] - slice_p_min[ix]) / p_scale;
            max_transverse_rel = max_transverse_rel.max(spread);
        }
    }

    println!(
        "DIFF step={step} t={t_now:.6e} min_p={min_p:.6e} max_p={max_p:.6e} transverse_rel={max_transverse_rel:.3e}"
    );

    if last {
        let dt_crit = monitor.dt_crit.unwrap_or(f64::NAN);
        let k0 = poro_cfg.permeability.eval(0.0);
        let diffusivity = k0 / (poro_cfg.viscosity * poro_cfg.storage);

        println!(
            "RESULT npoints={nlocal} n_interior={n_interior} nx_interior={nx_interior} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} steps={total_steps} dt={:.17e} dt_crit={dt_crit:.17e} t_end={t_now:.17e}",
            delta / dx,
            atoms.dt
        );
        println!(
            "RESULT k0={k0:.17e} viscosity={:.17e} storage={:.17e} diffusivity={diffusivity:.17e} p_left={:.17e} p_right={:.17e}",
            poro_cfg.viscosity, poro_cfg.storage, diff.p_left, diff.p_right
        );
        println!(
            "RESULT min_p={min_p:.17e} max_p={max_p:.17e} max_left_collar_err={max_left_err:.17e} max_right_collar_err={max_right_err:.17e} max_transverse_rel={max_transverse_rel:.17e} max_disp={max_disp:.17e}"
        );

        for ix in 0..nx_est {
            let count = slice_count[ix];
            if count > 0 {
                let x_mean = slice_x_sum[ix] / (count as f64);
                let p_mean = slice_p_sum[ix] / (count as f64);
                let p_spread = slice_p_max[ix] - slice_p_min[ix];
                println!("PROFILE {x_mean:.17e} {p_mean:.17e} {p_spread:.17e}");
            }
        }
        println!("PRESSURE_DIFFUSION_1D_DONE");
    }
}
