//! Steady 1D slab with linear temperature-dependent conductivity k(T) vs the
//! exact Kirchhoff-transform solution.
//!
//! Wires [`PeriThermalPlugin`] (via [`ThermalDefaultPlugins`]) on a 1D point
//! chain of thickness `L` flanked by nonlocal [`FixedLayer`] collars of depth
//! `delta` held at `T_a` (left) and `T_b` (right). Per-point conductivity is
//! configured through `[peri_thermal.conductivity_law]` (`ConductivityLaw::Linear`)
//!
//! ```text
//! k(T) = k0 * (1 + b * (T - t_ref))
//! ```
//!
//! and updated automatically before each step by `PeriThermalPlugin`'s
//! `thermal_update_properties` system; `PeriThermalPlugin` evaluates bond
//! heat exchange with the symmetric harmonic mean
//! `harmonic_conductivity(kappa_i, kappa_j)` and (when enabled) axis-wise
//! surface correction. Explicit forward-Euler stepping relaxes the slab from a
//! linear initial temperature ramp to steady state, where the temperature
//! profile and constant cross-slab heat flux (`plane_crossing_heat_flux`) are
//! compared against the closed-form Kirchhoff-transform solution in
//! `examples/pd_heat_conduction_1d/reference.py`.
//!
//! ```bash
//! cargo run --release --example pd_heat_kt_slab \
//!   --no-default-features --features precision-double -- \
//!   examples/pd_heat_kt_slab/config.toml
//! ```

use soil_peri_core::prelude::*;
use serde::Deserialize;

/// The `[kt_slab]` configuration section: slab geometry, boundary temperatures,
/// 1D spacing, and reporting cadence.
#[derive(Deserialize, Clone, Copy, Debug)]
struct KtSlabConfig {
    /// Slab thickness L [m] (interior occupies `0 < x < length`).
    length: f64,
    /// Left-face prescribed temperature T_a [K].
    t_a: f64,
    /// Right-face prescribed temperature T_b [K].
    t_b: f64,
    /// Uniform 1D lattice spacing dx [m] (assigned to `PeriAtom::volume` for `dim = 1`).
    spacing: f64,
    /// Steps between convergence digest lines.
    report_every: usize,
}

impl Default for KtSlabConfig {
    fn default() -> Self {
        Self {
            length: 1.0,
            t_a: 300.0,
            t_b: 500.0,
            spacing: 0.0125,
            report_every: 10_000,
        }
    }
}

impl KtSlabConfig {
    #[inline]
    fn qdot_scale(&self, k0: f64) -> f64 {
        k0 * (self.t_b - self.t_a).abs() / (self.length * self.length)
    }
}

/// Extracts `(k0, b)` from `[peri_thermal.conductivity_law]` (falling back to
/// `(cfg.conductivity, 0.0)` for constant, tabulated, or unconfigured laws).
#[inline]
fn conductivity_params(cfg: &ThermalConfig) -> (f64, f64) {
    match &cfg.conductivity_law {
        Some(ConductivityLaw::Linear { k0, b, .. }) => (*k0, *b),
        Some(ConductivityLaw::Constant { k0 }) => (*k0, 0.0),
        _ => (cfg.conductivity, 0.0),
    }
}

#[derive(Default)]
struct RunDiagnostics {
    init_dt_reported: bool,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermalDefaultPlugins);

    let slab = Config::load::<KtSlabConfig>(&mut app, "kt_slab");
    assert!(slab.length > 0.0, "[kt_slab] length must be > 0");
    assert!(slab.spacing > 0.0, "[kt_slab] spacing must be > 0");
    app.add_resource(RunDiagnostics::default());

    app.add_setup_system(init_kt_slab, ScheduleSetupSet::PostSetup);
    app.add_update_system(
        report_and_dump,
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();
}

/// Assigns 1D point volumes (`dx`), linear initial temperature ramp across
/// `[0, L]` with collar values `T_a` and `T_b`, and matching initial `k(T)`.
fn init_kt_slab(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    slab: Res<KtSlabConfig>,
    cfg: Res<ThermalConfig>,
) {
    let (k0, b) = conductivity_params(&cfg);
    assert!(k0 > 0.0, "[peri_thermal] k0 must be > 0");
    assert!(
        cfg.conductivity_at(slab.t_a) > 0.0,
        "k(T_a) must be strictly positive"
    );
    assert!(
        cfg.conductivity_at(slab.t_b) > 0.0,
        "k(T_b) must be strictly positive"
    );

    let nlocal = atoms.nlocal() as usize;
    let mut pd = registry.expect_mut::<PeriAtom>("init_kt_slab");
    let mut th = registry.expect_mut::<PeriThermalAtom>("init_kt_slab");

    let mut n_interior = 0usize;
    let mut n_low = 0usize;
    let mut n_high = 0usize;

    for i in 0..nlocal {
        if cfg.dim == ThermalDim::One {
            pd.volume[i] = slab.spacing;
        }
        let x = pd.ref_pos[i][0];
        let t0 = if x <= 0.0 {
            n_low += 1;
            slab.t_a
        } else if x >= slab.length {
            n_high += 1;
            slab.t_b
        } else {
            n_interior += 1;
            slab.t_a + (x / slab.length) * (slab.t_b - slab.t_a)
        };
        th.temperature[i] = t0;
        th.conductivity[i] = cfg.conductivity_at(t0);
    }

    println!(
        "INIT nlocal={} n_low={} n_interior={} n_high={} L={:.17e} Ta={:.17e} Tb={:.17e} k0={:.17e} b={:.17e} dx={:.17e}",
        nlocal,
        n_low,
        n_interior,
        n_high,
        slab.length,
        slab.t_a,
        slab.t_b,
        k0,
        b,
        slab.spacing,
    );
}

/// Reports stability ratios, periodic steady-state residuals, and on the final
/// step prints cross-slab heat fluxes and the sorted interior temperature profile.
#[allow(clippy::too_many_arguments)]
fn report_and_dump(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    slab: Res<KtSlabConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    mut diag: ResMut<RunDiagnostics>,
) {
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("report_and_dump");
    let th = registry.expect::<PeriThermalAtom>("report_and_dump");
    let bond_store = registry.expect::<BondStore>("report_and_dump");

    let dt = cfg.active_dt(&atoms, &run_config);

    if !diag.init_dt_reported {
        let map = ThermalTagIndex::build(&atoms);
        let dt_max =
            compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &cfg, &domain, &map);
        println!(
            "STABLE_DT_INIT dt={:.17e} dt_max={:.17e} ratio={:.17e}",
            dt,
            dt_max,
            dt / dt_max
        );
        diag.init_dt_reported = true;
    }

    let step = run_state.total_cycle;
    let total_steps = run_config.current_stage(0).steps as usize;
    let last = step + 1 >= total_steps;
    let report_every = slab.report_every.max(1);
    if !step.is_multiple_of(report_every) && !last {
        return;
    }

    let (k0, _) = conductivity_params(&cfg);
    let scale = slab.qdot_scale(k0).max(1.0e-30);
    let mut max_qdot = 0.0f64;
    for i in 0..nlocal {
        let x = pd.ref_pos[i][0];
        if x > 0.0 && x < slab.length {
            max_qdot = max_qdot.max(th.heat_rate[i].abs());
        }
    }
    let resid_rel = max_qdot / scale;
    println!("DIGEST step={step} resid_rel={resid_rel:.17e} max_qdot={max_qdot:.17e}");

    if last {
        let map = ThermalTagIndex::build(&atoms);
        let dt_max_final =
            compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &cfg, &domain, &map);
        println!(
            "STABLE_DT_FINAL dt={:.17e} dt_max={:.17e} ratio={:.17e}",
            dt,
            dt_max_final,
            dt / dt_max_final
        );

        for frac in [0.25, 0.50, 0.75] {
            let x_cut = frac * slab.length;
            let q_pd = plane_crossing_heat_flux(
                0,
                x_cut,
                &atoms,
                &pd,
                &th,
                &bond_store,
                &table,
                &cfg,
                &map,
            );
            println!("FLUX frac={frac:.2} x={x_cut:.17e} q_pd={q_pd:.17e}");
        }

        let mut interior: Vec<(f64, f64, f64, f64)> = Vec::new();
        for i in 0..nlocal {
            let x = pd.ref_pos[i][0];
            if x > 0.0 && x < slab.length {
                interior.push((x, th.temperature[i], th.conductivity[i], th.heat_rate[i]));
            }
        }
        interior.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (x, temp, cond, qdot) in interior {
            println!("POINT x={x:.17e} T={temp:.17e} k={cond:.17e} q_dot={qdot:.17e}");
        }
        println!("KT_SLAB_DONE");
    }
}
