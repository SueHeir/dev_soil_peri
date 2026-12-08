//! Smoke gate: discrete thermal energy conservation in an insulated 3D block.
//!
//! Wires [`PeriThermalPlugin`] (via [`ThermalDefaultPlugins`]) on a 3D block
//! with no fixed boundary layers (all six faces free/insulated) and a strongly
//! non-uniform initial temperature field. Explicit forward-Euler stepping with
//! the symmetric pairwise heat-exchange kernel in `soil_peri_thermal::kernel` must
//! conserve total thermal energy `E(t) = sum_i (rho*c)_i * V_i * T_i(t)` to
//! floating-point round-off while relaxing the temperature gradient toward the
//! heat-capacity-weighted mean `T_eq`.
//!
//! Modes selected by `PERI_THERMAL_CASE`:
//! - `uniform` (default): uniform conductivity `k` and volumetric heat capacity
//!   `rho * c_p` from `config.toml`.
//! - `heterogeneous`: spatially varying conductivity `k(x)` and volumetric heat
//!   capacity `(rho * c)(z)`, exercising `harmonic_conductivity` and
//!   `boundary::bond_correction` (when `surface_correction = true` in config).
//!
//! ```bash
//! PERI_THERMAL_CASE=uniform cargo run --release --example th_insulated_block \
//!   --no-default-features --features precision-double -- \
//!   examples/th_insulated_block/config.toml
//! ```

use soil_peri_core::prelude::*;

/// Reference box extents [m] (must match `[[dev_soil_peri.lattice]]`).
const BOX_L: [f64; 3] = [0.01, 0.005, 0.005];
/// Steps between digest lines.
const DIGEST_EVERY: usize = 200;

#[derive(Clone, Debug)]
struct SmokeCase {
    name: String,
    heterogeneous: bool,
}

#[derive(Clone, Debug, Default)]
struct InitialBaseline {
    energy0: f64,
    t_eq: f64,
    t_min0: f64,
    t_max0: f64,
    dt_reported: bool,
}

fn main() {
    let case_name = std::env::var("PERI_THERMAL_CASE").unwrap_or_else(|_| "uniform".to_string());
    let heterogeneous = match case_name.as_str() {
        "uniform" => false,
        "heterogeneous" => true,
        other => panic!("PERI_THERMAL_CASE must be 'uniform' or 'heterogeneous', got '{other}'"),
    };

    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(ThermalDefaultPlugins);
    app.add_resource(SmokeCase {
        name: case_name.clone(),
        heterogeneous,
    });
    app.add_resource(InitialBaseline::default());

    println!("CASE {case_name}");

    app.add_setup_system(init_temperature_and_properties, ScheduleSetupSet::PostSetup);
    app.add_update_system(report_digest, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();
}

/// Applies a smooth, strongly non-uniform initial temperature distribution and
/// (in `heterogeneous` mode) spatially varying `k(x)` and `(rho*c)(z)`.
fn init_temperature_and_properties(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    case: Res<SmokeCase>,
    mut baseline: ResMut<InitialBaseline>,
) {
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("init_temperature_and_properties");
    let mut th = registry.expect_mut::<PeriThermalAtom>("init_temperature_and_properties");

    let mut total_cap = 0.0f64;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;

    for i in 0..nlocal {
        let x = pd.ref_pos[i][0] / BOX_L[0];
        let y = pd.ref_pos[i][1] / BOX_L[1];
        let z = pd.ref_pos[i][2] / BOX_L[2];

        let t0 = 300.0
            + 100.0 * (std::f64::consts::PI * x).cos()
            + 40.0 * (y - 0.5)
            - 20.0 * (z - 0.5);
        th.temperature[i] = t0;

        if case.heterogeneous {
            th.conductivity[i] = 20.0 + 60.0 * x;
            th.heat_capacity[i] *= 0.8 + 0.4 * z;
        }

        total_cap += th.heat_capacity[i] * pd.volume[i];
        t_min = t_min.min(t0);
        t_max = t_max.max(t0);
    }

    let e0 = compute_thermal_energy(&pd, &th, nlocal);
    let t_eq = e0 / total_cap;
    let spread = t_max - t_min;

    baseline.energy0 = e0;
    baseline.t_eq = t_eq;
    baseline.t_min0 = t_min;
    baseline.t_max0 = t_max;

    println!(
        "INITIAL case={} npoints={} energy={:.17e} t_eq={:.17e} t_min={:.17e} t_max={:.17e} spread={:.17e}",
        case.name, nlocal, e0, t_eq, t_min, t_max, spread
    );
}

/// Prints the explicit stability bound once families exist, followed by
/// periodic and final energy-conservation / equilibration digests.
#[allow(clippy::too_many_arguments)]
fn report_digest(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    mut baseline: ResMut<InitialBaseline>,
) {
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("report_digest");
    let th = registry.expect::<PeriThermalAtom>("report_digest");

    if !baseline.dt_reported {
        let bond_store = registry.expect::<BondStore>("report_digest");
        let map = ThermalTagIndex::build(&atoms);
        let dt_max =
            compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &cfg, &domain, &map);
        let dt = cfg.dt.unwrap_or_else(|| {
            let stage_dt = run_config.current_stage(0).dt;
            if stage_dt > 0.0 {
                stage_dt
            } else {
                atoms.dt
            }
        });
        println!(
            "STABLE_DT dt={:.17e} dt_max={:.17e} ratio={:.17e}",
            dt,
            dt_max,
            dt / dt_max
        );
        baseline.dt_reported = true;
    }

    let step = run_state.total_cycle;
    let last = step + 1 >= run_config.current_stage(0).steps as usize;
    if !step.is_multiple_of(DIGEST_EVERY) && !last {
        return;
    }

    let energy = compute_thermal_energy(&pd, &th, nlocal);
    let rel_drift = (energy - baseline.energy0).abs() / baseline.energy0.abs();
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut max_dev_eq = 0.0f64;
    for &t in &th.temperature[..nlocal] {
        t_min = t_min.min(t);
        t_max = t_max.max(t);
        max_dev_eq = max_dev_eq.max((t - baseline.t_eq).abs());
    }
    let spread = t_max - t_min;

    println!(
        "DIGEST step={step} energy={energy:.17e} rel_drift={rel_drift:.17e} t_min={t_min:.17e} t_max={t_max:.17e} spread={spread:.17e} max_dev_eq={max_dev_eq:.17e}"
    );

    if last {
        println!("THERMAL_SMOKE_DONE");
    }
}
