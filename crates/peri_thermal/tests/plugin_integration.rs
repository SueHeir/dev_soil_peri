//! End-to-end integration tests for `PeriThermalPlugin` wired into a GRASS `App`.

use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use peri_thermal::{
    compute_thermal_energy, PeriThermalAtom, PeriThermalPlugin, ThermalConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, CommunicationPlugin, Config, DomainPlugin, GroupPlugin,
    NeighborPlugin, ParticleSimScheduleSet, RunConfig, RunPlugin, RunState, ScheduleSetupSet,
};

#[derive(Clone, Default)]
struct ThermalRecord {
    energies: Vec<f64>,
    t_min: Vec<f64>,
    t_max: Vec<f64>,
    final_temps: Vec<(f64, f64)>,
}

#[derive(Clone)]
struct Recorder(Arc<Mutex<ThermalRecord>>);

fn build_test_app(toml_cfg: &str) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_cfg));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);
    app
}

fn record_diagnostics(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    rec: Res<Recorder>,
) {
    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("record_diagnostics");
    let th = registry.expect::<PeriThermalAtom>("record_diagnostics");
    let energy = compute_thermal_energy(&pd, &th, nlocal);
    let tmin = th.temperature[..nlocal]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let tmax = th.temperature[..nlocal]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let mut guard = rec.0.lock().expect("recorder lock");
    guard.energies.push(energy);
    guard.t_min.push(tmin);
    guard.t_max.push(tmax);

    let last = run_state.total_cycle + 1 >= run_config.current_stage(0).steps as usize;
    if last {
        guard.final_temps = (0..nlocal)
            .map(|i| (pd.ref_pos[i][0], th.temperature[i]))
            .collect();
    }
}

#[test]
fn app_insulated_block_conserves_energy_uniform_and_surface_corrected() {
    for (surface_correction, vary_k) in [(false, false), (true, true)] {
        let toml_cfg = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.008
y_low = -0.002
y_high = 0.006
z_low = -0.002
z_high = 0.006
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 1.0e11
density = 7850.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [0.0, 0.0, 0.0]
max = [0.006, 0.004, 0.004]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 50.0
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = {surface_correction}

[run]
steps = 300
dt = 1.0e-3
thermo = 300
"#
        );

        let rec = Recorder(Arc::new(Mutex::new(ThermalRecord::default())));
        let mut app = build_test_app(&toml_cfg);
        app.add_resource(rec.clone());

        let init_profile = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_profile");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_profile");
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0] / 0.006;
                let y = pd.ref_pos[i][1] / 0.004;
                th.temperature[i] = 300.0 + 100.0 * (std::f64::consts::PI * x).cos() + 20.0 * (y - 0.5);
                if vary_k {
                    th.conductivity[i] = 20.0 + 60.0 * x;
                }
            }
        };

        app.add_setup_system(init_profile, ScheduleSetupSet::PostSetup);
        app.add_update_system(record_diagnostics, ParticleSimScheduleSet::PostFinalIntegration);
        app.start();

        let data = rec.0.lock().expect("recorder lock");
        assert_eq!(data.energies.len(), 300, "expected 300 recorded steps");

        let e0 = data.energies[0];
        let max_rel_drift = data
            .energies
            .iter()
            .map(|&e| (e - e0).abs() / e0.abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_rel_drift < 1e-12,
            "surface_correction={surface_correction}, vary_k={vary_k}: max relative energy drift {max_rel_drift:.3e} >= 1e-12"
        );

        // Verify thermal diffusion actually occurred (spread decreased).
        let spread0 = data.t_max[0] - data.t_min[0];
        let spread_end = *data.t_max.last().unwrap() - *data.t_min.last().unwrap();
        assert!(
            spread_end < 0.7 * spread0,
            "temperature spread did not decay: spread0={spread0}, spread_end={spread_end}"
        );

        // Verify discrete maximum principle (no overshoot).
        for (&tmin, &tmax) in data.t_min.iter().zip(data.t_max.iter()) {
            assert!(tmin >= data.t_min[0] - 1e-12);
            assert!(tmax <= data.t_max[0] + 1e-12);
        }
    }
}

#[test]
fn app_fixed_layer_boundaries_enforce_dirichlet_temperatures() {
    let toml_cfg = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.004
x_high = 0.014
y_low = -0.002
y_high = 0.005
z_low = -0.002
z_high = 0.005
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 1.0e11
density = 2000.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [-0.003, 0.0, 0.0]
max = [0.013, 0.003, 0.003]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 25.0
specific_heat = 500.0
initial_temperature = 350.0
surface_correction = false

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.003
value = 300.0

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = 0.010
depth = 0.003
value = 400.0

[run]
steps = 400
dt = 1.0e-3
thermo = 400
"#;

    let rec = Recorder(Arc::new(Mutex::new(ThermalRecord::default())));
    let mut app = build_test_app(toml_cfg);
    app.add_resource(rec.clone());
    app.add_update_system(record_diagnostics, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();

    let cfg: ThermalConfig = toml::from_str(
        r#"
[[fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.003
value = 300.0

[[fixed_layers]]
axis = 0
side = "high"
face = 0.010
depth = 0.003
value = 400.0
"#,
    )
    .expect("fixed_layers parse");

    let data = rec.0.lock().expect("recorder lock");
    assert!(!data.final_temps.is_empty());

    let mut low_count = 0usize;
    let mut high_count = 0usize;
    let mut interior_cold_side = Vec::new();
    let mut interior_hot_side = Vec::new();

    for &(x, t) in &data.final_temps {
        if cfg.fixed_layers[0].contains([x, 0.0, 0.0]) {
            assert!((t - 300.0).abs() < 1e-12, "low fixed layer drifted: x={x}, T={t}");
            low_count += 1;
        } else if cfg.fixed_layers[1].contains([x, 0.0, 0.0]) {
            assert!((t - 400.0).abs() < 1e-12, "high fixed layer drifted: x={x}, T={t}");
            high_count += 1;
        } else {
            assert!(
                (300.0 - 1e-12..=400.0 + 1e-12).contains(&t),
                "interior temperature out of bounds: x={x}, T={t}"
            );
            if x < 0.005 {
                interior_cold_side.push(t);
            } else {
                interior_hot_side.push(t);
            }
        }
    }

    assert!(low_count > 0 && high_count > 0);
    let mean_cold: f64 = interior_cold_side.iter().sum::<f64>() / interior_cold_side.len() as f64;
    let mean_hot: f64 = interior_hot_side.iter().sum::<f64>() / interior_hot_side.len() as f64;
    assert!(
        mean_cold < 350.0 && mean_hot > 350.0,
        "interior did not develop expected gradient: mean_cold={mean_cold}, mean_hot={mean_hot}"
    );
}
