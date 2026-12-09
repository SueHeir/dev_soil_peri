//! End-to-end integration tests for `PeriThermalPlugin` wired into a GRASS `App`.

use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
use soil_peri_thermal::{
    compute_thermal_energy, plane_crossing_heat_flux, PeriThermalAtom, PeriThermalPlugin,
    ThermalConfig, ThermalTagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, DomainPlugin, GroupPlugin,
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

fn app_flux_layer_conserves_injected_energy_and_linear_kt_runs() {
    let toml_cfg = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.012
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
min = [0.0, 0.0, 0.0]
max = [0.010, 0.003, 0.003]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity = 20.0
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[peri_thermal.conductivity_law]
law = "linear"
k0 = 20.0
b = 0.005
t_ref = 300.0

[[peri_thermal.flux_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.001
flux = 5.0e4

[run]
steps = 200
dt = 5.0e-4
thermo = 200
"#;

    let rec = Recorder(Arc::new(Mutex::new(ThermalRecord::default())));
    let mut app = build_test_app(toml_cfg);
    app.add_resource(rec.clone());
    app.add_update_system(record_diagnostics, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();

    let data = rec.0.lock().expect("recorder lock");
    assert_eq!(data.energies.len(), 200);
    // Lattice has 10 points along x (x = 0.0005..0.0095) and 3x3 = 9 points in yz (area = 0.003*0.003 = 9e-6 m^2).
    // Flux layer [0, 0.001] contains exactly 1 x-plane (9 points, volume = 9e-9 m^3).
    // Power = (flux / depth) * V_layer = (5e4 / 1e-3) * 9e-9 = 0.45 W.
    // Over 199 intervals between recorded step 0 and step 199 (dt = 5e-4 s), dE = 0.45 * 199 * 5e-4 J.
    let expected_de = 5.0e4 * (0.003 * 0.003) * (199.0 * 5.0e-4);
    let actual_de = data.energies[199] - data.energies[0];
    let rel_err = (actual_de - expected_de).abs() / expected_de;
    assert!(
        rel_err < 1e-11,
        "flux-layer energy balance error too large: actual_de={actual_de}, expected_de={expected_de}, rel_err={rel_err:.3e}"
    );
}

fn app_state_thermomech_with_eigenstrain_hook_zero_force_at_free_expansion() {
    use soil_peri_state::PeriStatePlugin;
    use soil_peri_thermal::{EigenstrainHook, PeriThermoMechPlugin};
    use soil_verlet::VelocityVerletPlugin;

    let alpha = 2.0e-5_f64;
    let d_t = 50.0_f64;
    let eig = -0.003_f64; // prescribed shrinkage
    let total_strain = alpha * d_t + eig;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.003
x_high = 0.009
y_low = -0.003
y_high = 0.009
z_low = -0.003
z_high = 0.009
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0036
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
poisson_ratio = 0.3
density = 1500.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.006, 0.006, 0.006]
spacing = 0.001

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = 350.0
reference_temperature = 300.0
thermal_expansion = {alpha}
update_temperature = false

[run]
steps = 2
dt = 1.0e-9
thermo = 2
"#
    );

    let max_force = Arc::new(Mutex::new(0.0f64));
    let sink = Arc::clone(&max_force);

    let mut app = App::new();
    app.add_resource(Config::from_str(&toml_cfg));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriStatePlugin)
        .add_plugins(PeriThermalPlugin)
        .add_plugins(PeriThermoMechPlugin);
    app.add_resource(EigenstrainHook::new(move |_i, _x, _t| eig));
    app.validate_capability_contracts();

    // After step 0 builds the reference family at ref_pos, place points at the
    // exact free-expansion + eigenstrain displacement u = total_strain * ref_pos.
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>, run_state: Res<RunState>| {
            if run_state.total_cycle == 1 {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("apply_free_disp");
                for i in 0..nlocal {
                    for a in 0..3 {
                        atoms.pos[i][a] =
                            (pd.ref_pos[i][a] * (1.0 + total_strain)) as soil_core::Real;
                        atoms.vel[i][a] = 0.0;
                    }
                }
            }
        },
        ParticleSimScheduleSet::PostInitialIntegration,
    );

    app.add_update_system(
        move |atoms: Res<Atom>, run_state: Res<RunState>| {
            if run_state.total_cycle == 1 {
                let nlocal = atoms.nlocal() as usize;
                let mut mf = 0.0f64;
                for f in &atoms.force[..nlocal] {
                    for &comp in f {
                        mf = mf.max(comp.abs());
                    }
                }
                *sink.lock().unwrap() = mf;
            }
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
    let mf = *max_force.lock().unwrap();
    assert!(
        mf < 1e-10,
        "free expansion + eigenstrain shrinkage should yield zero force everywhere, got max |F| = {mf:.3e}"
    );
}

fn app_linear_conductivity_law_and_plane_flux() {
    let toml_cfg = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.005
x_high = 0.015
y_low = -0.002
y_high = 0.004
z_low = -0.002
z_high = 0.004
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0035
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.0030001

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [-0.003, 0.0, 0.0]
max = [0.013, 0.001, 0.001]
spacing = 0.001

[peri_thermal]
dim = 1
conductivity = 1.0
heat_capacity = 1.0
initial_temperature = 300.0
surface_correction = true

[peri_thermal.conductivity_law]
law = "linear"
k0 = 1.0
b = 0.01
t_ref = 300.0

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
value = 500.0

[run]
steps = 200
dt = 1.0e-7
thermo = 200
"#;

    #[derive(Clone, Default)]
    struct FluxCapture {
        q_mid: f64,
        k_low: f64,
        k_high: f64,
    }
    #[derive(Clone)]
    struct CaptureRes(Arc<Mutex<FluxCapture>>);

    let cap = CaptureRes(Arc::new(Mutex::new(FluxCapture::default())));
    let mut app = build_test_app(toml_cfg);
    app.add_resource(cap.clone());

    let set_1d_vol = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
        let nlocal = atoms.nlocal() as usize;
        let mut pd = registry.expect_mut::<PeriAtom>("set_1d_vol");
        pd.volume[..nlocal].fill(0.001);
    };

    let capture_final = |atoms: Res<Atom>,
                         registry: Res<AtomDataRegistry>,
                         table: Res<soil_peri_atom::PeriMaterialTable>,
                         cfg: Res<ThermalConfig>,
                         run_state: Res<RunState>,
                         run_config: Res<RunConfig>,
                         cap: Res<CaptureRes>| {
        if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
            return;
        }
        let nlocal = atoms.nlocal() as usize;
        let pd = registry.expect::<PeriAtom>("capture_final");
        let th = registry.expect::<PeriThermalAtom>("capture_final");
        let bond_store = registry.expect::<BondStore>("capture_final");
        let map = ThermalTagIndex::build(&atoms);

        let q =
            plane_crossing_heat_flux(0, 0.005, &atoms, &pd, &th, &bond_store, &table, &cfg, &map);
        let mut k_low = f64::INFINITY;
        let mut k_high = f64::NEG_INFINITY;
        for &k in &th.conductivity[..nlocal] {
            k_low = k_low.min(k);
            k_high = k_high.max(k);
        }
        let mut guard = cap.0.lock().expect("capture lock");
        guard.q_mid = q;
        guard.k_low = k_low;
        guard.k_high = k_high;
    };

    app.add_setup_system(set_1d_vol, ScheduleSetupSet::PostSetup);
    app.add_update_system(capture_final, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();

    let res = cap.0.lock().expect("capture lock");
    assert!(
        (res.k_low - 1.0).abs() < 1e-12,
        "expected k(300K)=1.0, got {}",
        res.k_low
    );
    assert!(
        (res.k_high - 3.0).abs() < 1e-12,
        "expected k(500K)=3.0, got {}",
        res.k_high
    );
    // Heat flows from hot right (500 K) toward cold left (300 K) -> negative +x flux.
    assert!(
        res.q_mid < 0.0 && res.q_mid.is_finite(),
        "expected negative +x heat flux, got {}",
        res.q_mid
    );
}

fn app_mirror_fixed_layer_preserves_exact_linear_steady_state() {
    // 1D bar x in [0, 1] flanked by 2*delta mirror-image Dirichlet collars at
    // T(0) = 20 K and T(1) = 100 K. The classical linear profile T(x) = 20 + 80*x
    // is an exact discrete fixed point under mirror collars, whereas constant
    // collars drift due to their O(delta) boundary-layer shift.
    let make_cfg = |mode: &str| {
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.35
x_high = 1.35
y_low = -0.1
y_high = 0.1
z_low = -0.1
z_high = 0.1
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.16
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.1500015

[[dev_soil_peri.materials]]
name = "generic"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [-0.30, 0.0, 0.0]
max = [1.30, 0.05, 0.05]
spacing = 0.05
dim = 1

[peri_thermal]
dim = 1
conductivity = 1.0
specific_heat = 1.0
initial_temperature = 60.0
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = 0.30
value = 20.0
mode = "{mode}"

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = 1.0
depth = 0.30
value = 100.0
mode = "{mode}"

[run]
steps = 40
dt = 5.0e-4
thermo = 40
"#
        )
    };

    let run_linear = |mode: &str| -> f64 {
        let mut app = build_test_app(&make_cfg(mode));
        let rec = Recorder(Arc::new(Mutex::new(ThermalRecord::default())));
        app.add_resource(rec.clone());

        let init_linear = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_linear");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_linear");
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                th.temperature[i] = 20.0 + 80.0 * x;
            }
        };

        app.add_setup_system(init_linear, ScheduleSetupSet::PostSetup);
        app.add_update_system(
            record_diagnostics,
            ParticleSimScheduleSet::PostFinalIntegration,
        );
        app.start();

        let guard = rec.0.lock().expect("recorder lock");
        let mut max_err = 0.0_f64;
        for &(x, t) in &guard.final_temps {
            if (0.0..=1.0).contains(&x) {
                let exact = 20.0 + 80.0 * x;
                max_err = max_err.max((t - exact).abs());
            }
        }
        max_err
    };

    let err_mirror = run_linear("mirror");
    let err_constant = run_linear("constant");

    assert!(
        err_mirror < 1e-11,
        "mirror-image Dirichlet collar should preserve exact linear steady state; got max_err={err_mirror:.3e}"
    );
    assert!(
        err_constant > 1.0,
        "constant Dirichlet collar should exhibit O(delta) boundary shift on linear profile; got max_err={err_constant:.3e}"
    );
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
/// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
/// `App`-driven test here as a case, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        app_insulated_block_conserves_energy_uniform_and_surface_corrected,
        app_fixed_layer_boundaries_enforce_dirichlet_temperatures,
        app_flux_layer_conserves_injected_energy_and_linear_kt_runs,
        app_state_thermomech_with_eigenstrain_hook_zero_force_at_free_expansion,
        app_linear_conductivity_law_and_plane_flux,
        app_mirror_fixed_layer_preserves_exact_linear_steady_state,
    ]);
}
