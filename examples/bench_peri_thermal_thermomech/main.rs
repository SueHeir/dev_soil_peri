//! Validation suite for `peri_thermal`: bond-based peridynamic heat conduction,
//! temperature-dependent conductivity `k(T)`, nonlocal fixed-temperature and
//! heat-flux volumetric boundary layers, surface-effect correction,
//! thermo-mechanical coupling (state-based and bond-based), eigenstrain hook
//! for prescribed shrinkage, and discrete thermal energy conservation.
//!
//! Invoked by `examples/bench_peri_thermal_thermomech/sweep.py`.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use peri_core::prelude::*;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn arg_f64(args: &[String], flag: &str, default: f64) -> f64 {
    arg_val(args, flag)
        .map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("bad f64 for {flag}: {v}")))
        .unwrap_or(default)
}

fn arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    arg_val(args, flag)
        .map(|v| v.parse::<usize>().unwrap_or_else(|_| panic!("bad usize for {flag}: {v}")))
        .unwrap_or(default)
}

fn arg_bool(args: &[String], flag: &str, default: bool) -> bool {
    arg_val(args, flag)
        .map(|v| match v.as_str() {
            "1" | "true" | "yes" => true,
            "0" | "false" | "no" => false,
            _ => panic!("bad bool for {flag}: {v}"),
        })
        .unwrap_or(default)
}

fn base_app(toml_cfg: &str) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_cfg));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin);
    app
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let case = arg_val(&args, "--case").unwrap_or_else(|| "slab_1d_fixed".to_string());
    match case.as_str() {
        "slab_1d_fixed" => run_slab_1d_fixed(&args),
        "slab_1d_flux" => run_slab_1d_flux(&args),
        "slab_1d_kt" => run_slab_1d_kt(&args),
        "plate_2d_transient" => run_plate_2d_transient(&args),
        "thermomech_free" => run_thermomech_free(&args),
        "thermomech_constrained" => run_thermomech_constrained(&args),
        "energy_conservation" => run_energy_conservation(&args),
        other => panic!("unknown --case '{other}'"),
    }
}

/// 1-D transient slab with fixed boundary temperature via volumetric `FixedLayer`s.
fn run_slab_1d_fixed(args: &[String]) {
    let nx = arg_usize(args, "--nx", 40);
    let m = arg_usize(args, "--m", 4);
    let fo = arg_f64(args, "--fo", 0.05);
    let surface_correction = arg_bool(args, "--surface-correction", true);
    let length = arg_f64(args, "--L", 1.0);
    let k = arg_f64(args, "--k", 1.0);
    let rho_c = arg_f64(args, "--rho-c", 1.0);
    let t_init = arg_f64(args, "--t-init", 400.0);
    let t_bc = arg_f64(args, "--t-bc", 300.0);

    let dx = length / (nx as f64);
    let delta = (m as f64) * dx;
    let alpha_th = k / rho_c;
    let t_end = fo * length * length / alpha_th;

    // Conservative explicit stability estimate for 1D:
    // kappa = 2k/delta^2, sum_{j=1..m} 2 * kappa * dx / (j*dx) = (4k/delta^2) * H_m.
    // With surface correction factor ~ 1, add 3x safety margin.
    let h_m: f64 = (1..=m).map(|j| 1.0 / (j as f64)).sum();
    let dt_est = rho_c * delta * delta / (4.0 * k * h_m.max(1.0));
    let n_steps = ((t_end / (0.2 * dt_est)).ceil() as usize).max(10);
    let dt = t_end / (n_steps as f64);

    let x_lat_min = -delta;
    let x_lat_max = length + delta;
    let pad = 2.0 * delta;
    let bin_size = (delta * 1.1).max(2.0 * dx);

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {yz_low}
y_high = {yz_high}
z_low = {yz_low}
z_high = {yz_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta_eps}

[[dev_soil_peri.materials]]
name = "slab"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "slab"
min = [{x_lat_min}, 0.0, 0.0]
max = [{x_lat_max}, {dx}, {dx}]
spacing = {dx}

[peri_thermal]
dim = 1
conductivity = {k}
heat_capacity = {rho_c}
initial_temperature = {t_init}
surface_correction = {surface_correction}
dt = {dt}

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {delta_eps}
value = {t_bc}

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {length}
depth = {delta_eps}
value = {t_bc}

[run]
steps = {n_steps}
dt = {dt}
thermo = {n_steps}
"#,
        x_low = x_lat_min - pad,
        x_high = x_lat_max + pad,
        yz_low = -pad,
        yz_high = dx + pad,
        delta_eps = delta + 1e-12 * dx,
    );

    let out = Arc::new(Mutex::new((Vec::<(f64, f64)>::new(), 0.0f64)));
    let sink = Arc::clone(&out);

    let mut app = base_app(&toml_cfg);
    app.add_plugins(ThermalDefaultPlugins);
    // Set 1-D unit cross-section cell volume V_i = dx before Neighbor builds families.
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let mut pd = registry.expect_mut::<PeriAtom>("set_1d_vol");
            for i in 0..nlocal {
                pd.volume[i] = dx;
            }
        },
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<ThermalConfig>,
              domain: Res<Domain>,
              run_state: Res<RunState>| {
            if run_state.total_cycle + 1 == n_steps {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("collect");
                let th = registry.expect::<PeriThermalAtom>("collect");
                let bonds = registry.expect::<BondStore>("collect");
                let map = ThermalTagIndex::build(&atoms);
                let dt_max = compute_min_stable_dt(&atoms, &pd, &th, &bonds, &table, &cfg, &domain, &map);
                let mut pts: Vec<(f64, f64)> = (0..nlocal)
                    .filter(|&i| pd.ref_pos[i][0] >= 0.0 && pd.ref_pos[i][0] <= length)
                    .map(|i| (pd.ref_pos[i][0], th.temperature[i]))
                    .collect();
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                *sink.lock().unwrap() = (pts, dt_max);
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let (pts, dt_max) = out.lock().unwrap().clone();
    let xs: Vec<String> = pts.iter().map(|(x, _)| format!("{x:.12e}")).collect();
    let ts: Vec<String> = pts.iter().map(|(_, t)| format!("{t:.12e}")).collect();
    println!(
        "{{\"case\":\"slab_1d_fixed\",\"nx\":{nx},\"m\":{m},\"dx\":{dx:.12e},\"delta\":{delta:.12e},\"fo\":{fo:.12e},\"t_end\":{t_end:.12e},\"dt\":{dt:.12e},\"dt_max\":{dt_max:.12e},\"n_steps\":{n_steps},\"surface_correction\":{surface_correction},\"x\":[{}],\"T\":[{}]}}",
        xs.join(","),
        ts.join(",")
    );
}

/// 1-D transient slab with constant inward surface heat flux via `FluxLayer` at x = 0, insulated at x = L.
fn run_slab_1d_flux(args: &[String]) {
    let nx = arg_usize(args, "--nx", 40);
    let m = arg_usize(args, "--m", 4);
    let fo = arg_f64(args, "--fo", 0.1);
    let surface_correction = arg_bool(args, "--surface-correction", true);
    let flux = arg_f64(args, "--flux", 100.0);
    let length = arg_f64(args, "--L", 1.0);
    let k = arg_f64(args, "--k", 1.0);
    let rho_c = arg_f64(args, "--rho-c", 1.0);
    let t_init = arg_f64(args, "--t-init", 300.0);

    let dx = length / (nx as f64);
    let delta = (m as f64) * dx;
    let alpha_th = k / rho_c;
    let t_end = fo * length * length / alpha_th;

    let h_m: f64 = (1..=m).map(|j| 1.0 / (j as f64)).sum();
    let dt_est = rho_c * delta * delta / (4.0 * k * h_m.max(1.0));
    let n_steps = ((t_end / (0.15 * dt_est)).ceil() as usize).max(10);
    let dt = t_end / (n_steps as f64);

    let pad = 2.0 * delta;
    let bin_size = (delta * 1.1).max(2.0 * dx);

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {yz_low}
y_high = {yz_high}
z_low = {yz_low}
z_high = {yz_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta_eps}

[[dev_soil_peri.materials]]
name = "slab"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "slab"
min = [0.0, 0.0, 0.0]
max = [{length}, {dx}, {dx}]
spacing = {dx}

[peri_thermal]
dim = 1
conductivity = {k}
heat_capacity = {rho_c}
initial_temperature = {t_init}
surface_correction = {surface_correction}
dt = {dt}

[[peri_thermal.flux_layers]]
axis = 0
side = "low"
face = 0.0
depth = {dx}
flux = {flux}

[run]
steps = {n_steps}
dt = {dt}
thermo = {n_steps}
"#,
        x_low = -pad,
        x_high = length + pad,
        yz_low = -pad,
        yz_high = dx + pad,
        delta_eps = delta + 1e-12 * dx,
    );

    let out = Arc::new(Mutex::new((Vec::<(f64, f64)>::new(), 0.0f64, 0.0f64, 0.0f64)));
    let sink = Arc::clone(&out);
    let e0_holder = Arc::new(Mutex::new(0.0f64));
    let e0_set = Arc::clone(&e0_holder);

    let mut app = base_app(&toml_cfg);
    app.add_plugins(ThermalDefaultPlugins);
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let mut pd = registry.expect_mut::<PeriAtom>("set_1d_vol");
            for i in 0..nlocal {
                pd.volume[i] = dx;
            }
            let th = registry.expect::<PeriThermalAtom>("init_e0");
            *e0_set.lock().unwrap() = compute_thermal_energy(&pd, &th, nlocal);
        },
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<ThermalConfig>,
              domain: Res<Domain>,
              run_state: Res<RunState>| {
            if run_state.total_cycle + 1 == n_steps {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("collect");
                let th = registry.expect::<PeriThermalAtom>("collect");
                let bonds = registry.expect::<BondStore>("collect");
                let map = ThermalTagIndex::build(&atoms);
                let dt_max = compute_min_stable_dt(&atoms, &pd, &th, &bonds, &table, &cfg, &domain, &map);
                let e_end = compute_thermal_energy(&pd, &th, nlocal);
                let mut pts: Vec<(f64, f64)> = (0..nlocal)
                    .map(|i| (pd.ref_pos[i][0], th.temperature[i]))
                    .collect();
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                *sink.lock().unwrap() = (pts, dt_max, *e0_holder.lock().unwrap(), e_end);
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let (pts, dt_max, e0, e_end) = out.lock().unwrap().clone();
    let expected_de = flux * t_end;
    let actual_de = e_end - e0;
    let energy_rel_err = (actual_de - expected_de).abs() / expected_de.abs().max(1e-30);
    let xs: Vec<String> = pts.iter().map(|(x, _)| format!("{x:.12e}")).collect();
    let ts: Vec<String> = pts.iter().map(|(_, t)| format!("{t:.12e}")).collect();
    println!(
        "{{\"case\":\"slab_1d_flux\",\"nx\":{nx},\"m\":{m},\"dx\":{dx:.12e},\"delta\":{delta:.12e},\"fo\":{fo:.12e},\"t_end\":{t_end:.12e},\"flux\":{flux:.12e},\"dt\":{dt:.12e},\"dt_max\":{dt_max:.12e},\"n_steps\":{n_steps},\"surface_correction\":{surface_correction},\"energy_rel_err\":{energy_rel_err:.12e},\"x\":[{}],\"T\":[{}]}}",
        xs.join(","),
        ts.join(",")
    );
}

/// 1-D steady-state slab with linear temperature-dependent conductivity k(T) = k0*(1 + b*(T - Ta)).
fn run_slab_1d_kt(args: &[String]) {
    let nx = arg_usize(args, "--nx", 40);
    let m = arg_usize(args, "--m", 4);
    let b = arg_f64(args, "--b", 0.01);
    let surface_correction = arg_bool(args, "--surface-correction", true);
    let length = 1.0_f64;
    let k0 = 1.0_f64;
    let rho_c = 1.0_f64;
    let ta = 300.0_f64;
    let tb = 400.0_f64;

    let dx = length / (nx as f64);
    let delta = (m as f64) * dx;
    let k_max = k0 * (1.0 + b * (tb - ta)).max(1.0);
    let t_end = 1.5_f64; // Fo_eff >= 1.5 -> steady state

    let h_m: f64 = (1..=m).map(|j| 1.0 / (j as f64)).sum();
    let dt_est = rho_c * delta * delta / (4.0 * k_max * h_m.max(1.0));
    let n_steps = ((t_end / (0.2 * dt_est)).ceil() as usize).max(100);
    let dt = t_end / (n_steps as f64);

    let x_lat_min = -delta;
    let x_lat_max = length + delta;
    let pad = 2.0 * delta;
    let bin_size = (delta * 1.1).max(2.0 * dx);

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_low}
x_high = {x_high}
y_low = {yz_low}
y_high = {yz_high}
z_low = {yz_low}
z_high = {yz_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta_eps}

[[dev_soil_peri.materials]]
name = "slab"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "slab"
min = [{x_lat_min}, 0.0, 0.0]
max = [{x_lat_max}, {dx}, {dx}]
spacing = {dx}

[peri_thermal]
dim = 1
conductivity = {k0}
heat_capacity = {rho_c}
initial_temperature = 350.0
surface_correction = {surface_correction}
dt = {dt}

[peri_thermal.conductivity_law]
law = "linear"
k0 = {k0}
b = {b}
t_ref = {ta}

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {delta_eps}
value = {ta}

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {length}
depth = {delta_eps}
value = {tb}

[run]
steps = {n_steps}
dt = {dt}
thermo = {n_steps}
"#,
        x_low = x_lat_min - pad,
        x_high = x_lat_max + pad,
        yz_low = -pad,
        yz_high = dx + pad,
        delta_eps = delta + 1e-12 * dx,
    );

    let out = Arc::new(Mutex::new(Vec::<(f64, f64, f64)>::new()));
    let sink = Arc::clone(&out);

    let mut app = base_app(&toml_cfg);
    app.add_plugins(ThermalDefaultPlugins);
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let mut pd = registry.expect_mut::<PeriAtom>("set_1d_vol");
            for i in 0..nlocal {
                pd.volume[i] = dx;
            }
        },
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, run_state: Res<RunState>| {
            if run_state.total_cycle + 1 == n_steps {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("collect");
                let th = registry.expect::<PeriThermalAtom>("collect");
                let mut pts: Vec<(f64, f64, f64)> = (0..nlocal)
                    .filter(|&i| pd.ref_pos[i][0] >= 0.0 && pd.ref_pos[i][0] <= length)
                    .map(|i| (pd.ref_pos[i][0], th.temperature[i], th.conductivity[i]))
                    .collect();
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                *sink.lock().unwrap() = pts;
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let pts = out.lock().unwrap().clone();
    let xs: Vec<String> = pts.iter().map(|(x, _, _)| format!("{x:.12e}")).collect();
    let ts: Vec<String> = pts.iter().map(|(_, t, _)| format!("{t:.12e}")).collect();
    let ks: Vec<String> = pts.iter().map(|(_, _, k)| format!("{k:.12e}")).collect();
    println!(
        "{{\"case\":\"slab_1d_kt\",\"nx\":{nx},\"m\":{m},\"b\":{b:.12e},\"Ta\":{ta:.12e},\"Tb\":{tb:.12e},\"k0\":{k0:.12e},\"n_steps\":{n_steps},\"x\":[{}],\"T\":[{}],\"k\":[{}]}}",
        xs.join(","),
        ts.join(","),
        ks.join(",")
    );
}

/// 2-D transient square plate [0, L]^2 with sin(pi*x/L)*sin(pi*y/L) eigenmode and fixed T0 collars.
fn run_plate_2d_transient(args: &[String]) {
    let nx = arg_usize(args, "--nx", 20);
    let m = arg_usize(args, "--m", 3);
    let fo = arg_f64(args, "--fo", 0.05);
    let surface_correction = arg_bool(args, "--surface-correction", true);
    let length = 1.0_f64;
    let k = 1.0_f64;
    let rho_c = 1.0_f64;
    let t0 = 300.0_f64;
    let amp = 100.0_f64;

    let dx = length / (nx as f64);
    let delta = (m as f64) * dx;
    let alpha_th = k / rho_c;
    let t_end = fo * length * length / alpha_th;

    // 2D stability: kappa = 6k / (pi delta^3), integral_{H} (1/r) dA = 2 pi delta -> denom ~ 12 k / delta^2.
    let dt_est = rho_c * delta * delta / (12.0 * k);
    let n_steps = ((t_end / (0.2 * dt_est)).ceil() as usize).max(10);
    let dt = t_end / (n_steps as f64);

    let lat_min = -delta;
    let lat_max = length + delta;
    let pad = 2.0 * delta;
    let bin_size = (delta * 1.1).max(2.0 * dx);

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {xy_low}
x_high = {xy_high}
y_low = {xy_low}
y_high = {xy_high}
z_low = {z_low}
z_high = {z_high}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta_eps}

[[dev_soil_peri.materials]]
name = "plate"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "plate"
min = [{lat_min}, {lat_min}, 0.0]
max = [{lat_max}, {lat_max}, {dx}]
spacing = {dx}

[peri_thermal]
dim = 2
conductivity = {k}
heat_capacity = {rho_c}
initial_temperature = {t0}
surface_correction = {surface_correction}
dt = {dt}

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {delta_eps}
value = {t0}

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {length}
depth = {delta_eps}
value = {t0}

[[peri_thermal.fixed_layers]]
axis = 1
side = "low"
face = 0.0
depth = {delta_eps}
value = {t0}

[[peri_thermal.fixed_layers]]
axis = 1
side = "high"
face = {length}
depth = {delta_eps}
value = {t0}

[run]
steps = {n_steps}
dt = {dt}
thermo = {n_steps}
"#,
        xy_low = lat_min - pad,
        xy_high = lat_max + pad,
        z_low = -pad,
        z_high = dx + pad,
        delta_eps = delta + 1e-12 * dx,
    );

    let out = Arc::new(Mutex::new((0.0f64, 0.0f64, 0.0f64, 0usize)));
    let sink = Arc::clone(&out);

    let mut app = base_app(&toml_cfg);
    app.add_plugins(ThermalDefaultPlugins);
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let mut pd = registry.expect_mut::<PeriAtom>("init_2d");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_2d");
            for i in 0..nlocal {
                pd.volume[i] = dx * dx;
                let x = pd.ref_pos[i][0];
                let y = pd.ref_pos[i][1];
                if x >= 0.0 && x <= length && y >= 0.0 && y <= length {
                    th.temperature[i] = t0 + amp * (PI * x / length).sin() * (PI * y / length).sin();
                } else {
                    th.temperature[i] = t0;
                }
            }
        },
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, run_state: Res<RunState>| {
            if run_state.total_cycle + 1 == n_steps {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("eval_2d");
                let th = registry.expect::<PeriThermalAtom>("eval_2d");
                let decay = (-2.0 * PI * PI * fo).exp();
                let mut l2_num = 0.0f64;
                let mut l2_den = 0.0f64;
                let mut linf = 0.0f64;
                let mut count = 0usize;
                for i in 0..nlocal {
                    let x = pd.ref_pos[i][0];
                    let y = pd.ref_pos[i][1];
                    if x >= 0.0 && x <= length && y >= 0.0 && y <= length {
                        let t_ana = t0 + amp * (PI * x / length).sin() * (PI * y / length).sin() * decay;
                        let err = (th.temperature[i] - t_ana).abs();
                        l2_num += err * err;
                        l2_den += (t_ana - t0) * (t_ana - t0);
                        linf = linf.max(err);
                        count += 1;
                    }
                }
                let rel_l2 = l2_num.sqrt() / l2_den.sqrt().max(1e-30);
                let rel_linf = linf / (amp * decay);
                let center_err = linf;
                *sink.lock().unwrap() = (rel_l2, rel_linf, center_err, count);
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let (rel_l2, rel_linf, max_abs_err, n_interior) = *out.lock().unwrap();
    println!(
        "{{\"case\":\"plate_2d_transient\",\"nx\":{nx},\"m\":{m},\"dx\":{dx:.12e},\"delta\":{delta:.12e},\"fo\":{fo:.12e},\"n_steps\":{n_steps},\"n_interior\":{n_interior},\"rel_l2\":{rel_l2:.12e},\"rel_linf\":{rel_linf:.12e},\"max_abs_err\":{max_abs_err:.12e}}}"
    );
}

/// 3-D traction-free thermoelastic expansion (and eigenstrain shrinkage via `EigenstrainHook`).
fn run_thermomech_free(args: &[String]) {
    let model = arg_val(args, "--model").unwrap_or_else(|| "state".to_string());
    let nu = arg_f64(args, "--nu", if model == "bond" { 0.25 } else { 0.3 });
    let alpha = arg_f64(args, "--alpha", 2.0e-5);
    let d_t = arg_f64(args, "--dT", 50.0);
    let eig = arg_f64(args, "--eig", 0.0);
    let steps = arg_usize(args, "--steps", 3000);

    let youngs = 1.0e9_f64;
    let density = 1500.0_f64;
    let dx = 0.001_f64;
    let n_side = 6usize;
    let length = (n_side as f64) * dx;
    let delta = 3.0 * dx;
    let pad = 2.0 * delta;
    let c_wave = (youngs / density).sqrt();
    let dt = 0.1 * dx / c_wave;
    let t_ref = 300.0_f64;
    let t_init = t_ref + d_t;
    let target_strain = alpha * d_t + eig;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {lo}
x_high = {hi}
y_low = {lo}
y_high = {hi}
z_low = {lo}
z_high = {hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta_eps}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = {youngs}
poisson_ratio = {nu}
density = {density}

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{length}, {length}, {length}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = {t_init}
reference_temperature = {t_ref}
thermal_expansion = {alpha}
update_temperature = false

[run]
steps = {steps}
dt = {dt}
thermo = {steps}
"#,
        lo = -pad,
        hi = length + pad,
        bin_size = delta * 1.15,
        delta_eps = delta + 1e-12 * dx,
    );

    let out = Arc::new(Mutex::new(([0.0f64; 3], 0.0f64)));
    let sink = Arc::clone(&out);

    let mut app = base_app(&toml_cfg);
    if model == "bond" {
        app.add_plugins(BondThermoMechDefaultPlugins);
    } else {
        app.add_plugins(ThermoMechDefaultPlugins);
    }
    if eig != 0.0 {
        app.add_resource(EigenstrainHook::new(move |_i, _x, _t| eig));
    }

    // Set Velocity-Verlet timestep from [run].dt (Atom::dt defaults to 1.0).
    app.add_setup_system(
        move |mut atoms: ResMut<Atom>, run_config: Res<RunConfig>| {
            let stage_dt = run_config.current_stage(0).dt;
            if stage_dt > 0.0 {
                atoms.dt = stage_dt;
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    // Damped dynamic relaxation (viscous damping each step) to static equilibrium.
    app.add_update_system(
        move |mut atoms: ResMut<Atom>| {
            let nlocal = atoms.nlocal() as usize;
            for i in 0..nlocal {
                atoms.vel[i][0] *= 0.985;
                atoms.vel[i][1] *= 0.985;
                atoms.vel[i][2] *= 0.985;
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, run_state: Res<RunState>| {
            if run_state.total_cycle + 1 == steps {
                let nlocal = atoms.nlocal() as usize;
                assert!(nlocal > 0, "thermomech_free lost all local points");
                let pd = registry.expect::<PeriAtom>("measure_free");
                let center = 0.5 * length;
                let mut sum_num = [0.0f64; 3];
                let mut sum_den = [0.0f64; 3];
                let mut max_f = 0.0f64;
                for i in 0..nlocal {
                    for a in 0..3 {
                        let xr = pd.ref_pos[i][a] - center;
                        let u = atoms.pos[i][a] as f64 - pd.ref_pos[i][a];
                        sum_num[a] += u * xr;
                        sum_den[a] += xr * xr;
                        max_f = max_f.max((atoms.force[i][a] as f64).abs());
                    }
                }
                let eps = [
                    sum_num[0] / sum_den[0],
                    sum_num[1] / sum_den[1],
                    sum_num[2] / sum_den[2],
                ];
                assert!(
                    eps.iter().all(|v| v.is_finite()),
                    "thermomech_free produced non-finite strain: {eps:?}"
                );
                *sink.lock().unwrap() = (eps, max_f);
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let (eps, max_f) = *out.lock().unwrap();
    let max_rel_err = eps
        .iter()
        .map(|&e| (e - target_strain).abs() / target_strain.abs().max(1e-30))
        .fold(0.0f64, f64::max);
    println!(
        "{{\"case\":\"thermomech_free\",\"model\":\"{model}\",\"nu\":{nu:.6},\"alpha\":{alpha:.12e},\"dT\":{d_t:.6},\"eig\":{eig:.12e},\"target_strain\":{target_strain:.12e},\"eps\":[{:.12e},{:.12e},{:.12e}],\"max_rel_err\":{max_rel_err:.12e},\"max_force\":{max_f:.12e}}}",
        eps[0], eps[1], eps[2]
    );
}

/// Computes the interior peridynamic virial Cauchy stress tensor at point `i`
/// from the ordinary state-based thermo-mechanical force state.
#[allow(clippy::too_many_arguments)]
fn state_virial_stress_on_point(
    i: usize,
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    th: &PeriThermalAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    thermal_cfg: &ThermalConfig,
    map: &ThermalTagIndex,
) -> [f64; 3] {
    let delta = table.horizon;
    let m_i = st.weighted_volume[i];
    if m_i <= 0.0 {
        return [0.0; 3];
    }
    let mat_i = &table.materials[atoms.atom_type[i] as usize];
    let alpha = thermal_cfg.thermal_expansion;
    let t_ref = thermal_cfg.ref_temperature();
    let dt_i = th.temperature[i] - t_ref;
    let eig_i = th.eigenstrain[i];
    let theta_mech_i = st.theta[i] - th.inelastic_theta[i];
    let xi_pos = atoms.pos[i];
    let mut diag = [0.0f64; 3];

    for bond in &bond_store.bonds[i] {
        if bond.bond_type != BOND_INTACT || bond.r0 <= 0.0 {
            continue;
        }
        let Some(j) = map.get(bond.partner_tag) else {
            continue;
        };
        let m_j = st.weighted_volume[j];
        if m_j <= 0.0 {
            continue;
        }
        let dx = atoms.pos[j][0] as f64 - xi_pos[0] as f64;
        let dy = atoms.pos[j][1] as f64 - xi_pos[1] as f64;
        let dz = atoms.pos[j][2] as f64 - xi_pos[2] as f64;
        let y = (dx * dx + dy * dy + dz * dz).sqrt();
        if y == 0.0 {
            continue;
        }
        let v_j = pd.volume[j];
        let frac = state_cfg.partial_volume.fraction(bond.r0, delta, cell_spacing(v_j));
        if frac <= 0.0 {
            continue;
        }
        let w = state_cfg.influence.omega(bond.r0, delta);
        let s_inel = peri_core::peri_thermal::coupling::bond_inelastic_stretch(
            alpha,
            dt_i,
            th.temperature[j] - t_ref,
            eig_i,
            th.eigenstrain[j],
        );
        let e_mech = (y - bond.r0) - s_inel * bond.r0;
        let g_dil = 0.5 * (st.surface_dilatation[i] + st.surface_dilatation[j]);
        let g_dev = 0.5 * (st.surface_deviatoric[i] + st.surface_deviatoric[j]);
        let mat_j = &table.materials[atoms.atom_type[j] as usize];
        let theta_mech_j = st.theta[j] - th.inelastic_theta[j];

        let t_i = w
            * (3.0 * mat_i.bulk_modulus * g_dil * (theta_mech_i / m_i) * bond.r0
                + 15.0 * mat_i.shear_modulus * g_dev / m_i * (e_mech - theta_mech_i * bond.r0 / 3.0));
        let t_j = w
            * (3.0 * mat_j.bulk_modulus * g_dil * (theta_mech_j / m_j) * bond.r0
                + 15.0 * mat_j.shear_modulus * g_dev / m_j * (e_mech - theta_mech_j * bond.r0 / 3.0));

        // Virial stress: sigma_aa = 0.5 * sum_j (t_i + t_j) * (d_a / y) * d_a * frac * V_j.
        let coeff = 0.5 * (t_i + t_j) * frac * v_j / y;
        diag[0] += coeff * dx * dx;
        diag[1] += coeff * dy * dy;
        diag[2] += coeff * dz * dz;
    }
    diag
}

/// Constrained thermoelastic stress:
/// - `--mode 3d`: fully constrained 3-D body (`u = 0`), hydrostatic stress `sigma = -E * (alpha*dT + eig) / (1 - 2*nu)`.
/// - `--mode bar`: 1-D bar fixed axially (`u_x = 0`), laterally free, axial stress `sigma_xx = -E * (alpha*dT + eig)` and lateral strain `(1 + nu) * (alpha*dT + eig)`.
fn run_thermomech_constrained(args: &[String]) {
    let mode = arg_val(args, "--mode").unwrap_or_else(|| "3d".to_string());
    let nu = arg_f64(args, "--nu", 0.3);
    let alpha = arg_f64(args, "--alpha", 2.0e-5);
    let d_t = arg_f64(args, "--dT", 50.0);
    let eig = arg_f64(args, "--eig", 0.0);
    let steps = arg_usize(args, "--steps", if mode == "bar" { 4000 } else { 2 });

    let youngs = 1.0e9_f64;
    let density = 1500.0_f64;
    let dx = 0.001_f64;
    let delta = 3.0 * dx;
    let (lx, ly, lz) = if mode == "bar" {
        (0.018, 0.008, 0.008)
    } else {
        // 13x13x13 (> 4*delta) so the center point and all of its horizon
        // neighbours have complete interior families (no free-surface m_j bias).
        (0.013, 0.013, 0.013)
    };
    let pad = 2.0 * delta;
    let c_wave = (youngs / density).sqrt();
    let dt = 0.1 * dx / c_wave;
    let t_ref = 300.0_f64;
    let t_init = t_ref + d_t;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_lo}
x_high = {x_hi}
y_low = {y_lo}
y_high = {y_hi}
z_low = {z_lo}
z_high = {z_hi}
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta_eps}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = {youngs}
poisson_ratio = {nu}
density = {density}

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{lx}, {ly}, {lz}]
spacing = {dx}

[peri_state]
influence = "inverse_length"
partial_volume = "linear"
weighted_volume = "discrete"
surface_correction = "energy"

[peri_thermal]
dim = 3
conductivity = 1.0
specific_heat = 1000.0
initial_temperature = {t_init}
reference_temperature = {t_ref}
thermal_expansion = {alpha}
update_temperature = false

[run]
steps = {steps}
dt = {dt}
thermo = {steps}
"#,
        x_lo = -pad,
        x_hi = lx + pad,
        y_lo = -pad,
        y_hi = ly + pad,
        z_lo = -pad,
        z_hi = lz + pad,
        bin_size = delta * 1.15,
        delta_eps = delta + 1e-12 * dx,
    );

    let out = Arc::new(Mutex::new(([0.0f64; 3], 0.0f64)));
    let sink = Arc::clone(&out);
    let is_bar = mode == "bar";

    let mut app = base_app(&toml_cfg);
    app.add_plugins(ThermoMechDefaultPlugins);
    if eig != 0.0 {
        app.add_resource(EigenstrainHook::new(move |_i, _x, _t| eig));
    }

    // Set Velocity-Verlet timestep from [run].dt (Atom::dt defaults to 1.0).
    app.add_setup_system(
        move |mut atoms: ResMut<Atom>, run_config: Res<RunConfig>| {
            let stage_dt = run_config.current_stage(0).dt;
            if stage_dt > 0.0 {
                atoms.dt = stage_dt;
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    // Enforce displacement constraints and damping.
    app.add_update_system(
        move |mut atoms: ResMut<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("constrain");
            for i in 0..nlocal {
                if !is_bar {
                    // Fully constrained 3D: u = 0 everywhere.
                    for a in 0..3 {
                        atoms.pos[i][a] = pd.ref_pos[i][a] as Real;
                        atoms.vel[i][a] = 0.0;
                    }
                } else {
                    // Axially constrained bar: u_x = 0 everywhere (exact axial clamp),
                    // lateral y/z free with viscous damping.
                    atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                    atoms.vel[i][0] = 0.0;
                    atoms.vel[i][1] *= 0.985;
                    atoms.vel[i][2] *= 0.985;
                }
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              state_cfg: Res<StateConfig>,
              thermal_cfg: Res<ThermalConfig>,
              run_state: Res<RunState>| {
            if run_state.total_cycle + 1 == steps {
                let nlocal = atoms.nlocal() as usize;
                assert!(nlocal > 0, "thermomech_constrained lost all local points");
                let pd = registry.expect::<PeriAtom>("measure_stress");
                let st = registry.expect::<PeriStateAtom>("measure_stress");
                let th = registry.expect::<PeriThermalAtom>("measure_stress");
                let bonds = registry.expect::<BondStore>("measure_stress");
                let map = ThermalTagIndex::build(&atoms);

                let cx = 0.5 * lx;
                let cy = 0.5 * ly;
                let cz = 0.5 * lz;
                // Find the point closest to the geometric center (guaranteed complete interior family).
                let mut best_i = 0usize;
                let mut best_d2 = f64::INFINITY;
                for i in 0..nlocal {
                    let rx = pd.ref_pos[i][0] - cx;
                    let ry = pd.ref_pos[i][1] - cy;
                    let rz = pd.ref_pos[i][2] - cz;
                    let d2 = rx * rx + ry * ry + rz * rz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_i = i;
                    }
                }
                let sig = state_virial_stress_on_point(
                    best_i,
                    &atoms,
                    &pd,
                    &st,
                    &th,
                    &bonds,
                    &table,
                    &state_cfg,
                    &thermal_cfg,
                    &map,
                );
                // Measure lateral strain from central slice if bar mode.
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for i in 0..nlocal {
                    if (pd.ref_pos[i][0] - cx).abs() <= 2.0 * dx {
                        for a in [1usize, 2usize] {
                            let xr = pd.ref_pos[i][a] - if a == 1 { cy } else { cz };
                            let u = atoms.pos[i][a] as f64 - pd.ref_pos[i][a];
                            num += u * xr;
                            den += xr * xr;
                        }
                    }
                }
                let eps_lat = if den > 0.0 { num / den } else { 0.0 };
                *sink.lock().unwrap() = (sig, eps_lat);
            }
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let (sig, eps_lat) = *out.lock().unwrap();
    let total_inel = alpha * d_t + eig;
    let expected_sig = if is_bar {
        -youngs * total_inel
    } else {
        -youngs * total_inel / (1.0 - 2.0 * nu)
    };
    let expected_lat = if is_bar { (1.0 + nu) * total_inel } else { 0.0 };
    let rel_err = (sig[0] - expected_sig).abs() / expected_sig.abs().max(1e-30);
    println!(
        "{{\"case\":\"thermomech_constrained\",\"mode\":\"{mode}\",\"nu\":{nu:.6},\"alpha\":{alpha:.12e},\"dT\":{d_t:.6},\"eig\":{eig:.12e},\"sigma\":[{:.12e},{:.12e},{:.12e}],\"expected_sigma\":{expected_sig:.12e},\"rel_err\":{rel_err:.12e},\"eps_lat\":{eps_lat:.12e},\"expected_lat\":{expected_lat:.12e}}}",
        sig[0], sig[1], sig[2]
    );
}

/// Discrete thermal energy conservation in an insulated 3-D block with k(T) and surface correction.
fn run_energy_conservation(args: &[String]) {
    let steps = arg_usize(args, "--steps", 2000);
    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.004
x_high = 0.012
y_low = -0.004
y_high = 0.010
z_low = -0.004
z_high = 0.010
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0033
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e10
density = 2000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [0.008, 0.006, 0.006]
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

[run]
steps = {steps}
dt = 5.0e-4
thermo = {steps}
"#
    );

    let stats = Arc::new(Mutex::new((0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64)));
    let sink = Arc::clone(&stats);

    let mut app = base_app(&toml_cfg);
    app.add_plugins(ThermalDefaultPlugins);
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_e");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_e");
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0] / 0.008;
                let y = pd.ref_pos[i][1] / 0.006;
                let t = 300.0 + 100.0 * (PI * x).cos() + 30.0 * (y - 0.5);
                th.temperature[i] = t;
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
            let e0 = compute_thermal_energy(&pd, &th, nlocal);
            let mut g = sink.lock().unwrap();
            g.0 = e0;
            g.2 = t_min;
            g.3 = t_max;
        },
        ScheduleSetupSet::PostSetup,
    );
    let sink2 = Arc::clone(&stats);
    app.add_update_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("track_e");
            let th = registry.expect::<PeriThermalAtom>("track_e");
            let e = compute_thermal_energy(&pd, &th, nlocal);
            let tmin = th.temperature[..nlocal]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let tmax = th.temperature[..nlocal]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut g = sink2.lock().unwrap();
            let rel = (e - g.0).abs() / g.0.abs();
            g.1 = g.1.max(rel);
            let overshoot = (g.2 - tmin).max(0.0).max((tmax - g.3).max(0.0));
            g.4 = g.4.max(overshoot);
            g.5 = tmax - tmin;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );
    app.start();

    let (e0, max_rel_drift, tmin0, tmax0, max_overshoot, final_spread) = *stats.lock().unwrap();
    let spread_ratio = final_spread / (tmax0 - tmin0);
    println!(
        "{{\"case\":\"energy_conservation\",\"steps\":{steps},\"e0\":{e0:.12e},\"max_rel_drift\":{max_rel_drift:.12e},\"max_overshoot\":{max_overshoot:.12e},\"spread_ratio\":{spread_ratio:.12e}}}"
    );
}
