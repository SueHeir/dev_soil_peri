//! Analytical verification tests for 3-D orthotropic bond-based peridynamic
//! heat conduction in `peri_thermal`.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use peri_thermal::{
    compute_min_stable_dt, compute_thermal_energy, plane_crossing_heat_flux_in_domain,
    PeriThermalAtom, PeriThermalPlugin, ThermalConfig, ThermalTagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    GroupPlugin, NeighborPlugin, ParticleSimScheduleSet, RunConfig, RunPlugin, RunState,
    ScheduleSetupSet,
};

fn build_thermal_app(toml_cfg: &str) -> App {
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

#[test]
fn ortho_3d_periodic_eigenmode_decay_matches_analytical() {
    // 3-D periodic cube [0, L]^3 with principal conductivities k = [4.0, 2.0, 1.0]
    // and volumetric heat capacity rho*c = 1.0.
    // Initial condition:
    //   T(x, y, z, 0) = T0 + A_x cos(2*pi*x/L) + A_y cos(2*pi*y/L) + A_z cos(2*pi*z/L)
    // Exact classical solution:
    //   T(x, y, z, t) = T0 + sum_a A_a * exp(-lambda_a * t) * cos(2*pi*x_a/L)
    // where lambda_a = (k_a / (rho*c)) * (2*pi/L)^2.
    let n = 16usize;
    let dx = 0.001_f64;
    let l = (n as f64) * dx; // 0.016 m
    let delta = 3.0001 * dx; // m = 3
    let ks = [4.0_f64, 2.0, 1.0];
    let rho_c = 1.0_f64;
    let t0 = 300.0_f64;
    let amps = [40.0_f64, 30.0, 20.0];
    let dt = 2.0e-9_f64;
    let steps = 400usize;
    let t_final = (steps as f64) * dt;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = {l}
y_low = 0.0
y_high = {l}
z_low = 0.0
z_high = {l}
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0034
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "ortho"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "ortho"
min = [0.0, 0.0, 0.0]
max = [{l}, {l}, {l}]
spacing = {dx}

[peri_thermal]
dim = 3
conductivity_ortho = [{kx}, {ky}, {kz}]
heat_capacity = {rho_c}
initial_temperature = {t0}
surface_correction = true

[run]
steps = {steps}
dt = {dt}
thermo = {steps}
"#,
        kx = ks[0],
        ky = ks[1],
        kz = ks[2],
    );

    #[derive(Clone, Default)]
    struct ResultData {
        e0: f64,
        e_final: f64,
        dt_stable: f64,
        amps_final: [f64; 3],
    }
    #[derive(Clone)]
    struct Capture(Arc<Mutex<ResultData>>);

    let cap = Capture(Arc::new(Mutex::new(ResultData::default())));
    let mut app = build_thermal_app(&toml_cfg);
    app.add_resource(cap.clone());

    let k_wave = 2.0 * PI / l;
    let init_modes = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, cap: Res<Capture>| {
        let nlocal = atoms.nlocal() as usize;
        let pd = registry.expect::<PeriAtom>("init_modes");
        let mut th = registry.expect_mut::<PeriThermalAtom>("init_modes");
        for i in 0..nlocal {
            let p = pd.ref_pos[i];
            th.temperature[i] = t0
                + amps[0] * (k_wave * p[0]).cos()
                + amps[1] * (k_wave * p[1]).cos()
                + amps[2] * (k_wave * p[2]).cos();
        }
        let e0 = compute_thermal_energy(&pd, &th, nlocal);
        cap.0.lock().unwrap().e0 = e0;
    };

    let sample_final = move |atoms: Res<Atom>,
                             registry: Res<AtomDataRegistry>,
                             table: Res<PeriMaterialTable>,
                             cfg: Res<ThermalConfig>,
                             domain: Res<Domain>,
                             run_state: Res<RunState>,
                             run_config: Res<RunConfig>,
                             cap: Res<Capture>| {
        if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
            return;
        }
        let nlocal = atoms.nlocal() as usize;
        let pd = registry.expect::<PeriAtom>("sample_final");
        let th = registry.expect::<PeriThermalAtom>("sample_final");
        let bonds = registry.expect::<BondStore>("sample_final");
        let map = ThermalTagIndex::build(&atoms);

        let dt_stable =
            compute_min_stable_dt(&atoms, &pd, &th, &bonds, &table, &cfg, &domain, &map);
        let e_final = compute_thermal_energy(&pd, &th, nlocal);

        let mut sums = [0.0_f64; 3];
        for i in 0..nlocal {
            let p = pd.ref_pos[i];
            let dt_val = th.temperature[i] - t0;
            for a in 0..3 {
                sums[a] += dt_val * (k_wave * p[a]).cos();
            }
        }
        let mut amps_final = [0.0_f64; 3];
        for a in 0..3 {
            amps_final[a] = 2.0 * sums[a] / (nlocal as f64);
        }

        let mut guard = cap.0.lock().unwrap();
        guard.e_final = e_final;
        guard.dt_stable = dt_stable;
        guard.amps_final = amps_final;
    };

    app.add_setup_system(init_modes, ScheduleSetupSet::PostSetup);
    app.add_update_system(sample_final, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();

    let res = cap.0.lock().unwrap();
    assert!(
        dt < res.dt_stable,
        "test dt {dt:.3e} must be below stable bound {:.3e}",
        res.dt_stable
    );

    // 1. Exact discrete thermal energy conservation.
    let e_rel = (res.e_final - res.e0).abs() / res.e0.abs();
    assert!(
        e_rel < 1e-12,
        "periodic orthotropic energy drift too large: {e_rel:.3e}"
    );

    // 2. Each directional eigenmode decays at its own analytical orthotropic rate.
    let mut k_measured = [0.0_f64; 3];
    for a in 0..3 {
        let lambda_exact = (ks[a] / rho_c) * k_wave * k_wave;
        let expected_amp = amps[a] * (-lambda_exact * t_final).exp();
        let rel_amp_err = (res.amps_final[a] - expected_amp).abs() / expected_amp;
        assert!(
            rel_amp_err < 0.06,
            "axis {a}: amp_final={:.6}, expected={:.6}, rel_err={rel_amp_err:.4}",
            res.amps_final[a],
            expected_amp
        );
        let lambda_meas = -(res.amps_final[a] / amps[a]).ln() / t_final;
        k_measured[a] = lambda_meas * rho_c / (k_wave * k_wave);
    }

    // 3. Directional ordering and anisotropy ratios match k = [4, 2, 1].
    assert!(k_measured[0] > k_measured[1] && k_measured[1] > k_measured[2]);
    let ratio_xz = k_measured[0] / k_measured[2];
    let ratio_yz = k_measured[1] / k_measured[2];
    assert!(
        (ratio_xz - 4.0).abs() / 4.0 < 0.08,
        "expected k_x/k_z ~ 4.0, got {ratio_xz:.4} (k_meas={k_measured:?})"
    );
    assert!(
        (ratio_yz - 2.0).abs() / 2.0 < 0.08,
        "expected k_y/k_z ~ 2.0, got {ratio_yz:.4} (k_meas={k_measured:?})"
    );
}

#[test]
fn ortho_3d_mirror_steady_state_and_fourier_flux_all_axes() {
    // Verify along each principal axis a in {0, 1, 2} that a linear temperature
    // profile T(x) = 300 + grad * x_a with FixedLayerMode::Mirror collars is an
    // exact discrete steady state and that plane_crossing_heat_flux recovers
    // Fourier's law Q_a = -k_a * grad * A_a for k = [6.0, 2.5, 1.0].
    let ks = [6.0_f64, 2.5, 1.0];
    let dx = 0.001_f64;
    let delta = 3.0001 * dx;
    let l_axis = 0.010_f64; // physical interior [0, 0.010]
    let collar = 0.006_f64; // 2*delta mirror collar so collar points within delta of interior have full families
    let l_trans = 0.007_f64; // > 2*delta periodic cross-section (7x7)
    let area = l_trans * l_trans;
    let grad = 5000.0_f64; // K/m -> dT = 50 K across 0.010 m
    let t_low = 300.0_f64;
    let t_high = t_low + grad * l_axis;

    for axis in 0..3usize {
        let mut lo = [0.0_f64; 3];
        let mut hi = [l_trans; 3];
        let mut dom_lo = [0.0_f64; 3];
        let mut dom_hi = [l_trans; 3];
        let mut bcs = ["periodic"; 3];

        lo[axis] = -collar;
        hi[axis] = l_axis + collar;
        dom_lo[axis] = -collar - dx;
        dom_hi[axis] = l_axis + collar + dx;
        bcs[axis] = "fixed";

        let toml_cfg = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {dx_lo}
x_high = {dx_hi}
y_low = {dy_lo}
y_high = {dy_hi}
z_low = {dz_lo}
z_high = {dz_hi}
boundary_x = "{bx}"
boundary_y = "{by}"
boundary_z = "{bz}"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0034
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "ortho"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "ortho"
min = [{lx0}, {ly0}, {lz0}]
max = [{lx1}, {ly1}, {lz1}]
spacing = {dx}

[peri_thermal]
dim = 3
conductivity_ortho = [{kx}, {ky}, {kz}]
heat_capacity = 1.0
initial_temperature = 325.0
surface_correction = true

[[peri_thermal.fixed_layers]]
axis = {axis}
side = "low"
face = 0.0
depth = {collar}
value = {t_low}
mode = "mirror"

[[peri_thermal.fixed_layers]]
axis = {axis}
side = "high"
face = {l_axis}
depth = {collar}
value = {t_high}
mode = "mirror"

[run]
steps = 25
dt = 1.0e-9
thermo = 25
"#,
            dx_lo = dom_lo[0],
            dx_hi = dom_hi[0],
            dy_lo = dom_lo[1],
            dy_hi = dom_hi[1],
            dz_lo = dom_lo[2],
            dz_hi = dom_hi[2],
            bx = bcs[0],
            by = bcs[1],
            bz = bcs[2],
            lx0 = lo[0],
            ly0 = lo[1],
            lz0 = lo[2],
            lx1 = hi[0],
            ly1 = hi[1],
            lz1 = hi[2],
            kx = ks[0],
            ky = ks[1],
            kz = ks[2],
        );

        #[derive(Clone, Default)]
        struct SteadyResult {
            max_temp_err: f64,
            flux_mid: f64,
        }
        #[derive(Clone)]
        struct Capture(Arc<Mutex<SteadyResult>>);

        let cap = Capture(Arc::new(Mutex::new(SteadyResult::default())));
        let mut app = build_thermal_app(&toml_cfg);
        app.add_resource(cap.clone());

        let init_linear = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_linear");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_linear");
            for i in 0..nlocal {
                th.temperature[i] = t_low + grad * pd.ref_pos[i][axis];
            }
        };

        let check_final = move |atoms: Res<Atom>,
                                registry: Res<AtomDataRegistry>,
                                table: Res<PeriMaterialTable>,
                                cfg: Res<ThermalConfig>,
                                domain: Res<Domain>,
                                run_state: Res<RunState>,
                                run_config: Res<RunConfig>,
                                cap: Res<Capture>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("check_final");
            let th = registry.expect::<PeriThermalAtom>("check_final");
            let bonds = registry.expect::<BondStore>("check_final");
            let map = ThermalTagIndex::build(&atoms);

            let mut max_err = 0.0_f64;
            for i in 0..nlocal {
                let xa = pd.ref_pos[i][axis];
                if (0.0..=l_axis).contains(&xa) {
                    let exact = t_low + grad * xa;
                    max_err = max_err.max((th.temperature[i] - exact).abs());
                }
            }
            let flux = plane_crossing_heat_flux_in_domain(
                axis,
                0.5 * l_axis,
                &atoms,
                &pd,
                &th,
                &bonds,
                &table,
                &cfg,
                &domain,
                &map,
            );
            let mut guard = cap.0.lock().unwrap();
            guard.max_temp_err = max_err;
            guard.flux_mid = flux;
        };

        app.add_setup_system(init_linear, ScheduleSetupSet::PostSetup);
        app.add_update_system(check_final, ParticleSimScheduleSet::PostFinalIntegration);
        app.start();

        let res = cap.0.lock().unwrap();
        assert!(
            res.max_temp_err < 1e-11,
            "axis {axis}: linear steady state drifted by {:.3e}",
            res.max_temp_err
        );

        let expected_flux = -ks[axis] * grad * area;
        let rel_flux_err = (res.flux_mid - expected_flux).abs() / expected_flux.abs();
        assert!(
            rel_flux_err < 0.06,
            "axis {axis}: flux={:.6e}, expected={:.6e}, rel_err={rel_flux_err:.4}",
            res.flux_mid,
            expected_flux
        );
    }
}

#[test]
fn ortho_3d_insulated_heterogeneous_conserves_energy_and_maximum_principle() {
    let toml_cfg = r#"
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
density = 2000.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [0.0, 0.0, 0.0]
max = [0.006, 0.004, 0.004]
spacing = 0.001

[peri_thermal]
dim = 3
conductivity_ortho = [8.0, 3.0, 1.0]
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[run]
steps = 200
dt = 1.0e-3
thermo = 200
"#;

    #[derive(Clone, Default)]
    struct Rec {
        energies: Vec<f64>,
        t_min: Vec<f64>,
        t_max: Vec<f64>,
    }
    #[derive(Clone)]
    struct Capture(Arc<Mutex<Rec>>);

    let cap = Capture(Arc::new(Mutex::new(Rec::default())));
    let mut app = build_thermal_app(toml_cfg);
    app.add_resource(cap.clone());

    let init_hetero = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
        let nlocal = atoms.nlocal() as usize;
        let pd = registry.expect::<PeriAtom>("init_hetero");
        let mut th = registry.expect_mut::<PeriThermalAtom>("init_hetero");
        for i in 0..nlocal {
            let x = pd.ref_pos[i][0] / 0.006;
            let y = pd.ref_pos[i][1] / 0.004;
            let z = pd.ref_pos[i][2] / 0.004;
            th.temperature[i] = 300.0 + 100.0 * (PI * x).cos() + 25.0 * (y - 0.5) - 15.0 * (z - 0.5);
            th.conductivity_ortho[i] = [6.0 + 6.0 * x, 2.0 + 2.0 * y, 0.8 + 0.8 * z];
            th.heat_capacity[i] = 1.0e6 * (1.0 + 0.3 * z);
        }
    };

    let record = |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, cap: Res<Capture>| {
        let nlocal = atoms.nlocal() as usize;
        let pd = registry.expect::<PeriAtom>("record");
        let th = registry.expect::<PeriThermalAtom>("record");
        let e = compute_thermal_energy(&pd, &th, nlocal);
        let tmin = th.temperature[..nlocal]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let tmax = th.temperature[..nlocal]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut guard = cap.0.lock().unwrap();
        guard.energies.push(e);
        guard.t_min.push(tmin);
        guard.t_max.push(tmax);
    };

    app.add_setup_system(init_hetero, ScheduleSetupSet::PostSetup);
    app.add_update_system(record, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();

    let data = cap.0.lock().unwrap();
    assert_eq!(data.energies.len(), 200);
    let e0 = data.energies[0];
    let max_drift = data
        .energies
        .iter()
        .map(|&e| (e - e0).abs() / e0.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_drift < 1e-12,
        "heterogeneous orthotropic energy drift too large: {max_drift:.3e}"
    );
    let spread0 = data.t_max[0] - data.t_min[0];
    let spread_end = *data.t_max.last().unwrap() - *data.t_min.last().unwrap();
    assert!(
        spread_end < 0.85 * spread0,
        "expected diffusion decay: spread0={spread0}, spread_end={spread_end}"
    );
    for (&tmin, &tmax) in data.t_min.iter().zip(data.t_max.iter()) {
        assert!(tmin >= data.t_min[0] - 1e-12);
        assert!(tmax <= data.t_max[0] + 1e-12);
    }
}

#[test]
fn ortho_isotropic_limit_matches_isotropic_plugin_path() {
    let make_toml = |k_line: &str| {
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.007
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
density = 2000.0

[[dev_soil_peri.lattice]]
material = "generic"
min = [0.0, 0.0, 0.0]
max = [0.005, 0.004, 0.004]
spacing = 0.001

[peri_thermal]
dim = 3
{k_line}
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[run]
steps = 50
dt = 5.0e-4
thermo = 50
"#
        )
    };

    let run_case = |k_line: &str| -> (Vec<f64>, Vec<f64>) {
        #[derive(Clone)]
        struct Sink(Arc<Mutex<(Vec<f64>, Vec<f64>)>>);
        let sink = Sink(Arc::new(Mutex::new((Vec::new(), Vec::new()))));
        let mut app = build_thermal_app(&make_toml(k_line));
        app.add_resource(sink.clone());

        app.add_setup_system(
            |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("init");
                let mut th = registry.expect_mut::<PeriThermalAtom>("init");
                for i in 0..nlocal {
                    let p = pd.ref_pos[i];
                    th.temperature[i] =
                        300.0 + 80.0 * (p[0] / 0.005) - 30.0 * (p[1] / 0.004) + 20.0 * (p[2] / 0.004);
                }
            },
            ScheduleSetupSet::PostSetup,
        );

        app.add_update_system(
            |atoms: Res<Atom>,
             registry: Res<AtomDataRegistry>,
             run_state: Res<RunState>,
             run_config: Res<RunConfig>,
             sink: Res<Sink>| {
                if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                    return;
                }
                let nlocal = atoms.nlocal() as usize;
                let th = registry.expect::<PeriThermalAtom>("capture");
                let mut guard = sink.0.lock().unwrap();
                guard.0 = th.temperature[..nlocal].to_vec();
                guard.1 = th.heat_rate[..nlocal].to_vec();
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();
        let out = sink.0.lock().unwrap().clone();
        out
    };

    let (t_iso, q_iso) = run_case("conductivity = 12.5");
    let (t_ortho, q_ortho) = run_case("conductivity_ortho = [12.5, 12.5, 12.5]");

    assert_eq!(t_iso.len(), t_ortho.len());
    assert!(!t_iso.is_empty());
    let max_dt = t_iso
        .iter()
        .zip(&t_ortho)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_q_scale = q_iso
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let max_dq = q_iso
        .iter()
        .zip(&q_ortho)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        max_dt < 1e-12,
        "isotropic vs equal-k orthotropic temperature mismatch: {max_dt:.3e}"
    );
    assert!(
        max_dq / max_q_scale < 1e-12,
        "isotropic vs equal-k orthotropic heat_rate rel mismatch: {:.3e}",
        max_dq / max_q_scale
    );
}
