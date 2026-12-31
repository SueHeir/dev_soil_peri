//! Analytical verification tests for 3-D orthotropic bond-based peridynamic
//! heat conduction in `soil_peri_thermal`.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use soil_peri_thermal::{
    compute_min_stable_dt, compute_thermal_energy, plane_crossing_heat_flux_in_domain,
    set_thermal_frame_field, OrthoFrame, PeriThermalAtom, PeriThermalPlugin, ThermalConfig,
    ThermalTagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    GroupPlugin, NeighborPlugin, ParticleSimScheduleSet, RunConfig, RunPlugin, RunState,
    ScheduleSetupSet,
};

/// The points never move, so the long cases use `every = 0`: neighbors are rebuilt only on motion.
/// The short cases keep `every = 1`, which rebuilds them in every step.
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
every = 0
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

fn ortho_3d_rotated_frame_eigenmode_decay_matches_analytical() {
    // 3-D periodic cube [0, L]^3 with principal conductivities k = [6.0, 2.0, 0.8]
    // rotated by theta = 30 deg about z via [peri_thermal.ortho_frame].
    // The global conductivity tensor K = R diag(k) R^T has non-zero off-diagonal
    // K_xy = (k1 - k2) * sin(theta) * cos(theta) = sqrt(3).
    //
    // Superposition of three mutually orthogonal Fourier modes:
    //   q_+ = (2*pi/L) * (1,  1, 0)  -> lambda_+ = (q_+^T K q_+) / (rho*c)
    //   q_- = (2*pi/L) * (1, -1, 0)  -> lambda_- = (q_-^T K q_-) / (rho*c)
    //   q_z = (2*pi/L) * (0,  0, 1)  -> lambda_z = (q_z^T K q_z) / (rho*c)
    // In an axis-aligned medium, lambda_+ == lambda_-. In the rotated frame,
    // lambda_+ - lambda_- = 4 * (2*pi/L)^2 * K_xy / (rho*c) > 0.
    let n = 20usize;
    let dx = 0.001_f64;
    let l = (n as f64) * dx; // 0.020 m (delta/L = 0.15 keeps nonlocal dispersion within local-PDE band)
    let delta = 3.0001 * dx; // m = 3
    let ks = [6.0_f64, 2.0, 0.8];
    let theta = PI / 6.0; // 30 degrees
    let frame = OrthoFrame::from_z_rotation(theta);
    let kt = frame.conductivity_tensor(ks);
    let rho_c = 1.0_f64;
    let t0 = 300.0_f64;
    let amps = [40.0_f64, 30.0, 20.0];
    let dt = 1.0e-9_f64;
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
every = 0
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
conductivity_ortho = [{k1}, {k2}, {k3}]
heat_capacity = {rho_c}
initial_temperature = {t0}
surface_correction = true

[peri_thermal.ortho_frame]
d1 = [{d1x:.16}, {d1y:.16}, {d1z:.16}]
d2 = [{d2x:.16}, {d2y:.16}, {d2z:.16}]

[run]
steps = {steps}
dt = {dt}
thermo = {steps}
"#,
        k1 = ks[0],
        k2 = ks[1],
        k3 = ks[2],
        d1x = frame.e1[0],
        d1y = frame.e1[1],
        d1z = frame.e1[2],
        d2x = frame.e2[0],
        d2y = frame.e2[1],
        d2z = frame.e2[2],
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
    let q_vecs: [[f64; 3]; 3] = [
        [k_wave, k_wave, 0.0],
        [k_wave, -k_wave, 0.0],
        [0.0, 0.0, k_wave],
    ];

    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, cap: Res<Capture>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_rot_modes");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_rot_modes");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let mut t_val = t0;
                for m in 0..3 {
                    let phase = q_vecs[m][0] * p[0] + q_vecs[m][1] * p[1] + q_vecs[m][2] * p[2];
                    t_val += amps[m] * phase.cos();
                }
                th.temperature[i] = t_val;
            }
            cap.0.lock().unwrap().e0 = compute_thermal_energy(&pd, &th, nlocal);
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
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
            let pd = registry.expect::<PeriAtom>("sample_rot_modes");
            let th = registry.expect::<PeriThermalAtom>("sample_rot_modes");
            let bond_store = registry.expect::<BondStore>("sample_rot_modes");
            let map = ThermalTagIndex::build(&atoms);
            let dt_stable =
                compute_min_stable_dt(&atoms, &pd, &th, &bond_store, &table, &cfg, &domain, &map);
            let e_final = compute_thermal_energy(&pd, &th, nlocal);

            let mut proj = [0.0_f64; 3];
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let dt_val = th.temperature[i] - t0;
                for m in 0..3 {
                    let phase = q_vecs[m][0] * p[0] + q_vecs[m][1] * p[1] + q_vecs[m][2] * p[2];
                    proj[m] += dt_val * phase.cos();
                }
            }
            let scale = 2.0 / (nlocal as f64);
            let mut guard = cap.0.lock().unwrap();
            guard.e_final = e_final;
            guard.dt_stable = dt_stable;
            guard.amps_final = [proj[0] * scale, proj[1] * scale, proj[2] * scale];
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();

    let res = cap.0.lock().unwrap().clone();
    assert!(
        dt < res.dt_stable,
        "test dt={dt:.3e} must be < stable_dt={:.3e}",
        res.dt_stable
    );
    let e_rel_err = (res.e_final - res.e0).abs() / res.e0.abs();
    assert!(
        e_rel_err < 1e-13,
        "rotated periodic energy not conserved: rel_err={e_rel_err:.3e}"
    );

    let quad = |q: [f64; 3]| -> f64 {
        let mut s = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                s += q[a] * kt[a][b] * q[b];
            }
        }
        s / rho_c
    };
    let mut lambdas_num = [0.0_f64; 3];
    let mut lambdas_exact = [0.0_f64; 3];
    for m in 0..3 {
        let lam_exact = quad(q_vecs[m]);
        let expected_amp = amps[m] * (-lam_exact * t_final).exp();
        let rel_err = (res.amps_final[m] - expected_amp).abs() / expected_amp.abs();
        assert!(
            rel_err < 0.08,
            "mode {m}: amp={:.4} vs exact={expected_amp:.4} (rel_err={rel_err:.4})",
            res.amps_final[m]
        );
        lambdas_exact[m] = lam_exact;
        lambdas_num[m] = -(res.amps_final[m] / amps[m]).ln() / t_final;
    }

    // Verify off-diagonal K_xy splitting: q_+ decays significantly faster than q_-.
    let exact_split = lambdas_exact[0] - lambdas_exact[1];
    let num_split = lambdas_num[0] - lambdas_num[1];
    let split_rel_err = (num_split - exact_split).abs() / exact_split.abs();
    assert!(
        num_split > 0.0 && split_rel_err < 0.12,
        "off-diagonal K_xy splitting mismatch: num={num_split:.4e}, exact={exact_split:.4e}, rel_err={split_rel_err:.4}"
    );
}

fn ortho_3d_arbitrary_rotated_frame_eigenmode_decay_matches_analytical() {
    // Full 3-D rotation about [1, 1, 1] by 35 deg so all three off-diagonal
    // conductivity components (K_xy, K_xz, K_yz) are non-zero.
    let n = 16usize;
    let dx = 0.001_f64;
    let l = (n as f64) * dx;
    let delta = 3.0001 * dx;
    let ks = [5.0_f64, 2.0, 0.9];
    let frame = OrthoFrame::from_axis_angle([1.0, 1.0, 1.0], 35.0_f64.to_radians());
    let kt = frame.conductivity_tensor(ks);
    let rho_c = 1.0_f64;
    let t0 = 300.0_f64;
    let amps = [35.0_f64, 25.0, 20.0];
    let dt = 1.0e-9_f64;
    let steps = 350usize;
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
every = 0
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
conductivity_ortho = [{k1}, {k2}, {k3}]
heat_capacity = {rho_c}
initial_temperature = {t0}
surface_correction = true

[peri_thermal.ortho_frame]
d1 = [{d1x:.16}, {d1y:.16}, {d1z:.16}]
d2 = [{d2x:.16}, {d2y:.16}, {d2z:.16}]

[run]
steps = {steps}
dt = {dt}
thermo = {steps}
"#,
        k1 = ks[0],
        k2 = ks[1],
        k3 = ks[2],
        d1x = frame.e1[0],
        d1y = frame.e1[1],
        d1z = frame.e1[2],
        d2x = frame.e2[0],
        d2y = frame.e2[1],
        d2z = frame.e2[2],
    );

    #[derive(Clone, Default)]
    struct ResultData {
        amps_final: [f64; 3],
    }
    #[derive(Clone)]
    struct Capture(Arc<Mutex<ResultData>>);

    let cap = Capture(Arc::new(Mutex::new(ResultData::default())));
    let mut app = build_thermal_app(&toml_cfg);
    app.add_resource(cap.clone());

    let k_wave = 2.0 * PI / l;
    let q_vecs: [[f64; 3]; 3] = [
        [k_wave, k_wave, 0.0],
        [k_wave, 0.0, k_wave],
        [0.0, k_wave, -k_wave],
    ];

    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_3d_rot");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_3d_rot");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let mut t_val = t0;
                for m in 0..3 {
                    let phase = q_vecs[m][0] * p[0] + q_vecs[m][1] * p[1] + q_vecs[m][2] * p[2];
                    t_val += amps[m] * phase.cos();
                }
                th.temperature[i] = t_val;
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>,
              cap: Res<Capture>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("sample_3d_rot");
            let th = registry.expect::<PeriThermalAtom>("sample_3d_rot");
            let mut proj = [0.0_f64; 3];
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let dt_val = th.temperature[i] - t0;
                for m in 0..3 {
                    let phase = q_vecs[m][0] * p[0] + q_vecs[m][1] * p[1] + q_vecs[m][2] * p[2];
                    proj[m] += dt_val * phase.cos();
                }
            }
            let scale = 2.0 / (nlocal as f64);
            cap.0.lock().unwrap().amps_final = [proj[0] * scale, proj[1] * scale, proj[2] * scale];
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();

    let res = cap.0.lock().unwrap().clone();
    for m in 0..3 {
        let mut qkq = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                qkq += q_vecs[m][a] * kt[a][b] * q_vecs[m][b];
            }
        }
        let lam_exact = qkq / rho_c;
        let expected_amp = amps[m] * (-lam_exact * t_final).exp();
        let rel_err = (res.amps_final[m] - expected_amp).abs() / expected_amp.abs();
        assert!(
            rel_err < 0.08,
            "3D rotated mode {m}: amp={:.4} vs exact={expected_amp:.4} (rel_err={rel_err:.4})",
            res.amps_final[m]
        );
    }
}

fn ortho_temp_dependent_per_axis_kirchhoff_steady_state_and_conservation() {
    // Part A: 1-D steady-state conduction along x with per-axis temperature-dependent
    // orthotropic laws [ConductivityLaw; 3]:
    //   k1(T) = 4.0 * (1 + 0.005 * (T - 300.0))  [varies 2x from 4.0 at 300K to 8.0 at 500K]
    //   k2(T) = Tabulated([250, 400, 600], [1.5, 2.2, 3.0])
    //   k3(T) = 1.2 * (1 - 0.001 * (T - 300.0))
    // Mirror collars at x = 0 (T_L = 500 K) and x = L (T_R = 300 K), periodic in y and z.
    let dx = 0.001_f64;
    let delta = 3.0001 * dx;
    let collar = 3.0 * dx;
    let l = 0.020_f64;
    let ly = 0.007_f64;
    let lz = 0.007_f64;
    let t_left = 500.0_f64;
    let t_right = 300.0_f64;
    let k0_x = 4.0_f64;
    let b_x = 0.005_f64;
    let t_ref = 300.0_f64;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_dom_lo}
x_high = {x_dom_hi}
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {lz}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0034
every = 0
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "ortho_kt"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "ortho_kt"
min = [{x_min}, 0.0, 0.0]
max = [{x_max}, {ly}, {lz}]
spacing = {dx}

[peri_thermal]
dim = 3
heat_capacity = 1.0
initial_temperature = 400.0
surface_correction = true

[[peri_thermal.conductivity_ortho_law]]
law = "linear"
k0 = {k0_x}
b = {b_x}
t_ref = {t_ref}

[[peri_thermal.conductivity_ortho_law]]
law = "tabulated"
temperatures = [250.0, 400.0, 600.0]
conductivities = [1.5, 2.2, 3.0]

[[peri_thermal.conductivity_ortho_law]]
law = "linear"
k0 = 1.2
b = -0.001
t_ref = 300.0

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {collar}
value = {t_left}
mode = "mirror"

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {l}
depth = {collar}
value = {t_right}
mode = "mirror"

[run]
steps = 2500
dt = 2.5e-8
thermo = 2500
"#,
        x_dom_lo = -collar - 2.0 * dx,
        x_dom_hi = l + collar + 2.0 * dx,
        x_min = -collar,
        x_max = l + collar,
    );

    #[derive(Clone, Default)]
    struct SteadyRes {
        max_t_err: f64,
        max_k_law_err: f64,
        q_mid: f64,
        n_interior: usize,
    }
    #[derive(Clone)]
    struct Capture(Arc<Mutex<SteadyRes>>);

    let cap = Capture(Arc::new(Mutex::new(SteadyRes::default())));
    let mut app = build_thermal_app(&toml_cfg);
    app.add_resource(cap.clone());

    // Exact Kirchhoff potential Phi(T) = k0 * ((T - t_ref) + 0.5 * b * (T - t_ref)^2)
    let phi = |t: f64| k0_x * ((t - t_ref) + 0.5 * b_x * (t - t_ref).powi(2));
    let phi_l = phi(t_left);
    let phi_r = phi(t_right);
    let exact_t = move |x: f64| -> f64 {
        let phi_x = phi_l + (x / l) * (phi_r - phi_l);
        // Solve 0.5 * b * u^2 + u - phi_x / k0 = 0 for u = T - t_ref >= 0
        let u = (-1.0 + (1.0 + 2.0 * b_x * (phi_x / k0_x)).sqrt()) / b_x;
        t_ref + u
    };

    // Start from linear profile so the solver must relax into the curved Kirchhoff profile.
    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_kirchhoff");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_kirchhoff");
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                th.temperature[i] = t_left + (x / l) * (t_right - t_left);
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              cfg: Res<ThermalConfig>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>,
              cap: Res<Capture>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let th = registry.expect::<PeriThermalAtom>("check_k_law_pre_integrate");
            let ortho_law = cfg.conductivity_ortho_law.as_ref().unwrap();
            let mut max_k_law_err = 0.0_f64;
            for i in 0..nlocal {
                let k_ex = ortho_law.eval(th.temperature[i]);
                for (&ko, &ke) in th.conductivity_ortho[i].iter().zip(k_ex.iter()) {
                    max_k_law_err = max_k_law_err.max((ko - ke).abs());
                }
            }
            cap.0.lock().unwrap().max_k_law_err = max_k_law_err;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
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
            let pd = registry.expect::<PeriAtom>("sample_kirchhoff");
            let th = registry.expect::<PeriThermalAtom>("sample_kirchhoff");
            let bond_store = registry.expect::<BondStore>("sample_kirchhoff");
            let map = ThermalTagIndex::build(&atoms);

            let mut max_t_err = 0.0_f64;
            let mut n_interior = 0usize;
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                if x > 0.5 * dx && x < l - 0.5 * dx {
                    let t_ex = exact_t(x);
                    max_t_err = max_t_err.max((th.temperature[i] - t_ex).abs());
                    n_interior += 1;
                }
            }
            let q_total = plane_crossing_heat_flux_in_domain(
                0,
                0.5 * l + 0.5 * dx,
                &atoms,
                &pd,
                &th,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
            );
            let mut guard = cap.0.lock().unwrap();
            guard.max_t_err = max_t_err;
            guard.q_mid = q_total / (ly * lz);
            guard.n_interior = n_interior;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();

    let res = cap.0.lock().unwrap().clone();
    assert!(res.n_interior > 0);
    // Midpoint Kirchhoff temperature is ~412.31 K vs linear 400.0 K (>12 K curvature).
    // With delta / L = 0.15, nonlocal dispersion + mirror-collar curvature error is ~1% of dT.
    assert!(
        res.max_t_err < 2.5,
        "Kirchhoff steady-state T(x) error too large: {:.3} K",
        res.max_t_err
    );
    assert!(
        res.max_k_law_err < 1e-11,
        "per-axis k(T) evaluation mismatch: {:.3e}",
        res.max_k_law_err
    );
    let q_exact = (phi_l - phi_r) / l;
    let q_rel_err = (res.q_mid - q_exact).abs() / q_exact.abs();
    assert!(
        q_rel_err < 0.03,
        "Kirchhoff steady-state heat flux mismatch: q_mid={:.4e} vs q_exact={q_exact:.4e} (rel={q_rel_err:.4})",
        res.q_mid
    );

    // Part B: Insulated domain with [ConductivityLaw; 3] + spatially varying rotated
    // frames preserves exact discrete energy conservation and maximum principle.
    let toml_cons = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.002
x_high = 0.008
y_low = -0.002
y_high = 0.007
z_low = -0.002
z_high = 0.007
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0032
every = 0
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "hetero"
youngs_mod = 1.0e9
density = 2000.0

[[dev_soil_peri.lattice]]
material = "hetero"
min = [0.0, 0.0, 0.0]
max = [0.006, 0.005, 0.005]
spacing = 0.001

[peri_thermal]
dim = 3
specific_heat = 500.0
initial_temperature = 300.0
surface_correction = true

[[peri_thermal.conductivity_ortho_law]]
law = "linear"
k0 = 6.0
b = 0.003
t_ref = 300.0

[[peri_thermal.conductivity_ortho_law]]
law = "tabulated"
temperatures = [250.0, 350.0, 500.0]
conductivities = [1.5, 2.5, 4.0]

[[peri_thermal.conductivity_ortho_law]]
law = "linear"
k0 = 1.2
b = -0.001
t_ref = 300.0

[run]
steps = 60
dt = 3.0e-4
thermo = 60
"#;

    #[derive(Clone, Default)]
    struct ConsRes {
        e0: f64,
        e_final: f64,
        t_min_0: f64,
        t_max_0: f64,
        t_min_f: f64,
        t_max_f: f64,
    }
    #[derive(Clone)]
    struct ConsCap(Arc<Mutex<ConsRes>>);

    let ccap = ConsCap(Arc::new(Mutex::new(ConsRes::default())));
    let mut app2 = build_thermal_app(toml_cons);
    app2.add_resource(ccap.clone());

    app2.add_setup_system(
        |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, ccap: Res<ConsCap>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_cons");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_cons");
            set_thermal_frame_field(&atoms, &pd, &mut th, |p| {
                let ang = 0.8 * (p[0] / 0.006) + 0.5 * (p[1] / 0.005);
                let f = OrthoFrame::from_axis_angle([0.3, 0.5, 1.0], ang);
                f.d1_d2()
            });
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let t = 300.0
                    + 90.0 * (PI * p[0] / 0.006).sin() * (PI * p[1] / 0.005).cos()
                    + 40.0 * (p[2] / 0.005);
                th.temperature[i] = t;
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
            let mut guard = ccap.0.lock().unwrap();
            guard.e0 = compute_thermal_energy(&pd, &th, nlocal);
            guard.t_min_0 = t_min;
            guard.t_max_0 = t_max;
        },
        ScheduleSetupSet::PostSetup,
    );

    app2.add_update_system(
        |atoms: Res<Atom>,
         registry: Res<AtomDataRegistry>,
         run_state: Res<RunState>,
         run_config: Res<RunConfig>,
         ccap: Res<ConsCap>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("sample_cons");
            let th = registry.expect::<PeriThermalAtom>("sample_cons");
            let mut t_min = f64::INFINITY;
            let mut t_max = f64::NEG_INFINITY;
            for &t in th.temperature.iter().take(nlocal) {
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
            let mut guard = ccap.0.lock().unwrap();
            guard.e_final = compute_thermal_energy(&pd, &th, nlocal);
            guard.t_min_f = t_min;
            guard.t_max_f = t_max;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app2.start();
    let cres = ccap.0.lock().unwrap().clone();
    let cons_err = (cres.e_final - cres.e0).abs() / cres.e0.abs();
    assert!(
        cons_err < 1e-13,
        "rotated k(T) insulated energy not conserved: rel_err={cons_err:.3e}"
    );
    assert!(
        cres.t_min_f >= cres.t_min_0 - 1e-10 && cres.t_max_f <= cres.t_max_0 + 1e-10,
        "maximum principle violated: [{:.6}, {:.6}] outside [{:.6}, {:.6}]",
        cres.t_min_f,
        cres.t_max_f,
        cres.t_min_0,
        cres.t_max_0
    );
}

/// Verifies `[[peri_thermal.material_conductivity_ortho_laws]]` on a 3-D
/// two-material orthotropic bilayer (`mat_a` on `x < L/2`, `mat_b` on
/// `x >= L/2`) where each material has distinct temperature-dependent principal
/// conductivity laws and a distinct rotated material frame about `z`.
///
/// With periodic `y, z` boundaries and mirror-collar Dirichlet faces at `x = 0`
/// and `x = L`, the steady-state temperature profile is 1-D along `x` with
/// effective global axial conductivities
/// `K_xx,a(T) = k_{a,1}(T) cos^2(theta_a) + k_{a,2}(T) sin^2(theta_a)` and
/// `K_xx,b(T) = k_{b,1}(T) cos^2(theta_b) + k_{b,2}(T) sin^2(theta_b)`.
/// Verifies:
/// 1. Steady-state temperature matches the exact piecewise Kirchhoff solution
///    (including the interface temperature `T(L/2)`) to within nonlocal
///    horizon-width error.
/// 2. Plane-crossing heat flux in both halves (`x = L/4` and `x = 3L/4`)
///    matches the analytical series-Kirchhoff flux `q_exact` and demonstrates
///    flux continuity across the rotated multi-material interface.
/// 3. Per-point `conductivity_ortho` and `ortho_frame_d1`/`ortho_frame_d2`
///    match each material's configured law and rotated frame to `< 1e-11`.
fn multimat_ortho_laws_rotated_bilayer_kirchhoff_steady_state() {
    let dx = 0.001_f64;
    let delta = 3.0001 * dx;
    let l = 0.020_f64;
    let l_half = 0.5 * l;
    let ly = 0.007_f64;
    let lz = 0.007_f64;
    let collar = 0.003_f64;

    let t_left = 500.0_f64;
    let t_right = 300.0_f64;
    let t_ref = 300.0_f64;

    // mat_a: rotated 30 deg about z (cos^2 = 0.75, sin^2 = 0.25)
    let theta_a = PI / 6.0;
    let (sa, ca) = theta_a.sin_cos();
    let ka1_0 = 8.0_f64;
    let ka2_0 = 2.0_f64;
    let ba = 0.004_f64;
    let kxx_a0 = ka1_0 * ca * ca + ka2_0 * sa * sa; // 6.5

    // mat_b: rotated 60 deg about z (cos^2 = 0.25, sin^2 = 0.75)
    let theta_b = PI / 3.0;
    let (sb, cb) = theta_b.sin_cos();
    let kb1_0 = 12.0_f64;
    let kb2_0 = 3.0_f64;
    let bb = 0.002_f64;
    let kxx_b0 = kb1_0 * cb * cb + kb2_0 * sb * sb; // 5.25

    // Exact Kirchhoff potentials Phi_m(T) = kxx_m0 * (u + 0.5 * b_m * u^2), u = T - t_ref
    let phi_a = move |t: f64| -> f64 {
        let u = t - t_ref;
        kxx_a0 * (u + 0.5 * ba * u * u)
    };
    let phi_b = move |t: f64| -> f64 {
        let u = t - t_ref;
        kxx_b0 * (u + 0.5 * bb * u * u)
    };
    // Interface condition for equal half-lengths: Phi_a(T_L) - Phi_a(T_int) = Phi_b(T_int) - Phi_b(T_R)
    let rhs = phi_a(t_left) + phi_b(t_right);
    let quad_a = 0.5 * (kxx_a0 * ba + kxx_b0 * bb);
    let quad_b = kxx_a0 + kxx_b0;
    let u_int = (-quad_b + (quad_b * quad_b + 4.0 * quad_a * rhs).sqrt()) / (2.0 * quad_a);
    let t_int_exact = t_ref + u_int;
    let q_exact = (phi_b(t_int_exact) - phi_b(t_right)) / l_half;
    let exact_t = move |x: f64| -> f64 {
        if x <= l_half {
            let phi_x = phi_a(t_left) - q_exact * x;
            let u = (-1.0 + (1.0 + 2.0 * ba * (phi_x / kxx_a0)).sqrt()) / ba;
            t_ref + u
        } else {
            let phi_x = phi_b(t_int_exact) - q_exact * (x - l_half);
            let u = (-1.0 + (1.0 + 2.0 * bb * (phi_x / kxx_b0)).sqrt()) / bb;
            t_ref + u
        }
    };

    let toml_cfg = format!(
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = {x_dom_lo}
x_high = {x_dom_hi}
y_low = 0.0
y_high = {ly}
z_low = 0.0
z_high = {lz}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.1
bin_size = 0.0034
every = 0
sort_every = 0

[dev_soil_peri]
horizon = {delta}

[[dev_soil_peri.materials]]
name = "mat_a"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.materials]]
name = "mat_b"
youngs_mod = 1.0e9
density = 1.0

[[dev_soil_peri.lattice]]
material = "mat_a"
min = [{x_min}, 0.0, 0.0]
max = [{l_half}, {ly}, {lz}]
spacing = {dx}

[[dev_soil_peri.lattice]]
material = "mat_b"
min = [{l_half}, 0.0, 0.0]
max = [{x_max}, {ly}, {lz}]
spacing = {dx}

[peri_thermal]
dim = 3
heat_capacity = 1.0
initial_temperature = 400.0
surface_correction = true

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_a"
law = [
    {{ law = "linear", k0 = {ka1_0}, b = {ba}, t_ref = {t_ref} }},
    {{ law = "linear", k0 = {ka2_0}, b = {ba}, t_ref = {t_ref} }},
    {{ law = "constant", k0 = 1.5 }},
]
ortho_frame = {{ d1 = [{ca}, {sa}, 0.0], d2 = [{nsa}, {ca}, 0.0] }}

[[peri_thermal.material_conductivity_ortho_laws]]
material = "mat_b"
k1 = {{ law = "linear", k0 = {kb1_0}, b = {bb}, t_ref = {t_ref} }}
k2 = {{ law = "linear", k0 = {kb2_0}, b = {bb}, t_ref = {t_ref} }}
k3 = {{ law = "constant", k0 = 2.0 }}
ortho_frame = {{ d1 = [{cb}, {sb}, 0.0], d2 = [{nsb}, {cb}, 0.0] }}

[[peri_thermal.fixed_layers]]
axis = 0
side = "low"
face = 0.0
depth = {collar}
value = {t_left}
mode = "mirror"

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {l}
depth = {collar}
value = {t_right}
mode = "mirror"

[run]
steps = 3000
dt = 1.5e-8
thermo = 3000
"#,
        x_dom_lo = -collar - 2.0 * dx,
        x_dom_hi = l + collar + 2.0 * dx,
        x_min = -collar,
        x_max = l + collar,
        nsa = -sa,
        nsb = -sb,
    );

    #[derive(Clone, Default)]
    struct BilayerRes {
        max_t_err_bulk: f64,
        max_t_err_all: f64,
        max_k_err: f64,
        max_frame_err: f64,
        q_left: f64,
        q_right: f64,
        n_interior: usize,
        n_bulk: usize,
    }
    #[derive(Clone)]
    struct BilayerCap(Arc<Mutex<BilayerRes>>);

    let cap = BilayerCap(Arc::new(Mutex::new(BilayerRes::default())));
    let mut app = build_thermal_app(&toml_cfg);
    app.add_resource(cap.clone());

    let frame_a = OrthoFrame::from_z_rotation(theta_a);
    let frame_b = OrthoFrame::from_z_rotation(theta_b);

    app.add_setup_system(
        move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_bilayer");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_bilayer");
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                th.temperature[i] = t_left + (x / l) * (t_right - t_left);
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              cfg: Res<ThermalConfig>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>,
              cap: Res<BilayerCap>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let th = registry.expect::<PeriThermalAtom>("check_bilayer_preforce");
            let mut max_k_err = 0.0_f64;
            let mut max_frame_err = 0.0_f64;
            for i in 0..nlocal {
                let (mat_name, exp_f) = if atoms.atom_type[i] == 0 {
                    ("mat_a", frame_a)
                } else {
                    ("mat_b", frame_b)
                };
                let exp_k = cfg.conductivity_ortho_at_for_material(mat_name, th.temperature[i]);
                for (a, &ek) in exp_k.iter().enumerate() {
                    max_k_err = max_k_err.max((th.conductivity_ortho[i][a] - ek).abs());
                    max_frame_err = max_frame_err.max((th.ortho_frame_d1[i][a] - exp_f.e1[a]).abs());
                    max_frame_err = max_frame_err.max((th.ortho_frame_d2[i][a] - exp_f.e2[a]).abs());
                }
            }
            let mut guard = cap.0.lock().unwrap();
            guard.max_k_err = max_k_err;
            guard.max_frame_err = max_frame_err;
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.add_update_system(
        move |atoms: Res<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<ThermalConfig>,
              domain: Res<Domain>,
              run_state: Res<RunState>,
              run_config: Res<RunConfig>,
              cap: Res<BilayerCap>| {
            if run_state.total_cycle + 1 < run_config.current_stage(0).steps as usize {
                return;
            }
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("sample_bilayer");
            let th = registry.expect::<PeriThermalAtom>("sample_bilayer");
            let bond_store = registry.expect::<BondStore>("sample_bilayer");
            let map = ThermalTagIndex::build(&atoms);

            let mut max_t_err_bulk = 0.0_f64;
            let mut max_t_err_all = 0.0_f64;
            let mut n_interior = 0usize;
            let mut n_bulk = 0usize;
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                if x > 0.5 * dx && x < l - 0.5 * dx {
                    let err = (th.temperature[i] - exact_t(x)).abs();
                    max_t_err_all = max_t_err_all.max(err);
                    n_interior += 1;
                    if (x - l_half).abs() >= delta {
                        max_t_err_bulk = max_t_err_bulk.max(err);
                        n_bulk += 1;
                    }
                }
            }
            let q_left = plane_crossing_heat_flux_in_domain(
                0,
                0.25 * l,
                &atoms,
                &pd,
                &th,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
            ) / (ly * lz);
            let q_right = plane_crossing_heat_flux_in_domain(
                0,
                0.75 * l,
                &atoms,
                &pd,
                &th,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
            ) / (ly * lz);
            let mut guard = cap.0.lock().unwrap();
            guard.max_t_err_bulk = max_t_err_bulk;
            guard.max_t_err_all = max_t_err_all;
            guard.q_left = q_left;
            guard.q_right = q_right;
            guard.n_interior = n_interior;
            guard.n_bulk = n_bulk;
        },
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();

    let res = cap.0.lock().unwrap().clone();
    assert!(res.n_interior > 0 && res.n_bulk > 0);
    assert!(
        res.max_k_err < 1e-11,
        "per-material ortho k(T) mismatch: {:.3e}",
        res.max_k_err
    );
    assert!(
        res.max_frame_err < 1e-14,
        "per-material ortho frame mismatch: {:.3e}",
        res.max_frame_err
    );
    // Outside the delta-wide nonlocal interface transition layer around x = L/2,
    // the temperature matches the local piecewise Kirchhoff solution closely;
    // across the sharp slope kink at x = L/2, O(delta) nonlocal smoothing is bounded.
    assert!(
        res.max_t_err_bulk < 5.0,
        "rotated bilayer bulk Kirchhoff T(x) error too large: {:.3} K (all={:.3} K, T_int_exact={t_int_exact:.2} K)",
        res.max_t_err_bulk,
        res.max_t_err_all
    );
    assert!(
        res.max_t_err_all < 9.0,
        "rotated bilayer interface Kirchhoff T(x) error too large: {:.3} K (T_int_exact={t_int_exact:.2} K)",
        res.max_t_err_all
    );
    let q_left_rel = (res.q_left - q_exact).abs() / q_exact.abs();
    let q_right_rel = (res.q_right - q_exact).abs() / q_exact.abs();
    let q_cont_rel = (res.q_left - res.q_right).abs() / q_exact.abs();
    assert!(
        q_left_rel < 0.025 && q_right_rel < 0.025,
        "bilayer heat flux mismatch: q_left={:.4e} (rel={q_left_rel:.4}), q_right={:.4e} (rel={q_right_rel:.4}), q_exact={q_exact:.4e}",
        res.q_left,
        res.q_right
    );
    assert!(
        q_cont_rel < 0.005,
        "bilayer flux continuity mismatch between left and right halves: rel={q_cont_rel:.4}"
    );
}

fn ortho_3d_principal_axis_fourier_conduction_exact_across_low_m() {
    // Analytical principal-axis steady-state conduction gate across
    // m in {2.015, 3.015, 4.015} for both transversely isotropic
    // k = [2.0, 2.0, 1.0] and fully orthotropic k = [6.0, 2.5, 1.0].
    // With the coupled 3x3 fourth-moment surface correction, every principal
    // axis recovers exact linear steady state and Fourier plane-crossing heat
    // flux Q_a = -k_a * grad * A to machine precision (eliminating the
    // uncoupled -5.36% k_z bias at m = 2.015 and +3.45% at m = 3.015).
    let dx = 0.001_f64;
    let grad = 5000.0_f64;
    let t_low = 300.0_f64;
    let m_values = [2.015_f64, 3.015, 4.015];
    let k_cases = [[2.0_f64, 2.0, 1.0], [6.0_f64, 2.5, 1.0]];

    for m in m_values {
        let delta = m * dx;
        let m_ceil = m.ceil() as usize;
        // 2*ceil(m)*dx mirror collar ensures collar points within delta of
        // the physical interior have complete cubic-lattice families.
        let collar = (2 * m_ceil) as f64 * dx;
        let l_axis = 0.010_f64;
        // Transverse periodic span > 2*delta so no bond wraps onto itself.
        let n_trans = 2 * m_ceil + 1;
        let l_trans = (n_trans as f64) * dx;
        let area = l_trans * l_trans;
        let t_high = t_low + grad * l_axis;
        let bin_size = (delta * 1.15).max(0.0025);

        for ks in k_cases {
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
bin_size = {bin_size}
every = 0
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
steps = 15
dt = 5.0e-10
thermo = 15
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
                    let pd = registry.expect::<PeriAtom>("init_linear_low_m");
                    let mut th = registry.expect_mut::<PeriThermalAtom>("init_linear_low_m");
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
                    let pd = registry.expect::<PeriAtom>("check_final_low_m");
                    let th = registry.expect::<PeriThermalAtom>("check_final_low_m");
                    let bonds = registry.expect::<BondStore>("check_final_low_m");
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
                    "m={m}, k={ks:?}, axis {axis}: linear steady state drifted by {:.3e}",
                    res.max_temp_err
                );

                let expected_flux = -ks[axis] * grad * area;
                let rel_flux_err = (res.flux_mid - expected_flux).abs() / expected_flux.abs();
                assert!(
                    rel_flux_err < 1e-11,
                    "m={m}, k={ks:?}, axis {axis}: flux={:.12e}, expected={:.12e}, rel_err={rel_flux_err:.3e}",
                    res.flux_mid,
                    expected_flux
                );
            }
        }
    }
}

fn ortho_3d_periodic_eigenmode_decay_across_m_ratios() {
    // Transient 3-D periodic eigenmode decay gate across m in {2.015, 3.015, 4.015}
    // for k = [2.0, 2.0, 1.0]. With the coupled fourth-moment correction, the
    // realized principal conductivities match classical k_a within the small
    // O((k_wave * delta)^2) nonlocal dispersion envelope (no -5.36% / +3.45%
    // low-m quadrature bias).
    let n = 16usize;
    let dx = 0.001_f64;
    let l = (n as f64) * dx;
    let ks = [2.0_f64, 2.0, 1.0];
    let rho_c = 1.0_f64;
    let t0 = 300.0_f64;
    let amps = [40.0_f64, 30.0, 20.0];
    let dt = 2.0e-9_f64;
    let steps = 400usize;
    let t_final = (steps as f64) * dt;
    let k_wave = 2.0 * PI / l;

    for m in [2.015_f64, 3.015, 4.015] {
        let delta = m * dx;
        let bin_size = (delta * 1.15).max(0.0025);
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
bin_size = {bin_size}
every = 0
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

        let init_modes = move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>, cap: Res<Capture>| {
            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("init_modes_m");
            let mut th = registry.expect_mut::<PeriThermalAtom>("init_modes_m");
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                th.temperature[i] = t0
                    + amps[0] * (k_wave * p[0]).cos()
                    + amps[1] * (k_wave * p[1]).cos()
                    + amps[2] * (k_wave * p[2]).cos();
            }
            cap.0.lock().unwrap().e0 = compute_thermal_energy(&pd, &th, nlocal);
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
            let pd = registry.expect::<PeriAtom>("sample_final_m");
            let th = registry.expect::<PeriThermalAtom>("sample_final_m");
            let bonds = registry.expect::<BondStore>("sample_final_m");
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
            "m={m}: dt {dt:.3e} must be below stable bound {:.3e}",
            res.dt_stable
        );
        let e_rel = (res.e_final - res.e0).abs() / res.e0.abs();
        assert!(
            e_rel < 1e-12,
            "m={m}: periodic orthotropic energy drift too large: {e_rel:.3e}"
        );

        let mut k_meas = [0.0_f64; 3];
        for a in 0..3 {
            let lambda_meas = -(res.amps_final[a] / amps[a]).ln() / t_final;
            k_meas[a] = lambda_meas * rho_c / (k_wave * k_wave);
        }
        // Analytical nonlocal dispersion O((k_wave * delta)^2 / 12) is small at
        // m = 2.015 (~1.5% for k_wave*dx = pi/8) and grows with m^2 (~6% at m = 4.015),
        // always negative (slightly slower decay than local) and without the
        // +3.45% / -5.36% quadrature-coupling bias.
        let disp_bound = 0.02 + 0.005 * m * m;
        for a in 0..3 {
            let rel_k = (k_meas[a] - ks[a]).abs() / ks[a];
            assert!(
                rel_k < disp_bound,
                "m={m}, axis {a}: k_meas={:.4} vs k={} (rel={rel_k:.4}, bound={disp_bound:.4})",
                k_meas[a],
                ks[a]
            );
        }
        // Transverse isotropy: k_meas[0] == k_meas[1] to machine precision.
        assert!(
            (k_meas[0] - k_meas[1]).abs() / k_meas[0] < 1e-12,
            "m={m}: expected k_x == k_y, got {:?}",
            k_meas
        );
        // Anisotropy ratio k_x / k_z recovers 2.0 cleanly across all m.
        let ratio_xz = k_meas[0] / k_meas[2];
        assert!(
            (ratio_xz - 2.0).abs() / 2.0 < 0.03,
            "m={m}: expected k_x/k_z ~ 2.0, got {ratio_xz:.4} (k_meas={k_meas:?})"
        );
    }
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. With MPI its cases share one initialize/finalize and
/// run in sequence, without MPI they run in parallel (see
/// `soil_peri_mpi_session`). Add any new `App`-driven test here as a case that
/// shares nothing with the others, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_independent_cases(soil_peri_mpi_session::cases![
        ortho_3d_periodic_eigenmode_decay_matches_analytical,
        ortho_3d_mirror_steady_state_and_fourier_flux_all_axes,
        ortho_3d_insulated_heterogeneous_conserves_energy_and_maximum_principle,
        ortho_isotropic_limit_matches_isotropic_plugin_path,
        ortho_3d_rotated_frame_eigenmode_decay_matches_analytical,
        ortho_3d_arbitrary_rotated_frame_eigenmode_decay_matches_analytical,
        ortho_temp_dependent_per_axis_kirchhoff_steady_state_and_conservation,
        multimat_ortho_laws_rotated_bilayer_kirchhoff_steady_state,
        ortho_3d_principal_axis_fourier_conduction_exact_across_low_m,
        ortho_3d_periodic_eigenmode_decay_across_m_ratios,
    ]);
}
