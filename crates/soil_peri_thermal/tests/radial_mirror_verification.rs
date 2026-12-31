//! Analytic steady-state annular cylindrical conduction verification for
//! [`soil_peri_thermal::RadialFixedLayer`] in [`soil_peri_thermal::FixedLayerMode::Mirror`]
//! vs [`soil_peri_thermal::FixedLayerMode::Constant`] mode.
//!
//! Verifies:
//! 1. Mirror vs Constant boundary-layer accuracy on steady-state annular
//!    conduction `T_exact(r) = T_in + (T_out - T_in) * ln(r / R_in) / ln(R_out / R_in)`.
//! 2. `delta`-convergence at fixed `m = delta / dx` (mirror recovers near-second-order
//!    convergence while constant clamping exhibits `O(delta)` boundary-layer shift).
//! 3. `m`-convergence at fixed `delta` (non-conforming Cartesian boundary error
//!    vanishes cleanly as `m` increases).
//! 4. End-to-end 3D `PeriThermalPlugin` integration with TOML
//!    `[[peri_thermal.radial_fixed_layers]]` and `surface_correction = true`.

use soil_peri_thermal::boundary::{
    bond_correction, correction_factors, FixedLayerMode, FixedLayerTable, RadialFixedLayer, Side,
};
use soil_peri_thermal::kernel::{micro_conductivity, Dim};

#[derive(Clone, Copy, Debug)]
struct AnnularResult {
    delta: f64,
    l2_rel_err: f64,
    linf_rel_err: f64,
    steps: usize,
}

#[inline]
fn exact_annular_temp(r: f64, r_in: f64, r_out: f64, t_in: f64, t_out: f64) -> f64 {
    t_in + (t_out - t_in) * (r / r_in).ln() / (r_out / r_in).ln()
}

/// Solves 2D steady-state annular cylindrical heat conduction on a cell-centered
/// Cartesian lattice covering `R_in - delta <= r <= R_out + delta` using
/// allocation-free SoA [`FixedLayerTable`] radial collars.
fn solve_annular_2d(
    r_in: f64,
    r_out: f64,
    t_in: f64,
    t_out: f64,
    delta: f64,
    m: usize,
    mode: FixedLayerMode,
) -> AnnularResult {
    let dx = delta / (m as f64);
    let vol = dx * dx;
    let k = 1.0_f64;
    let rc = 1.0_f64;
    let kappa = micro_conductivity(k, delta, Dim::Two);

    let r_min = (r_in - delta).max(0.0);
    let r_max = r_out + delta;
    let n_half = (r_max / dx).ceil() as isize + 1;

    let mut xs: Vec<[f64; 3]> = Vec::new();
    let mut radii: Vec<f64> = Vec::new();
    for ix in -n_half..n_half {
        let x = (ix as f64 + 0.5) * dx;
        for iy in -n_half..n_half {
            let y = (iy as f64 + 0.5) * dx;
            let r = x.hypot(y);
            if r >= r_min - 1e-12 && r <= r_max + 1e-12 {
                xs.push([x, y, 0.0]);
                radii.push(r);
            }
        }
    }
    let n = xs.len();

    let inner = RadialFixedLayer {
        axis: 2,
        center: [0.0, 0.0, 0.0],
        side: Side::Low,
        radius: r_in,
        depth: delta,
        value: t_in,
        mode,
    };
    let outer = RadialFixedLayer {
        axis: 2,
        center: [0.0, 0.0, 0.0],
        side: Side::High,
        radius: r_out,
        depth: delta,
        value: t_out,
        mode,
    };
    let table = FixedLayerTable::build_radial(&[inner, outer], &xs);

    // Build cell-binned neighbor families for O(N * m^2) setup.
    let cell_size = delta;
    let grid_min = -(n_half as f64) * dx - dx;
    let grid_n = (((2.0 * (n_half as f64) * dx + 2.0 * dx) / cell_size).ceil() as usize).max(1);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); grid_n * grid_n];
    for (i, x) in xs.iter().enumerate() {
        let bx = (((x[0] - grid_min) / cell_size).floor() as usize).min(grid_n - 1);
        let by = (((x[1] - grid_min) / cell_size).floor() as usize).min(grid_n - 1);
        bins[bx * grid_n + by].push(i);
    }

    let delta_sq = delta * delta + 1e-12 * delta * delta;
    let mut is_interior = vec![false; n];
    for i in 0..n {
        is_interior[i] = radii[i] > r_in && radii[i] < r_out;
    }

    // Build CSR bond list + bulk interior surface correction factor to remove O(1/m)
    // lattice quadrature bias while keeping all physical interior bonds uniform.
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx: Vec<u32> = Vec::new();
    let mut bond_w: Vec<f64> = Vec::new();
    let mut f_bulk = [1.0_f64; 3];
    let mut bulk_computed = false;
    let mut family_geom: Vec<([f64; 3], f64)> = Vec::new();

    row_ptr.push(0usize);
    for i in 0..n {
        if !is_interior[i] {
            row_ptr.push(col_idx.len());
            continue;
        }
        let xi = xs[i];
        let bx = (((xi[0] - grid_min) / cell_size).floor() as isize).clamp(0, (grid_n - 1) as isize);
        let by = (((xi[1] - grid_min) / cell_size).floor() as isize).clamp(0, (grid_n - 1) as isize);

        family_geom.clear();
        for dbx in -1..=1 {
            let nbx = bx + dbx;
            if nbx < 0 || nbx >= grid_n as isize {
                continue;
            }
            for dby in -1..=1 {
                let nby = by + dby;
                if nby < 0 || nby >= grid_n as isize {
                    continue;
                }
                for &j in &bins[(nbx as usize) * grid_n + (nby as usize)] {
                    if j == i {
                        continue;
                    }
                    let d0 = xs[j][0] - xi[0];
                    let d1 = xs[j][1] - xi[1];
                    let r_sq = d0 * d0 + d1 * d1;
                    if r_sq <= delta_sq && r_sq > 0.0 {
                        let dist = r_sq.sqrt();
                        col_idx.push(j as u32);
                        bond_w.push(kappa * vol / dist);
                        if !bulk_computed {
                            family_geom.push(([d0, d1, 0.0], vol));
                        }
                    }
                }
            }
        }
        if !bulk_computed && !family_geom.is_empty() {
            f_bulk = correction_factors(k, kappa, &family_geom);
            bulk_computed = true;
        }
        row_ptr.push(col_idx.len());
    }

    // Apply bulk surface correction to bond weights and compute stable explicit dt.
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        if !is_interior[i] {
            continue;
        }
        let mut diag = 0.0;
        let xi = xs[i];
        for idx in row_ptr[i]..row_ptr[i + 1] {
            let j = col_idx[idx] as usize;
            let dv = [xs[j][0] - xi[0], xs[j][1] - xi[1], 0.0];
            let g = bond_correction(f_bulk, f_bulk, dv);
            bond_w[idx] *= g;
            diag += bond_w[idx];
        }
        if diag > max_diag {
            max_diag = diag;
        }
    }

    // Stable explicit Euler step (0.45 * rc / max_diag accounts for mirror weight <= 2).
    let dt = 0.45 * rc / max_diag;

    // Initialize interior to linear radial ramp (distinct from log exact solution),
    // then apply radial collar table.
    let mut temp = vec![0.0_f64; n];
    for i in 0..n {
        let s = ((radii[i] - r_in) / (r_out - r_in)).clamp(0.0, 1.0);
        temp[i] = t_in + (t_out - t_in) * s;
    }
    table.apply(&mut temp);

    let mut next_temp = temp.clone();
    let max_steps = 40_000usize;
    let delta_t_scale = (t_in - t_out).abs().max(1.0);
    let res_tol = 1e-7 * k * delta_t_scale / ((r_out - r_in) * (r_out - r_in));
    let mut steps = 0usize;

    for step in 1..=max_steps {
        let mut max_res = 0.0_f64;
        for i in 0..n {
            if !is_interior[i] {
                next_temp[i] = temp[i];
                continue;
            }
            let ti = temp[i];
            let mut hr = 0.0;
            for idx in row_ptr[i]..row_ptr[i + 1] {
                let j = col_idx[idx] as usize;
                hr += bond_w[idx] * (temp[j] - ti);
            }
            if hr.abs() > max_res {
                max_res = hr.abs();
            }
            next_temp[i] = ti + dt * hr / rc;
        }
        table.apply(&mut next_temp);
        std::mem::swap(&mut temp, &mut next_temp);
        steps = step;
        if step % 25 == 0 && max_res < res_tol {
            break;
        }
    }

    let mut err_sq_sum = 0.0;
    let mut ref_sq_sum = 0.0;
    let mut max_err = 0.0_f64;
    let mut interior_count = 0usize;
    for i in 0..n {
        if !is_interior[i] {
            continue;
        }
        let exact = exact_annular_temp(radii[i], r_in, r_out, t_in, t_out);
        let diff = (temp[i] - exact).abs();
        err_sq_sum += diff * diff;
        ref_sq_sum += delta_t_scale * delta_t_scale;
        if diff > max_err {
            max_err = diff;
        }
        interior_count += 1;
    }
    assert!(interior_count > 0);
    let l2_rel_err = (err_sq_sum / ref_sq_sum).sqrt();
    let linf_rel_err = max_err / delta_t_scale;

    AnnularResult {
        delta,
        l2_rel_err,
        linf_rel_err,
        steps,
    }
}

#[test]
fn annular_steady_state_mirror_beats_constant_and_converges_in_delta() {
    let r_in = 0.5;
    let r_out = 1.0;
    let t_in = 400.0;
    let t_out = 300.0;
    let m = 4;
    let deltas = [0.12, 0.08, 0.06, 0.04];

    let mut mirror_results = Vec::new();
    let mut const_results = Vec::new();

    for &delta in &deltas {
        let res_m = solve_annular_2d(r_in, r_out, t_in, t_out, delta, m, FixedLayerMode::Mirror);
        let res_c = solve_annular_2d(r_in, r_out, t_in, t_out, delta, m, FixedLayerMode::Constant);
        eprintln!(
            "delta={:.3} m={}: mirror L2={:.4e} Linf={:.4e} ({} steps) | constant L2={:.4e} Linf={:.4e} ({} steps)",
            delta,
            m,
            res_m.l2_rel_err,
            res_m.linf_rel_err,
            res_m.steps,
            res_c.l2_rel_err,
            res_c.linf_rel_err,
            res_c.steps
        );
        // Mirror collar must dramatically outperform constant clamping at every delta.
        assert!(
            res_m.l2_rel_err < 0.2 * res_c.l2_rel_err,
            "expected mirror L2 ({:.4e}) < 0.2 * constant L2 ({:.4e}) at delta={delta}",
            res_m.l2_rel_err,
            res_c.l2_rel_err
        );
        mirror_results.push(res_m);
        const_results.push(res_c);
    }

    // Verify monotone decrease with delta for mirror mode.
    for w in mirror_results.windows(2) {
        assert!(
            w[1].l2_rel_err < w[0].l2_rel_err,
            "mirror L2 error must decrease monotonically with delta: delta={} ({:.4e}) -> delta={} ({:.4e})",
            w[0].delta,
            w[0].l2_rel_err,
            w[1].delta,
            w[1].l2_rel_err
        );
    }

    // Overall delta convergence order from coarsest to finest delta.
    let first = mirror_results.first().unwrap();
    let last = mirror_results.last().unwrap();
    let mirror_order = (first.l2_rel_err / last.l2_rel_err).ln() / (first.delta / last.delta).ln();
    let const_first = const_results.first().unwrap();
    let const_last = const_results.last().unwrap();
    let const_order =
        (const_first.l2_rel_err / const_last.l2_rel_err).ln() / (const_first.delta / const_last.delta).ln();
    eprintln!(
        "Observed delta-convergence order (m={m}): mirror={mirror_order:.2}, constant={const_order:.2}"
    );

    assert!(
        mirror_order > 1.5,
        "expected radial mirror delta-convergence order > 1.5 (near O(delta^2)), got {mirror_order:.2}"
    );
    assert!(
        last.l2_rel_err < 2.0e-3,
        "expected finest radial mirror L2 rel error < 2e-3, got {:.4e}",
        last.l2_rel_err
    );
    assert!(
        last.linf_rel_err < 5.0e-3,
        "expected finest radial mirror Linf rel error < 5e-3, got {:.4e}",
        last.linf_rel_err
    );
}

#[test]
fn annular_steady_state_mirror_converges_in_m() {
    let r_in = 0.5;
    let r_out = 1.0;
    let t_in = 400.0;
    let t_out = 300.0;
    let delta = 0.08;
    let ms = [2usize, 3, 4, 5];

    let mut results = Vec::new();
    for &m in &ms {
        let res = solve_annular_2d(r_in, r_out, t_in, t_out, delta, m, FixedLayerMode::Mirror);
        eprintln!(
            "m-convergence: delta={:.3} m={}: mirror L2={:.4e} Linf={:.4e} ({} steps)",
            delta, m, res.l2_rel_err, res.linf_rel_err, res.steps
        );
        results.push(res);
    }

    // At fixed delta = 0.08, increasing m reduces discretization error and stays
    // tightly bounded near the continuum nonlocal limit (O(delta^2) ~ 1e-3).
    assert!(
        results.last().unwrap().l2_rel_err < results.first().unwrap().l2_rel_err,
        "expected m=5 L2 ({:.4e}) < m=2 L2 ({:.4e})",
        results.last().unwrap().l2_rel_err,
        results.first().unwrap().l2_rel_err
    );
    assert!(
        results.last().unwrap().l2_rel_err < 3.0e-3,
        "expected m=5 L2 rel error < 3e-3, got {:.4e}",
        results.last().unwrap().l2_rel_err
    );
    assert!(
        results.last().unwrap().linf_rel_err < 8.0e-3,
        "expected m=5 Linf rel error < 8e-3, got {:.4e}",
        results.last().unwrap().linf_rel_err
    );
}

fn plugin_3d_annular_radial_mirror_matches_analytic() {
    use std::sync::{Arc, Mutex};

    use grass_app::prelude::*;
    use grass_scheduler::prelude::*;
    use soil_peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin};
    use soil_peri_thermal::{PeriThermalAtom, PeriThermalPlugin};
    use soil_core::{
        Atom, AtomDataRegistry, CommunicationPlugin, Config, DomainPlugin, NeighborPlugin,
        ParticleSimScheduleSet, RunConfig, RunPlugin, RunState, ScheduleSetupSet,
    };

    // 3D periodic-z slab with radial collars at r = R_in = 0.015 and r = R_out = 0.030.
    let r_in = 0.015_f64;
    let r_out = 0.030_f64;
    let t_in = 400.0_f64;
    let t_out = 300.0_f64;

    // The points never move, so neighbors are rebuilt only on motion (`every = 0`).
    // `radial_mirror_mpi_invariance` rebuilds them in every step.
    let run_3d = |mode_str: &str| -> (f64, f64, usize) {
        let toml_cfg = format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = -0.036
x_high = 0.036
y_low = -0.036
y_high = 0.036
z_low = 0.0
z_high = 0.0075
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "periodic"

[neighbor]
skin_fraction = 1.2
bin_size = 0.0032
every = 0
sort_every = 0

[dev_soil_peri]
horizon = 0.003

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0
critical_stretch = 1.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [-0.0345, -0.0345, 0.0]
max = [0.0345, 0.0345, 0.0075]
spacing = 0.0015

[peri_thermal]
dim = "three"
conductivity = 1.0
heat_capacity = 1.0
initial_temperature = 350.0
reference_temperature = 350.0
surface_correction = true

[[peri_thermal.radial_fixed_layers]]
axis = 2
center = [0.0, 0.0, 0.0]
side = "low"
radius = 0.015
depth = 0.003
value = 400.0
mode = "{mode_str}"

[[peri_thermal.radial_fixed_layers]]
axis = 2
center = [0.0, 0.0, 0.0]
side = "high"
radius = 0.030
depth = 0.003
value = 300.0
mode = "{mode_str}"

[run]
dt = 3.0e-7
steps = 600
"#
        );

        let samples: Arc<Mutex<Vec<(f64, f64)>>> = Arc::new(Mutex::new(Vec::new()));
        let samples_out = Arc::clone(&samples);

        let mut app = App::new();
        app.add_resource(Config::from_str(&toml_cfg));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(DomainPlugin)
            .add_plugins(NeighborPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(PeriAtomPlugin)
            .add_plugins(PeriLatticePlugin)
            .add_plugins(PeriThermalPlugin);

        app.add_setup_system(
            (move |atoms: Res<Atom>, registry: Res<AtomDataRegistry>| {
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("init_annular_3d");
                let mut th = registry.expect_mut::<PeriThermalAtom>("init_annular_3d");
                for i in 0..nlocal {
                    let r = pd.ref_pos[i][0].hypot(pd.ref_pos[i][1]);
                    let s = ((r - r_in) / (r_out - r_in)).clamp(0.0, 1.0);
                    th.temperature[i] = t_in + (t_out - t_in) * s;
                }
            })
            .after("peri_thermal_init"),
            ScheduleSetupSet::Setup,
        );

        app.add_update_system(
            move |atoms: Res<Atom>,
                  registry: Res<AtomDataRegistry>,
                  run_cfg: Res<RunConfig>,
                  run_state: Res<RunState>| {
                let total_steps = run_cfg.current_stage(0).steps as usize;
                if run_state.total_cycle + 1 < total_steps {
                    return;
                }
                let nlocal = atoms.nlocal() as usize;
                let pd = registry.expect::<PeriAtom>("collect_annular_3d");
                let th = registry.expect::<PeriThermalAtom>("collect_annular_3d");
                let mut out = samples_out.lock().unwrap();
                for i in 0..nlocal {
                    let r = pd.ref_pos[i][0].hypot(pd.ref_pos[i][1]);
                    if r > r_in && r < r_out {
                        out.push((r, th.temperature[i]));
                    }
                }
            },
            ParticleSimScheduleSet::PostFinalIntegration,
        );

        app.start();

        let data = samples.lock().unwrap();
        assert!(!data.is_empty(), "expected interior annular points");
        let mut err_sq = 0.0;
        let mut max_err = 0.0_f64;
        let scale = (t_in - t_out).abs();
        for &(r, t_num) in data.iter() {
            let t_ex = exact_annular_temp(r, r_in, r_out, t_in, t_out);
            let diff = (t_num - t_ex).abs();
            err_sq += diff * diff;
            max_err = max_err.max(diff);
        }
        let l2_rel = (err_sq / (data.len() as f64)).sqrt() / scale;
        let linf_rel = max_err / scale;
        (l2_rel, linf_rel, data.len())
    };

    let (mirror_l2, mirror_linf, n_int) = run_3d("mirror");
    let (const_l2, const_linf, _) = run_3d("constant");
    eprintln!(
        "3D PeriThermalPlugin annular (N_int={n_int}): mirror L2={mirror_l2:.4e} Linf={mirror_linf:.4e} | constant L2={const_l2:.4e} Linf={const_linf:.4e}"
    );
    assert!(
        mirror_l2 < 0.35 * const_l2,
        "expected 3D mirror L2 ({mirror_l2:.4e}) < 0.35 * constant L2 ({const_l2:.4e})"
    );
    assert!(
        mirror_l2 < 1.0e-2,
        "expected 3D PeriThermalPlugin annular mirror L2 rel error < 1e-2, got {mirror_l2:.4e}"
    );
    assert!(
        mirror_linf < 2.5e-2,
        "expected 3D PeriThermalPlugin annular mirror Linf rel error < 2.5e-2, got {mirror_linf:.4e}"
    );
}

/// The single `#[test]` in this binary that builds GRASS `App`s with
/// `CommunicationPlugin`. Its cases share one MPI initialize/finalize and run
/// in sequence on one thread (see `soil_peri_mpi_session`). Add any new
/// `App`-driven test here as a case, not as its own `#[test]`.
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        plugin_3d_annular_radial_mirror_matches_analytic,
    ]);
}
