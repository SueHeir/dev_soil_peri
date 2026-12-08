//! Coupled 2-D plane-strain Mandel consolidation in ordinary state-based
//! peridynamics (`soil_peri_state` + `soil_peri_poro`).
//!
//! Models a poroelastic slab of width `2a` (`x in [-a, a]`, flanked by drained
//! lateral collars `|x| in (a, a + delta]` held at `p = 0`), periodic in `y`
//! (plane strain `eps_yy = 0`), and periodic in `z` under a uniform vertical
//! strain `eps_zz(t)` enforcing the rigid, frictionless, impermeable platen
//! condition with constant total vertical compressive load `2 F` per unit
//! out-of-plane length (`mean_x sigma_zz = -F / a`).
//!
//! Because lateral drainage at `x = +/- a` softens the edges first, vertical
//! load transfers to the undrained core near `x = 0`, producing the classic
//! non-monotonic **Mandel-Cryer** pore-pressure overshoot `p(0, t) > p_0`
//! before diffusive decay to zero while the platen settles from the undrained
//! limit `-F (1 - nu_u) b / (2 G a)` to the drained limit `-F (1 - nu) b / (2 G a)`.
//!
//! ```bash
//! cargo run --release --example pd_poroelastic_mandel \
//!   --no-default-features --features precision-double \
//!   -- examples/pd_poroelastic_mandel/config.toml
//! ```

use soil_peri_core::soil_peri_state::{tag_index_map, PeriStateAtom, PeriStateDataPlugin, StateConfig};
use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Domain;
use soil_peri_poro::{
    compute_fluid_flux_in_domain, compute_stable_dt, flux_divergence_on_point,
    publish_poro_coupling_fields, solve_slab_mechanical_equilibrium, FluidFluxField, PeriPoroAtom,
    PeriPoroDataPlugin, PorePressureField, PoroConfig, SlabSlices, SlabStiffnessSolver,
};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct MandelConfig {
    /// Specimen half-width `a` [m] (`x in [-a, a]`).
    half_width: f64,
    /// Specimen half-height `b` [m] (used to scale `u_z(b, t) = eps_zz(t) * b`).
    half_height: f64,
    /// Lattice spacing `dx` [m].
    dx: f64,
    /// Compressive half-load `F` per unit out-of-plane length [N/m] (mean `sigma_zz = -F / a`).
    half_load: f64,
    /// Target final dimensionless time `tau = c * t / a^2`.
    tau_end: f64,
    /// Explicit Darcy CFL safety factor (`<= 0.4`).
    cfl: f64,
    /// Dimensionless times `tau` at which to emit `PROFILE` snapshots.
    snapshot_taus: Vec<f64>,
    /// Maximum fixed-stress sub-iterations per step.
    max_fs_iters: usize,
    /// Relative fixed-stress pressure convergence tolerance.
    fs_tol: f64,
    /// Emit `HISTORY` every `history_every` steps.
    history_every: usize,
}

impl Default for MandelConfig {
    fn default() -> Self {
        Self {
            half_width: 1.0,
            half_height: 1.0,
            dx: 1.0 / 16.0,
            half_load: 1.0e4,
            tau_end: 0.6,
            cfl: 0.35,
            snapshot_taus: vec![0.02, 0.05, 0.1, 0.2, 0.4, 0.6],
            max_fs_iters: 25,
            fs_tol: 1.0e-7,
            history_every: 10,
        }
    }
}

#[derive(Default)]
struct MandelDone(bool);

#[allow(clippy::too_many_arguments)]
fn run_mandel(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<MandelConfig>,
    mut domain: ResMut<Domain>,
    mut pressure_field: ResMut<PorePressureField>,
    mut flux_field: ResMut<FluidFluxField>,
    mut done: ResMut<MandelDone>,
) {
    if done.0 {
        return;
    }
    done.0 = true;

    let bond_store = registry.expect::<BondStore>("mandel");
    let pd = registry.expect::<PeriAtom>("mandel");
    let mut st = registry.expect_mut::<PeriStateAtom>("mandel");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("mandel");
    let map = tag_index_map(&atoms);

    let slab = SlabSlices::from_periodic_slab(&atoms, &pd, &domain, cfg.half_width, cfg.dx);
    let ns = slab.n_slices();

    // Biot poroelastic parameter mapping.
    let mat = &table.materials[0];
    let g_shear = mat.shear_modulus;
    let k_bulk = mat.bulk_modulus;
    let nu = mat.poisson_ratio;
    let m_c = k_bulk + (4.0 / 3.0) * g_shear;
    let alpha = poro_cfg.biot_alpha;
    let s_eps = poro_cfg.storage;
    let s_uni = s_eps + (alpha * alpha) / m_c;
    let k_u = k_bulk + (alpha * alpha) / s_eps;
    let skempton_b = (k_u - k_bulk) / (alpha * k_u);
    let nu_u = (3.0 * k_u - 2.0 * g_shear) / (2.0 * (3.0 * k_u + g_shear));
    let k0 = poro_cfg.permeability.eval(0.0);
    let c_diff = (k0 / poro_cfg.viscosity) / s_uni;

    let p0_analytic = cfg.half_load * skempton_b * (1.0 + nu_u) / (3.0 * cfg.half_width);
    let uz0_analytic =
        -cfg.half_load * (1.0 - nu_u) * cfg.half_height / (2.0 * g_shear * cfg.half_width);
    let uz_inf_analytic =
        -cfg.half_load * (1.0 - nu) * cfg.half_height / (2.0 * g_shear * cfg.half_width);
    let target_mean_szz = -cfg.half_load / cfg.half_width;

    // Fixed-stress stabilization parameter S_fs = S_eps + alpha^2 / K (unconditionally stable).
    let s_fs = s_eps + (alpha * alpha) / k_bulk;

    let stiffness = SlabStiffnessSolver::assemble(
        &slab,
        &mut atoms,
        &pd,
        &mut st,
        &bond_store,
        &table,
        &state_cfg,
        &mut domain,
        &map,
    );
    let mut eq_ws = stiffness.make_workspace();

    // Step 0: Undrained loading at t = 0+ (S_eps * p + alpha * theta = 0 in interior).
    let mut u_x = vec![0.0; ns];
    for &s_idx in &slab.interior {
        for &i in slab.slice_atoms(s_idx) {
            poro.pore_pressure[i] = 0.0;
            poro.fixed_pressure[i] = 0.0;
        }
    }
    slab.apply_drained_collars(&mut poro);

    let mut undrained_fs_res = 0.0;
    for _ in 0..160 {
        solve_slab_mechanical_equilibrium(
            &stiffness,
            &mut u_x,
            target_mean_szz,
            &slab,
            &mut atoms,
            &pd,
            &mut st,
            &poro,
            &bond_store,
            &table,
            &state_cfg,
            &poro_cfg,
            &mut domain,
            &map,
            false,
            &mut eq_ws,
        );
        let mut max_dp = 0.0f64;
        for &s_idx in &slab.interior {
            let rep = slab.representative(s_idx);
            let p_old = poro.pore_pressure[rep];
            let resid = -(s_eps * p_old + alpha * st.theta[rep]);
            let dp = resid / s_fs;
            let p_new = p_old + dp;
            for &i in slab.slice_atoms(s_idx) {
                poro.pore_pressure[i] = p_new;
            }
            max_dp = max_dp.max(dp.abs());
        }
        slab.apply_drained_collars(&mut poro);
        undrained_fs_res = max_dp / p0_analytic.max(1.0);
        if undrained_fs_res <= cfg.fs_tol {
            break;
        }
    }
    let (mut eps_zz, load_err0) = solve_slab_mechanical_equilibrium(
        &stiffness,
        &mut u_x,
        target_mean_szz,
        &slab,
        &mut atoms,
        &pd,
        &mut st,
        &poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &mut domain,
        &map,
        true,
        &mut eq_ws,
    );

    // Locate center slice closest to x = 0.
    let center_slice = slab.center_slice();
    let p0_sim = poro.pore_pressure[slab.representative(center_slice)];
    let uz0_sim = eps_zz * cfg.half_height;

    // Explicit Darcy step size based on coupled diffusivity c_diff.
    let dt_crit_rigid = compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);
    let dt_crit_coupled = dt_crit_rigid * (s_uni / s_eps);
    let t_end = cfg.tau_end * cfg.half_width * cfg.half_width / c_diff;
    let dt_target = cfg.cfl * dt_crit_coupled;
    let n_steps = (t_end / dt_target).ceil().max(1.0) as usize;
    let dt = t_end / (n_steps as f64);

    println!(
        "CONFIG a={:.6} b={:.6} dx={:.8} delta={:.8} m={:.4} n_slices={} n_interior={} n_atoms={} \
         G={:.6e} nu={:.6} nu_u={:.6} B={:.6} c={:.6e} F={:.6e} \
         p0_analytic={:.6e} p0_sim={:.6e} uz0_analytic={:.6e} uz0_sim={:.6e} \
         uz_inf_analytic={:.6e} dt={:.6e} n_steps={} load_err0={:.3e} undrained_fs_res={:.3e}",
        cfg.half_width,
        cfg.half_height,
        cfg.dx,
        table.horizon,
        table.horizon / cfg.dx,
        ns,
        slab.interior.len(),
        atoms.nlocal(),
        g_shear,
        nu,
        nu_u,
        skempton_b,
        c_diff,
        cfg.half_load,
        p0_analytic,
        p0_sim,
        uz0_analytic,
        uz0_sim,
        uz_inf_analytic,
        dt,
        n_steps,
        load_err0,
        undrained_fs_res,
    );

    let mut snapshots = cfg.snapshot_taus.clone();
    snapshots.sort_by(|a, b| a.total_cmp(b));
    let mut next_snap = 0usize;

    let mut p_prev = vec![0.0; ns];
    let mut theta_prev = vec![0.0; ns];
    let mut flux_div_n = vec![0.0; ns];
    let mut fam_div: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);

    let mut peak_center_ratio = p0_sim / p0_analytic;
    let mut peak_tau = 0.0f64;
    let mut max_load_err = load_err0;
    let mut max_fs_res = undrained_fs_res;

    for step in 1..=n_steps {
        let t = (step as f64) * dt;
        let tau = c_diff * t / (cfg.half_width * cfg.half_width);
        let need_full = step == 1
            || step % cfg.history_every == 0
            || step == n_steps
            || (next_snap < snapshots.len()
                && tau + 0.5 * c_diff * dt / (cfg.half_width * cfg.half_width)
                    >= snapshots[next_snap]);

        // 1. Explicit nonlocal Darcy flux divergence at t^n.
        for &s_idx in &slab.interior {
            let rep = slab.representative(s_idx);
            p_prev[s_idx] = poro.pore_pressure[rep];
            theta_prev[s_idx] = st.theta[rep];
            flux_div_n[s_idx] = flux_divergence_on_point(
                rep, &pd, &poro, &bond_store, &table, &state_cfg, &map, &mut fam_div,
            );
        }

        // 2. Fixed-stress coupled sub-iterations for step n -> n+1.
        let mut step_fs_res = 0.0;
        let mut step_load_err = 0.0;
        for fs_iter in 0..cfg.max_fs_iters {
            let mut max_dp = 0.0f64;
            for &s_idx in &slab.interior {
                let rep = slab.representative(s_idx);
                let p_k = poro.pore_pressure[rep];
                let theta_k = st.theta[rep];
                let resid = dt * flux_div_n[s_idx]
                    - s_eps * (p_k - p_prev[s_idx])
                    - alpha * (theta_k - theta_prev[s_idx]);
                let dp = resid / s_fs;
                let p_new = p_k + dp;
                for &i in slab.slice_atoms(s_idx) {
                    poro.pore_pressure[i] = p_new;
                    poro.pressure_rate[i] = (p_new - p_prev[s_idx]) / dt;
                }
                max_dp = max_dp.max(dp.abs());
            }
            slab.apply_drained_collars(&mut poro);

            let (ez, lerr) = solve_slab_mechanical_equilibrium(
                &stiffness,
                &mut u_x,
                target_mean_szz,
                &slab,
                &mut atoms,
                &pd,
                &mut st,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &poro_cfg,
                &mut domain,
                &map,
                false,
                &mut eq_ws,
            );
            eps_zz = ez;
            step_load_err = lerr;
            step_fs_res = max_dp / p0_analytic.max(1.0);
            if fs_iter > 0 && step_fs_res <= cfg.fs_tol {
                break;
            }
        }

        if need_full {
            let (ez, lerr) = solve_slab_mechanical_equilibrium(
                &stiffness,
                &mut u_x,
                target_mean_szz,
                &slab,
                &mut atoms,
                &pd,
                &mut st,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &poro_cfg,
                &mut domain,
                &map,
                true,
                &mut eq_ws,
            );
            eps_zz = ez;
            step_load_err = lerr;
            compute_fluid_flux_in_domain(
                &atoms, &pd, &mut poro, &bond_store, &table, &state_cfg, &domain, &map,
            );
            publish_poro_coupling_fields(&atoms, &pd, &poro, &mut pressure_field, &mut flux_field);
        }

        max_load_err = max_load_err.max(step_load_err);
        max_fs_res = max_fs_res.max(step_fs_res);

        let p_center = poro.pore_pressure[slab.representative(center_slice)];
        let center_ratio = p_center / p0_analytic;
        if center_ratio > peak_center_ratio {
            peak_center_ratio = center_ratio;
            peak_tau = tau;
        }

        if step == 1 || step % cfg.history_every == 0 || step == n_steps {
            let uz = eps_zz * cfg.half_height;
            println!(
                "HISTORY step={step} t={t:.8e} tau={tau:.8} p_center={p_center:.8e} \
                 p_center_norm={center_ratio:.8} uz={uz:.8e} fs_res={step_fs_res:.3e} \
                 load_err={step_load_err:.3e}"
            );
        }

        while next_snap < snapshots.len()
            && tau + 0.5 * c_diff * dt / (cfg.half_width * cfg.half_width) >= snapshots[next_snap]
        {
            let target_tau = snapshots[next_snap];
            for &s_idx in &slab.interior {
                let x = slab.x_coords()[s_idx];
                let rep = slab.representative(s_idx);
                let p_s = poro.pore_pressure[rep];
                let qx_s = poro.fluid_flux[rep][0];
                println!(
                    "PROFILE tau_target={target_tau:.6} tau={tau:.8} x={x:.8} p={p_s:.8e} \
                     p_norm={:.8} ux={:.8e} qx={qx_s:.8e}",
                    p_s / p0_analytic,
                    u_x[s_idx],
                );
            }
            next_snap += 1;
        }
    }

    println!(
        "SUMMARY peak_center_ratio={peak_center_ratio:.8} peak_tau={peak_tau:.8} \
         max_fs_res={max_fs_res:.3e} max_load_err={max_load_err:.3e} \
         p_field_len={} q_field_len={}",
        pressure_field.len(),
        flux_field.len(),
    );
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);

    Config::load::<MandelConfig>(&mut app, "mandel");
    app.add_resource(MandelDone::default());

    app.add_update_system(
        run_mandel
            .after("peri_poro_build_norm")
            .label("mandel_solve"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
}
