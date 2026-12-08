//! Coupled 1-D Terzaghi consolidation in ordinary state-based peridynamics
//! (`soil_peri_state` + `soil_peri_poro`).
//!
//! A 3-D poroelastic column spans `x in [0, H]` with periodic lateral faces
//! (`y`, `z`, enforcing uniaxial strain `u_y = u_z = 0`), a drained loaded top
//! collar `x in [-delta, 0)` (`p = 0`, constant compressive overburden `sigma_0`),
//! and a rigid impermeable base collar `x in (H, H + delta]` (`u_x = 0`, even
//! pressure reflection `dp/dx = 0` at `x = H`).
//!
//! At `t = 0+`, the overburden `sigma_0` is applied under undrained conditions
//! (`S_eps * p + alpha * theta = 0`), producing uniform initial excess pore
//! pressure `p_0 = (alpha / (M_c * S_uni)) * sigma_0` and undrained settlement
//! `s(0+) = (S_eps / (M_c * S_uni)) * sigma_0 * H`.
//!
//! For `t > 0`, the driver advances coupled quasi-static poroelasticity via a
//! fixed-stress staggered scheme using `soil_peri_state` (LPS mechanics) and
//! `soil_peri_poro` (`ColumnSlices`, `SliceStiffnessSolver`,
//! `solve_slice_mechanical_equilibrium`, nonlocal Darcy flux divergence, fluid
//! flux, and coupling-readable `PorePressureField` / `FluidFluxField`
//! resources).
//!
//! ```bash
//! cargo run --release --example pd_terzaghi_consolidation \
//!   --no-default-features --features precision-double \
//!   -- examples/pd_terzaghi_consolidation/config.toml
//! ```

use soil_peri_core::soil_peri_state::{tag_index_map, PeriStateAtom, PeriStateDataPlugin, StateConfig};
use soil_peri_core::prelude::*;
use soil_peri_core::soil_core::Domain;
use soil_peri_poro::{
    compute_fluid_flux_in_domain, compute_stable_dt, flux_divergence_on_point,
    publish_poro_coupling_fields, solve_slice_mechanical_equilibrium, ColumnSlices, FluidFluxField,
    PeriPoroAtom, PeriPoroDataPlugin, PorePressureField, PoroConfig, SliceStiffnessSolver,
};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct TerzaghiConfig {
    /// Physical column height `H` [m].
    height: f64,
    /// Lattice spacing `dx` [m].
    dx: f64,
    /// Compressive overburden traction `sigma_0` [Pa] applied at `x = 0` (+x direction).
    load: f64,
    /// Target final dimensionless Terzaghi time factor `T_v = c_v * t / H^2`.
    tv_end: f64,
    /// Safety factor on the coupled explicit Darcy stability limit (`<= 0.45`).
    cfl: f64,
    /// Dimensionless time factors `T_v` at which to emit `PROFILE` snapshots.
    snapshot_tvs: Vec<f64>,
    /// Maximum fixed-stress sub-iterations per Darcy step.
    max_fs_iters: usize,
    /// Relative tolerance for fixed-stress pressure convergence.
    fs_tol: f64,
    /// Emit `HISTORY` every `history_every` steps.
    history_every: usize,
}

impl Default for TerzaghiConfig {
    fn default() -> Self {
        Self {
            height: 1.0,
            dx: 1.0 / 24.0,
            load: 1.0e4,
            tv_end: 1.0,
            cfl: 0.35,
            snapshot_tvs: vec![0.05, 0.1, 0.2, 0.4, 0.8, 1.0],
            max_fs_iters: 12,
            fs_tol: 1.0e-6,
            history_every: 20,
        }
    }
}

#[derive(Default)]
struct TerzaghiDone(bool);

#[allow(clippy::too_many_arguments)]
fn run_terzaghi_consolidation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<TerzaghiConfig>,
    domain: Res<Domain>,
    mut pressure_field: ResMut<PorePressureField>,
    mut flux_field: ResMut<FluidFluxField>,
    mut done: ResMut<TerzaghiDone>,
) {
    if done.0 {
        return;
    }
    done.0 = true;

    let bond_store = registry.expect::<BondStore>("terzaghi");
    let pd = registry.expect::<PeriAtom>("terzaghi");
    let mut st = registry.expect_mut::<PeriStateAtom>("terzaghi");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("terzaghi");
    let map = tag_index_map(&atoms);

    let cols = ColumnSlices::from_periodic_column(&atoms, &pd, &domain, 0, cfg.height, cfg.dx);
    let ns = cols.n_slices();

    // Mechanical material properties from the first material in table.
    let mat = &table.materials[0];
    let k_bulk = mat.bulk_modulus;
    let g_shear = mat.shear_modulus;
    let m_constrained = k_bulk + (4.0 / 3.0) * g_shear;
    let alpha = poro_cfg.biot_alpha;
    let s_eps = poro_cfg.storage;
    let s_uni = s_eps + (alpha * alpha) / m_constrained;
    let k0 = poro_cfg.permeability.eval(0.0);
    let c_v = (k0 / poro_cfg.viscosity) / s_uni;
    let p0_analytic = (alpha / (m_constrained * s_uni)) * cfg.load;
    let s0_analytic = (s_eps / (m_constrained * s_uni)) * cfg.load * cfg.height;
    let s_inf_analytic = (cfg.load / m_constrained) * cfg.height;

    // Free mechanical slices: top collar + interior (base collar is clamped u_x = 0).
    let mut free_mask = vec![false; ns];
    for &s_idx in &cols.top_collar {
        free_mask[s_idx] = true;
    }
    for &s_idx in &cols.interior {
        free_mask[s_idx] = true;
    }

    // External overburden force distributed uniformly over the top collar so
    // total axial force / area == +sigma_0 pushing into the column (+x).
    let mut f_ext_slice = vec![0.0; ns];
    let n_top = cols.top_collar.len() as f64;
    let total_load_force = cfg.load * cols.area;
    for &s_idx in &cols.top_collar {
        f_ext_slice[s_idx] = total_load_force / n_top;
    }

    // Assemble the exact discrete `soil_peri_state` LPS axial stiffness matrix once.
    let stiffness = SliceStiffnessSolver::assemble(
        &free_mask,
        &cols,
        &mut atoms,
        &pd,
        &mut st,
        &bond_store,
        &table,
        &state_cfg,
        &domain,
        &map,
    );
    let mut eq_ws = stiffness.make_workspace(ns);

    // Step 0: Undrained instantaneous loading at t = 0+.
    // Solve coupled undrained equilibrium:
    //   F_LPS(u) + F_poro(p) + F_ext = 0,
    //   S_eps * p + alpha * theta = 0  in interior (and base mirror),
    //   p = 0                          in top drained collar.
    let mut u_slice = vec![0.0; ns];
    for &s_idx in &cols.interior {
        for &i in cols.slice_atoms(s_idx) {
            poro.pore_pressure[i] = 0.0;
            poro.fixed_pressure[i] = 0.0;
        }
    }
    cols.apply_single_drained_hydraulic_bcs(&mut poro);

    // Solve undrained state (0+): fixed-stress iterations with zero drainage flux.
    let mut undrained_fs_res = 0.0;
    for _ in 0..cfg.max_fs_iters {
        solve_slice_mechanical_equilibrium(
            &stiffness,
            &mut u_slice,
            &f_ext_slice,
            &free_mask,
            &cols,
            &mut atoms,
            &pd,
            &mut st,
            &poro,
            &bond_store,
            &table,
            &state_cfg,
            &poro_cfg,
            &domain,
            &map,
            false,
            &mut eq_ws,
        );
        let mut max_dp = 0.0f64;
        for &s_idx in &cols.interior {
            let theta_s = cols.slice_theta(s_idx, &st);
            let p_old = cols.slice_pressure(s_idx, &poro);
            let resid = -(s_eps * p_old + alpha * theta_s);
            let dp = resid / s_uni;
            let p_new = p_old + dp;
            for &i in cols.slice_atoms(s_idx) {
                poro.pore_pressure[i] = p_new;
            }
            max_dp = max_dp.max(dp.abs());
        }
        cols.apply_single_drained_hydraulic_bcs(&mut poro);
        undrained_fs_res = max_dp / p0_analytic.max(1.0);
        if undrained_fs_res <= cfg.fs_tol {
            break;
        }
    }
    // Re-equilibrate mechanics at converged undrained pressure and verify exact force residual.
    let cg0_res = solve_slice_mechanical_equilibrium(
        &stiffness,
        &mut u_slice,
        &f_ext_slice,
        &free_mask,
        &cols,
        &mut atoms,
        &pd,
        &mut st,
        &poro,
        &bond_store,
        &table,
        &state_cfg,
        &poro_cfg,
        &domain,
        &map,
        true,
        &mut eq_ws,
    );

    // Measure initial undrained response at t = 0+.
    let top_surface_slice = cols.top_surface_slice;
    let base_surface_slice = cols.base_surface_slice;
    let s0_sim = u_slice[top_surface_slice];
    let mid_interior_slice = cols.interior[cols.interior.len() / 2];
    let p0_sim = cols.slice_pressure(mid_interior_slice, &poro);

    // Compute coupled explicit stability limit and step size.
    let dt_crit_rigid = compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);
    let dt_crit_coupled = dt_crit_rigid * (s_uni / s_eps);
    let t_end = cfg.tv_end * cfg.height * cfg.height / c_v;
    let dt_target = cfg.cfl * dt_crit_coupled;
    let n_steps = (t_end / dt_target).ceil().max(1.0) as usize;
    let dt = t_end / (n_steps as f64);

    println!(
        "CONFIG height={:.6} dx={:.8} delta={:.8} m={:.4} n_slices={} n_interior={} n_atoms={} \
         E={:.6e} nu={:.4} M_c={:.6e} alpha={:.4} S_eps={:.6e} S_uni={:.6e} c_v={:.6e} \
         load={:.6e} p0_analytic={:.6e} p0_sim={:.6e} s0_analytic={:.6e} s0_sim={:.6e} \
         s_inf_analytic={:.6e} dt_crit_rigid={:.6e} dt_crit_coupled={:.6e} dt={:.6e} \
         n_steps={} cg0_res={:.3e} undrained_fs_res={:.3e}",
        cfg.height,
        cfg.dx,
        table.horizon,
        table.horizon / cfg.dx,
        ns,
        cols.interior.len(),
        atoms.nlocal(),
        mat.youngs_mod,
        mat.poisson_ratio,
        m_constrained,
        alpha,
        s_eps,
        s_uni,
        c_v,
        cfg.load,
        p0_analytic,
        p0_sim,
        s0_analytic,
        s0_sim,
        s_inf_analytic,
        dt_crit_rigid,
        dt_crit_coupled,
        dt,
        n_steps,
        cg0_res,
        undrained_fs_res,
    );

    // Sort snapshot T_v targets.
    let mut snapshots = cfg.snapshot_tvs.clone();
    snapshots.sort_by(|a, b| a.total_cmp(b));
    let mut next_snap = 0usize;

    let mut max_cg_res = cg0_res;
    let mut max_fs_res = undrained_fs_res;
    let mut max_transverse_rel = 0.0f64;

    let mut p_prev = vec![0.0; ns];
    let mut theta_prev = vec![0.0; ns];
    let mut flux_div_n = vec![0.0; ns];
    let mut fam_div: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(256);

    // Time-stepping loop for t > 0.
    for step in 1..=n_steps {
        let t = (step as f64) * dt;
        let tv = c_v * t / (cfg.height * cfg.height);

        // 1. Evaluate explicit nonlocal Darcy flux divergence at t^n.
        // Fast representative evaluation per periodic slice; full-lattice
        // `compute_fluid_flux_in_domain` is invoked at history & snapshot steps.
        let need_full = step == 1
            || step % cfg.history_every == 0
            || step == n_steps
            || (next_snap < snapshots.len()
                && tv + 0.5 * c_v * dt / (cfg.height * cfg.height) >= snapshots[next_snap]);
        if need_full {
            compute_fluid_flux_in_domain(
                &atoms, &pd, &mut poro, &bond_store, &table, &state_cfg, &domain, &map,
            );
            for &s_idx in &cols.interior {
                let indices = cols.slice_atoms(s_idx);
                p_prev[s_idx] = cols.slice_pressure(s_idx, &poro);
                theta_prev[s_idx] = cols.slice_theta(s_idx, &st);
                let div_sum: f64 = indices.iter().map(|&i| poro.flux_divergence[i]).sum();
                flux_div_n[s_idx] = div_sum / (indices.len() as f64);
            }
        } else {
            for &s_idx in &cols.interior {
                let rep = cols.representative(s_idx);
                p_prev[s_idx] = poro.pore_pressure[rep];
                theta_prev[s_idx] = st.theta[rep];
                flux_div_n[s_idx] = flux_divergence_on_point(
                    rep, &pd, &poro, &bond_store, &table, &state_cfg, &map, &mut fam_div,
                );
            }
        }

        // 2. Fixed-stress coupled sub-iterations for step n -> n+1.
        let mut step_fs_res = 0.0;
        let mut step_cg_res = 0.0;
        for fs_iter in 0..cfg.max_fs_iters {
            let mut max_dp = 0.0f64;
            for &s_idx in &cols.interior {
                let p_k = cols.slice_pressure(s_idx, &poro);
                let theta_k = cols.slice_theta(s_idx, &st);
                let resid = dt * flux_div_n[s_idx]
                    - s_eps * (p_k - p_prev[s_idx])
                    - alpha * (theta_k - theta_prev[s_idx]);
                let dp = resid / s_uni;
                let p_new = p_k + dp;
                for &i in cols.slice_atoms(s_idx) {
                    poro.pore_pressure[i] = p_new;
                    poro.pressure_rate[i] = (p_new - p_prev[s_idx]) / dt;
                }
                max_dp = max_dp.max(dp.abs());
            }
            cols.apply_single_drained_hydraulic_bcs(&mut poro);

            let check_res = step == 1 || step % cfg.history_every == 0 || step == n_steps;
            let cg_res = solve_slice_mechanical_equilibrium(
                &stiffness,
                &mut u_slice,
                &f_ext_slice,
                &free_mask,
                &cols,
                &mut atoms,
                &pd,
                &mut st,
                &poro,
                &bond_store,
                &table,
                &state_cfg,
                &poro_cfg,
                &domain,
                &map,
                check_res && fs_iter + 1 == cfg.max_fs_iters,
                &mut eq_ws,
            );
            step_cg_res = cg_res;
            step_fs_res = max_dp / p0_analytic.max(1.0);
            if fs_iter > 0 && step_fs_res <= cfg.fs_tol {
                if check_res {
                    step_cg_res = solve_slice_mechanical_equilibrium(
                        &stiffness,
                        &mut u_slice,
                        &f_ext_slice,
                        &free_mask,
                        &cols,
                        &mut atoms,
                        &pd,
                        &mut st,
                        &poro,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &poro_cfg,
                        &domain,
                        &map,
                        true,
                        &mut eq_ws,
                    );
                }
                break;
            }
        }

        max_cg_res = max_cg_res.max(step_cg_res);
        max_fs_res = max_fs_res.max(step_fs_res);

        // Publish coupling-readable resources at history/snapshot/final steps.
        if need_full {
            compute_fluid_flux_in_domain(
                &atoms, &pd, &mut poro, &bond_store, &table, &state_cfg, &domain, &map,
            );
            publish_poro_coupling_fields(&atoms, &pd, &poro, &mut pressure_field, &mut flux_field);
        }

        if step == 1 || step % cfg.history_every == 0 || step == n_steps {
            let s_top = u_slice[top_surface_slice];
            let p_base = cols.slice_pressure(base_surface_slice, &poro);
            let p_mean_int: f64 = cols
                .interior
                .iter()
                .map(|&s_idx| cols.slice_pressure(s_idx, &poro))
                .sum::<f64>()
                / (cols.interior.len() as f64);
            let q_top = flux_field.flux[cols.representative(top_surface_slice)][0];
            let u_deg_p = 1.0 - p_mean_int / p0_analytic;
            let u_deg_s = (s_top - s0_sim) / (s_inf_analytic - s0_analytic);
            println!(
                "HISTORY step={step} t={t:.8e} tv={tv:.8} s_top={s_top:.8e} \
                 p_base={p_base:.8e} p_mean={p_mean_int:.8e} U_p={u_deg_p:.8} \
                 U_s={u_deg_s:.8} q_top={q_top:.8e} fs_res={step_fs_res:.3e} cg_res={step_cg_res:.3e}"
            );
        }

        while next_snap < snapshots.len()
            && tv + 0.5 * c_v * dt / (cfg.height * cfg.height) >= snapshots[next_snap]
        {
            let target_tv = snapshots[next_snap];
            for &s_idx in &cols.interior {
                let x = cols.coords()[s_idx];
                let p_s = cols.slice_pressure(s_idx, &poro);
                let qx_s = poro.fluid_flux[cols.representative(s_idx)][0];
                let th_s = cols.slice_theta(s_idx, &st);
                let ux_s = u_slice[s_idx];
                // Check transverse uniformity across the slice
                let mut p_min = f64::INFINITY;
                let mut p_max = f64::NEG_INFINITY;
                for &i in cols.slice_atoms(s_idx) {
                    p_min = p_min.min(poro.pore_pressure[i]);
                    p_max = p_max.max(poro.pore_pressure[i]);
                }
                max_transverse_rel = max_transverse_rel.max((p_max - p_min) / p0_analytic.max(1.0));
                println!(
                    "PROFILE tv_target={target_tv:.6} tv={tv:.8} x={x:.8} p={p_s:.8e} \
                     p_norm={:.8} ux={ux_s:.8e} theta={th_s:.8e} qx={qx_s:.8e}",
                    p_s / p0_analytic,
                );
            }
            next_snap += 1;
        }
    }

    println!(
        "SUMMARY max_fs_res={max_fs_res:.3e} max_cg_res={max_cg_res:.3e} \
         max_transverse_rel={max_transverse_rel:.3e} p_field_len={} q_field_len={} \
         q_max_final={:.6e}",
        pressure_field.len(),
        flux_field.len(),
        flux_field.max_flux_magnitude(),
    );
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStateDataPlugin)
        .add_plugins(PeriPoroDataPlugin);

    Config::load::<TerzaghiConfig>(&mut app, "terzaghi");
    app.add_resource(TerzaghiDone::default());

    app.add_update_system(
        run_terzaghi_consolidation
            .after("peri_poro_build_norm")
            .label("terzaghi_solve"),
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
}
