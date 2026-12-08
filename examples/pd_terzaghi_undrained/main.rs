//! 1D coupled poroelastic Terzaghi consolidation in the incompressible-fluid
//! and high-beta regime (`S_eps -> 0`, `beta = alpha^2 / (S_eps * M) >= 1`).
//!
//! Validates `soil_peri_poro`'s fixed-stress implicit backward-Euler solver
//! ([`soil_peri_poro::fixed_stress_implicit_iteration`]) and undrained-split
//! coupling ([`soil_peri_poro::PoroCouplingScheme::UndrainedExplicit`]) against the
//! classical Terzaghi/Biot Fourier-series reference in
//! `examples/pd_terzaghi_consolidation/reference.py`.
//!
//! Uses `soil_peri_poro`'s shared [`ColumnSlices`], [`OedometerDrainage`],
//! [`enforce_oedometer_kinematics`], [`enforce_oedometer_hydraulic_bcs`],
//! [`sync_oedometer_theta`], and [`equilibrate_oedometer_quickmin`] helpers.

#![allow(clippy::unnecessary_cast)]

use std::f64::consts::PI;

use soil_peri_core::prelude::*;
use soil_peri_poro::{
    enforce_oedometer_hydraulic_bcs, enforce_oedometer_kinematics, equilibrate_oedometer_quickmin,
    sync_oedometer_theta, ColumnSlices, OedometerDrainage, OedometerEquilibrationConfig,
    OedometerQuickMinWorkspace,
};
use serde::Deserialize;

/// Time-stepping driver mode.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
enum SolverMode {
    /// Quasi-static iterative fixed-stress backward-Euler + QuickMin mechanics.
    #[default]
    FixedStressImplicit,
    /// Quasi-static explicit drained split + QuickMin mechanics (demonstrates
    /// the Kim et al. 2011 `beta = alpha^2 / (S_eps * M) < 1` stability ceiling).
    QuasiStaticDrained,
    /// Explicit Velocity-Verlet + `PeriPoroPlugin` with axial viscous damping.
    Dynamic,
}

/// The `[terzaghi]` configuration section.
#[derive(Deserialize, Clone, Debug)]
struct TerzaghiConfig {
    /// Physical column height `H` [m].
    height: f64,
    /// Applied compressive vertical surcharge `q` [Pa] (positive downward).
    load: f64,
    /// Drainage condition (`"single"` or `"double"`).
    #[serde(default)]
    drainage: OedometerDrainage,
    /// Driver mode (`"fixed_stress_implicit"`, `"quasi_static_drained"`, or `"dynamic"`).
    #[serde(default)]
    solver_mode: SolverMode,
    /// Dimensionless viscous damping ratio `zeta` for `dynamic` mode.
    #[serde(default = "default_damping_ratio")]
    damping_ratio: f64,
    /// Relative pressure-change tolerance for outer fixed-stress iterations.
    #[serde(default = "default_fs_tol")]
    fs_tol: f64,
    /// Maximum outer fixed-stress iterations per consolidation step.
    #[serde(default = "default_fs_max_iters")]
    fs_max_iters: usize,
    /// Relative mechanical equilibrium tolerance for QuickMin relaxation.
    #[serde(default = "default_qm_tol")]
    qm_tol: f64,
    /// Maximum QuickMin iterations per mechanical solve.
    #[serde(default = "default_qm_max_iters")]
    qm_max_iters: usize,
    /// Number of consolidation time steps in `fixed_stress_implicit` mode
    /// (in `dynamic` mode, `[run] steps` is used directly).
    #[serde(default = "default_consolidation_steps")]
    consolidation_steps: usize,
    /// Dimensionless Terzaghi time factors `T_v` at which to emit snapshots.
    #[serde(default = "default_snapshot_tvs")]
    snapshot_tvs: Vec<f64>,
}

fn default_damping_ratio() -> f64 {
    1.0
}
fn default_fs_tol() -> f64 {
    1.0e-6
}
fn default_fs_max_iters() -> usize {
    40
}
fn default_qm_tol() -> f64 {
    1.0e-6
}
fn default_qm_max_iters() -> usize {
    2000
}
fn default_consolidation_steps() -> usize {
    300
}
fn default_snapshot_tvs() -> Vec<f64> {
    vec![0.05, 0.197, 0.5, 1.0, 1.5]
}

impl Default for TerzaghiConfig {
    fn default() -> Self {
        Self {
            height: 1.0,
            load: 1.0e4,
            drainage: OedometerDrainage::Single,
            solver_mode: SolverMode::FixedStressImplicit,
            damping_ratio: default_damping_ratio(),
            fs_tol: default_fs_tol(),
            fs_max_iters: default_fs_max_iters(),
            qm_tol: default_qm_tol(),
            qm_max_iters: default_qm_max_iters(),
            consolidation_steps: default_consolidation_steps(),
            snapshot_tvs: default_snapshot_tvs(),
        }
    }
}

/// Runtime state of the consolidation column.
#[derive(Default)]
struct ColumnState {
    initialized: bool,
    prev_theta_seeded: bool,
    dx: f64,
    cols: ColumnSlices,
    m_constrained: f64,
    s_uni: f64,
    c_v: f64,
    h_d: f64,
    p0: f64,
    s_undrained: f64,
    s_final: f64,
    c_p: f64,
    damping_rate: f64,
    time: f64,
    next_snapshot: usize,
    done_printed: bool,
    diverged: bool,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(VelocityVerletPlugin::new())
        .add_plugins(PeriStatePlugin)
        .add_plugins(PeriPoroPlugin);

    let _cfg = Config::load::<TerzaghiConfig>(&mut app, "terzaghi");
    app.add_resource(ColumnState::default());

    app.add_setup_system(sync_timestep, ScheduleSetupSet::PostSetup);

    app.add_update_system(
        init_and_enforce_kinematics
            .before("peri_state_dilatation")
            .label("terzaghi_kinematics"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        sync_state_theta
            .after("peri_state_dilatation")
            .before("peri_poro_mobility")
            .label("terzaghi_sync_theta"),
        ParticleSimScheduleSet::PreForce,
    );

    app.add_update_system(
        apply_load_and_damping
            .after("peri_state_force")
            .after("peri_poro_force")
            .label("terzaghi_load_damp"),
        ParticleSimScheduleSet::Force,
    );

    app.add_update_system(
        post_darcy_hydraulic_bcs
            .after("peri_poro_darcy")
            .label("terzaghi_post_darcy"),
        ParticleSimScheduleSet::PostForce,
    );

    app.add_update_system(
        drive_or_record,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn sync_timestep(
    mut atoms: ResMut<Atom>,
    run_config: Res<RunConfig>,
    cfg: Res<TerzaghiConfig>,
    mut poro_cfg: ResMut<PoroConfig>,
) {
    let stage = run_config.current_stage(0);
    if stage.dt > 0.0 {
        atoms.dt = stage.dt;
    }
    if cfg.solver_mode != SolverMode::Dynamic {
        poro_cfg.update_pressure = false;
    }
}

fn family_ready(registry: &AtomDataRegistry, nlocal: usize) -> bool {
    let bond_store = registry.expect::<BondStore>("family_ready");
    bond_store.bonds.len() >= nlocal && bond_store.bonds.iter().take(nlocal).any(|b| !b.is_empty())
}

#[allow(clippy::too_many_arguments)]
fn init_and_enforce_kinematics(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<TerzaghiConfig>,
    mut col: ResMut<ColumnState>,
    comm: Res<CommResource>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !family_ready(&registry, nlocal) {
        return;
    }

    let pd = registry.expect::<PeriAtom>("init_and_enforce_kinematics");

    if !col.initialized {
        assert_eq!(
            comm.size(),
            1,
            "pd_terzaghi_undrained is single-process only"
        );
        let dx = cell_spacing(pd.volume[0]);
        let cols = ColumnSlices::from_centerline_column(nlocal, &pd, 2, cfg.height, dx);
        let mat = &table.materials[0];
        let m_constrained = mat.bulk_modulus + (4.0 / 3.0) * mat.shear_modulus;
        let alpha = poro_cfg.biot_alpha;
        let s_eps = poro_cfg.storage;
        let s_uni = s_eps + (alpha * alpha) / m_constrained;
        let k0 = poro_cfg.permeability.eval(0.0);
        let c_v = (k0 / poro_cfg.viscosity) / s_uni;
        let h_d = match cfg.drainage {
            OedometerDrainage::Single => cfg.height,
            OedometerDrainage::Double => 0.5 * cfg.height,
        };
        let p0 = (alpha / (s_uni * m_constrained)) * cfg.load;
        let s_final = cfg.load * cfg.height / m_constrained;
        let s_undrained = (s_eps / s_uni) * s_final;
        let c_p = (m_constrained / mat.density).sqrt();
        let omega_1 = PI * c_p / (2.0 * h_d);
        let damping_rate = 2.0 * cfg.damping_ratio * omega_1;

        col.dx = dx;
        col.cols = cols;
        col.m_constrained = m_constrained;
        col.s_uni = s_uni;
        col.c_v = c_v;
        col.h_d = h_d;
        col.p0 = p0;
        col.s_undrained = s_undrained;
        col.s_final = s_final;
        col.c_p = c_p;
        col.damping_rate = damping_rate;

        // Initialize undrained mechanical displacement u_z(z, 0^+).
        let eps_u = -(s_undrained / cfg.height);
        let n_slices = col.cols.n_slices();
        match cfg.drainage {
            OedometerDrainage::Single => {
                for s in 0..n_slices {
                    let z0 = col.cols.coords()[s];
                    let uz = -eps_u * (cfg.height - z0);
                    for &i in col.cols.slice_atoms(s) {
                        atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                        atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                        atoms.vel[i] = [0.0; 3];
                    }
                }
            }
            OedometerDrainage::Double => {
                let z_mid = 0.5 * cfg.height;
                for s in 0..n_slices {
                    let z0 = col.cols.coords()[s];
                    let uz = eps_u * (z0 - z_mid);
                    for &i in col.cols.slice_atoms(s) {
                        atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                        atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                        atoms.vel[i] = [0.0; 3];
                    }
                }
            }
        }
        enforce_oedometer_kinematics(&mut atoms, &pd, &col.cols, cfg.drainage);

        // Enforce exact 1-D lateral invariance on weighted_volume.
        let iz_top = col.cols.top_surface_slice;
        let iz_base = col.cols.base_surface_slice;
        {
            let mut st = registry.expect_mut::<PeriStateAtom>("init_and_enforce_kinematics");
            let m_bulk = st.weighted_volume[col.cols.representative(iz_top)];
            for s in 0..n_slices {
                let m_plane = match cfg.drainage {
                    OedometerDrainage::Single => {
                        if s >= iz_top {
                            m_bulk
                        } else {
                            st.weighted_volume[col.cols.representative(s)]
                        }
                    }
                    OedometerDrainage::Double => {
                        if s >= iz_top && s <= iz_base {
                            m_bulk
                        } else {
                            st.weighted_volume[col.cols.representative(s)]
                        }
                    }
                };
                for &i in col.cols.slice_atoms(s) {
                    st.weighted_volume[i] = m_plane;
                }
            }
        }

        // Initialize hydraulic state and Dirichlet masks.
        {
            let mut poro = registry.expect_mut::<PeriPoroAtom>("init_and_enforce_kinematics");
            for s in 0..n_slices {
                let is_top_drained = s <= iz_top;
                let is_bot_collar = s > iz_base;
                let is_bot_drained = cfg.drainage == OedometerDrainage::Double && s >= iz_base;
                let fixed = is_top_drained || is_bot_collar || is_bot_drained;
                let p_init = if is_top_drained || is_bot_drained {
                    0.0
                } else {
                    p0
                };
                let center = col.cols.representative(s);
                for &i in col.cols.slice_atoms(s) {
                    poro.pore_pressure[i] = p_init;
                    poro.prev_pressure[i] = p_init;
                    let is_lateral =
                        cfg.solver_mode == SolverMode::FixedStressImplicit && i != center;
                    poro.fixed_pressure[i] = if fixed || is_lateral { 1.0 } else { 0.0 };
                }
            }
            enforce_oedometer_hydraulic_bcs(&mut poro, &col.cols, cfg.drainage);
            for i in 0..nlocal {
                poro.prev_pressure[i] = poro.pore_pressure[i];
            }
        }

        let bond_store = registry.expect::<BondStore>("init_and_enforce_kinematics");
        let poro = registry.expect::<PeriPoroAtom>("init_and_enforce_kinematics");
        let map = tag_index_map(&atoms);
        let dt_darcy_crit = compute_stable_dt_for_config(
            &atoms,
            &pd,
            &poro,
            &bond_store,
            &table,
            &state_cfg,
            &poro_cfg,
            &map,
        );

        let nz_phys = iz_base - iz_top;
        let beta = if s_eps > 0.0 {
            (alpha * alpha) / (s_eps * m_constrained)
        } else {
            f64::INFINITY
        };
        let drainage_str = match cfg.drainage {
            OedometerDrainage::Single => "single",
            OedometerDrainage::Double => "double",
        };
        println!(
            "CONFIG drainage={drainage_str} mode={:?} scheme={:?} H={:.17e} H_d={:.17e} nz={nz_phys} nplanes={} npoints={nlocal} dx={dx:.17e} delta={:.17e} m_ratio={:.6}",
            cfg.solver_mode,
            poro_cfg.coupling_scheme,
            cfg.height,
            col.h_d,
            n_slices,
            table.horizon,
            table.horizon / dx
        );
        println!(
            "MATERIAL E={:.17e} nu={:.17e} K={:.17e} mu={:.17e} M={:.17e} rho={:.17e} c_p={c_p:.17e}",
            mat.youngs_mod,
            mat.poisson_ratio,
            mat.bulk_modulus,
            mat.shear_modulus,
            m_constrained,
            mat.density
        );
        println!(
            "PORO alpha={alpha:.17e} S_eps={s_eps:.17e} S_uni={s_uni:.17e} beta={beta:.17e} k0={k0:.17e} visc={:.17e} c_v={c_v:.17e} norm={:?}",
            poro_cfg.viscosity,
            poro_cfg.mobility_normalization
        );
        println!(
            "LOAD q={:.17e} p0={p0:.17e} s_undrained={s_undrained:.17e} s_final={s_final:.17e}",
            cfg.load
        );
        println!(
            "STABILITY dt={:.17e} dt_darcy_crit={dt_darcy_crit:.17e} t_cons={:.17e}",
            atoms.dt,
            col.h_d * col.h_d / c_v
        );

        col.initialized = true;
    } else if cfg.solver_mode == SolverMode::Dynamic {
        enforce_oedometer_kinematics(&mut atoms, &pd, &col.cols, cfg.drainage);
    }
}

fn sync_state_theta(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<TerzaghiConfig>,
    mut col: ResMut<ColumnState>,
) {
    if !col.initialized {
        return;
    }
    let mut st = registry.expect_mut::<PeriStateAtom>("sync_state_theta");
    sync_oedometer_theta(&mut st, &col.cols, cfg.drainage);

    if !col.prev_theta_seeded {
        let nlocal = atoms.nlocal() as usize;
        let mut poro = registry.expect_mut::<PeriPoroAtom>("sync_state_theta");
        for i in 0..nlocal {
            poro.prev_theta[i] = st.theta[i];
        }
        col.prev_theta_seeded = true;
    }
}

fn apply_load_and_damping(
    mut atoms: ResMut<Atom>,
    cfg: Res<TerzaghiConfig>,
    col: Res<ColumnState>,
) {
    if !col.initialized || cfg.solver_mode != SolverMode::Dynamic {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        atoms.force[i][0] = 0.0;
        atoms.force[i][1] = 0.0;
    }

    let f_top = cfg.load * col.dx * col.dx;
    for &i in col.cols.slice_atoms(0) {
        atoms.force[i][2] += f_top as Real;
    }

    let iz_top = col.cols.top_surface_slice;
    let iz_base = col.cols.base_surface_slice;
    let n_slices = col.cols.n_slices();

    match cfg.drainage {
        OedometerDrainage::Single => {
            if col.damping_rate > 0.0 {
                for s in 0..iz_base {
                    for &i in col.cols.slice_atoms(s) {
                        let f_damp = col.damping_rate
                            * (atoms.mass[i] as f64)
                            * (atoms.vel[i][2] as f64);
                        atoms.force[i][2] -= f_damp as Real;
                    }
                }
            }
            for s in iz_base..n_slices {
                for &i in col.cols.slice_atoms(s) {
                    atoms.force[i][2] = 0.0;
                }
            }
        }
        OedometerDrainage::Double => {
            let last = n_slices - 1;
            for &i in col.cols.slice_atoms(last) {
                atoms.force[i][2] -= f_top as Real;
            }
            let iz_mid = (iz_top + iz_base) / 2;
            if col.damping_rate > 0.0 {
                for s in 0..n_slices {
                    if s == iz_mid {
                        continue;
                    }
                    for &i in col.cols.slice_atoms(s) {
                        let f_damp = col.damping_rate
                            * (atoms.mass[i] as f64)
                            * (atoms.vel[i][2] as f64);
                        atoms.force[i][2] -= f_damp as Real;
                    }
                }
            }
            for &i in col.cols.slice_atoms(iz_mid) {
                atoms.force[i][2] = 0.0;
            }
        }
    }
}

fn post_darcy_hydraulic_bcs(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<TerzaghiConfig>,
    col: Res<ColumnState>,
) {
    if !col.initialized || cfg.solver_mode != SolverMode::Dynamic {
        return;
    }
    let mut poro = registry.expect_mut::<PeriPoroAtom>("post_darcy_hydraulic_bcs");
    enforce_oedometer_hydraulic_bcs(&mut poro, &col.cols, cfg.drainage);
    if poro_cfg.coupling_scheme == PoroCouplingScheme::UndrainedExplicit {
        let nlocal = atoms.nlocal() as usize;
        for i in 0..nlocal {
            poro.prev_pressure[i] = poro.pore_pressure[i];
        }
    }
}

fn emit_snapshot(
    atoms: &Atom,
    pd: &PeriAtom,
    poro: &PeriPoroAtom,
    col: &ColumnState,
    cfg: &TerzaghiConfig,
    tv_target: f64,
    resid_rel: f64,
) {
    let tv_actual = col.c_v * col.time / (col.h_d * col.h_d);
    let iz_top = col.cols.top_surface_slice;
    let iz_base = col.cols.base_surface_slice;
    let nz_phys = iz_base - iz_top;

    // Trapezoidal integral of p(z)/p0 over z in [0, H].
    let mut p_int = 0.0f64;
    let mut p_max = 0.0f64;
    for iz in iz_top..=iz_base {
        let p_c = poro.pore_pressure[col.cols.representative(iz)];
        p_max = p_max.max(p_c.abs());
        let w = if iz == iz_top || iz == iz_base {
            0.5
        } else {
            1.0
        };
        p_int += w * p_c * col.dx;
    }
    let u_p = 1.0 - p_int / (col.p0 * cfg.height);

    // Settlement s(t) = u_z(z=0) - u_z(z=H).
    let c_top = col.cols.representative(iz_top);
    let c_base = col.cols.representative(iz_base);
    let uz_top = atoms.pos[c_top][2] as f64 - pd.ref_pos[c_top][2];
    let uz_base = atoms.pos[c_base][2] as f64 - pd.ref_pos[c_base][2];
    let settlement = uz_top - uz_base;
    let denom = col.s_final - col.s_undrained;
    let u_s = if denom.abs() > 0.0 {
        (settlement - col.s_undrained) / denom
    } else {
        0.0
    };

    println!(
        "SNAPSHOT Tv_target={tv_target:.6} Tv={tv_actual:.8} t={:.12e} U_p={u_p:.10e} U_s={u_s:.10e} settlement={settlement:.12e} p_max={p_max:.12e} resid_rel={resid_rel:.6e}",
        col.time
    );
    for k in 0..=nz_phys {
        let iz = iz_top + k;
        let c = col.cols.representative(iz);
        let p_c = poro.pore_pressure[c];
        let uz_c = atoms.pos[c][2] as f64 - pd.ref_pos[c][2];
        println!(
            "PROFILE Tv_target={tv_target:.6} k={k} z={:.12e} p_ratio={:.12e} uz={:.12e}",
            col.cols.coords()[iz],
            p_c / col.p0,
            uz_c
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn drive_or_record(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    cfg: Res<TerzaghiConfig>,
    run_config: Res<RunConfig>,
    run_state: Res<RunState>,
    mut col: ResMut<ColumnState>,
) {
    if !col.initialized || col.done_printed {
        return;
    }

    let qm_cfg = OedometerEquilibrationConfig {
        load: cfg.load,
        dx: col.dx,
        c_p: col.c_p,
        drainage: cfg.drainage,
        tol: cfg.qm_tol,
        max_iters: cfg.qm_max_iters,
    };

    match cfg.solver_mode {
        SolverMode::FixedStressImplicit => {
            let nlocal = atoms.nlocal() as usize;
            let map = tag_index_map(&atoms);
            let mut fs_cfg = *poro_cfg;
            fs_cfg.coupling_scheme = PoroCouplingScheme::FixedStressImplicit;
            fs_cfg.update_pressure = true;
            let mut qm_ws = OedometerQuickMinWorkspace::new(col.cols.n_slices());

            // Equilibrate initial undrained state at t = 0^+.
            let (_qm0, _res0) = equilibrate_oedometer_quickmin(
                &mut atoms, &registry, &table, &state_cfg, &fs_cfg, &col.cols, &qm_cfg, &map,
                &mut qm_ws,
            );
            let mut p_n = vec![0.0f64; nlocal];
            let mut theta_n = vec![0.0f64; nlocal];
            {
                let poro = registry.expect::<PeriPoroAtom>("fs_init");
                let st = registry.expect::<PeriStateAtom>("fs_init");
                p_n.copy_from_slice(&poro.pore_pressure[..nlocal]);
                theta_n.copy_from_slice(&st.theta[..nlocal]);
            }

            let total_steps = cfg.consolidation_steps;
            let dt_flow = atoms.dt;
            let mut total_fs_iters = 0usize;
            let mut total_pcg_iters = 0usize;

            for _step in 0..total_steps {
                let mut resid_rel = 0.0f64;
                for k in 0..cfg.fs_max_iters {
                    total_fs_iters += 1;
                    {
                        let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_loop");
                        enforce_oedometer_hydraulic_bcs(&mut poro, &col.cols, cfg.drainage);
                    }
                    let (pcg_iters, max_dp) = fixed_stress_implicit_iteration(
                        &mut atoms,
                        &registry,
                        &table,
                        &state_cfg,
                        &fs_cfg,
                        &map,
                        dt_flow,
                        &p_n,
                        &theta_n,
                        |_atoms_mut| {
                            let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_sync_1d");
                            enforce_oedometer_hydraulic_bcs(&mut poro, &col.cols, cfg.drainage);
                        },
                        |v| v,
                    );
                    total_pcg_iters += pcg_iters;
                    {
                        let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_loop");
                        enforce_oedometer_hydraulic_bcs(&mut poro, &col.cols, cfg.drainage);
                    }
                    let (_qm_iters, qm_res) = equilibrate_oedometer_quickmin(
                        &mut atoms, &registry, &table, &state_cfg, &fs_cfg, &col.cols, &qm_cfg,
                        &map, &mut qm_ws,
                    );
                    resid_rel = qm_res;
                    if k >= 1 && max_dp <= cfg.fs_tol * col.p0 {
                        break;
                    }
                }

                // Commit converged time level t^{n+1}.
                {
                    let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_commit");
                    let st = registry.expect::<PeriStateAtom>("fs_commit");
                    p_n[..nlocal].copy_from_slice(&poro.pore_pressure[..nlocal]);
                    theta_n[..nlocal].copy_from_slice(&st.theta[..nlocal]);
                    poro.prev_pressure[..nlocal].copy_from_slice(&p_n[..nlocal]);
                    poro.prev_theta[..nlocal].copy_from_slice(&theta_n[..nlocal]);
                }

                col.time += dt_flow;
                let tv_now = col.c_v * col.time / (col.h_d * col.h_d);
                while col.next_snapshot < cfg.snapshot_tvs.len()
                    && tv_now + 1.0e-12 >= cfg.snapshot_tvs[col.next_snapshot]
                {
                    let tv_target = cfg.snapshot_tvs[col.next_snapshot];
                    let pd = registry.expect::<PeriAtom>("fs_snap");
                    let poro = registry.expect::<PeriPoroAtom>("fs_snap");
                    emit_snapshot(&atoms, &pd, &poro, &col, &cfg, tv_target, resid_rel);
                    col.next_snapshot += 1;
                }
            }

            println!(
                "SOLVER_STATS steps={total_steps} total_fs_iters={total_fs_iters} total_pcg_iters={total_pcg_iters} avg_fs_iters={:.2} avg_pcg_iters={:.2}",
                total_fs_iters as f64 / total_steps.max(1) as f64,
                total_pcg_iters as f64 / total_fs_iters.max(1) as f64
            );
            println!("TERZAGHI_DONE diverged=false");
            col.done_printed = true;
        }
        SolverMode::QuasiStaticDrained => {
            let nlocal = atoms.nlocal() as usize;
            let map = tag_index_map(&atoms);
            let mut dr_cfg = *poro_cfg;
            dr_cfg.coupling_scheme = PoroCouplingScheme::DrainedExplicit;
            dr_cfg.update_pressure = true;
            let mut qm_ws = OedometerQuickMinWorkspace::new(col.cols.n_slices());

            let (_qm0, _res0) = equilibrate_oedometer_quickmin(
                &mut atoms, &registry, &table, &state_cfg, &dr_cfg, &col.cols, &qm_cfg, &map,
                &mut qm_ws,
            );
            {
                let st = registry.expect::<PeriStateAtom>("qsd_init");
                let mut poro = registry.expect_mut::<PeriPoroAtom>("qsd_init");
                for i in 0..nlocal {
                    poro.prev_theta[i] = st.theta[i];
                    poro.prev_pressure[i] = poro.pore_pressure[i];
                }
            }

            let dt_flow = atoms.dt;
            for step in 0..cfg.consolidation_steps {
                {
                    let bond_store = registry.expect::<BondStore>("qsd_step");
                    let pd = registry.expect::<PeriAtom>("qsd_step");
                    let st = registry.expect::<PeriStateAtom>("qsd_step");
                    let mut poro = registry.expect_mut::<PeriPoroAtom>("qsd_step");
                    step_darcy_pressure(
                        &atoms,
                        &pd,
                        &st,
                        &mut poro,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &dr_cfg,
                        &map,
                        dt_flow,
                    );
                    enforce_oedometer_hydraulic_bcs(&mut poro, &col.cols, cfg.drainage);
                }
                let (_qm_iters, _qm_res) = equilibrate_oedometer_quickmin(
                    &mut atoms, &registry, &table, &state_cfg, &dr_cfg, &col.cols, &qm_cfg, &map,
                    &mut qm_ws,
                );
                let max_abs_p = {
                    let poro = registry.expect::<PeriPoroAtom>("qsd_check");
                    poro.pore_pressure[..nlocal]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f64, f64::max)
                };
                if !max_abs_p.is_finite() || max_abs_p > 100.0 * col.p0 {
                    col.diverged = true;
                    println!(
                        "DIVERGED step={} t={:.12e} max_abs_p={max_abs_p:.6e}",
                        step + 1,
                        (step + 1) as f64 * dt_flow
                    );
                    println!("TERZAGHI_DONE diverged=true");
                    col.done_printed = true;
                    return;
                }
            }
            println!("TERZAGHI_DONE diverged=false");
            col.done_printed = true;
        }
        SolverMode::Dynamic => {
            col.time += atoms.dt;
            let poro = registry.expect::<PeriPoroAtom>("dyn_check");
            let pd = registry.expect::<PeriAtom>("dyn_check");
            let nlocal = atoms.nlocal() as usize;
            let max_abs_p = poro.pore_pressure[..nlocal]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f64, f64::max);
            if !max_abs_p.is_finite() || max_abs_p > 100.0 * col.p0 {
                col.diverged = true;
                println!(
                    "DIVERGED step={} t={:.12e} max_abs_p={max_abs_p:.6e}",
                    run_state.total_cycle, col.time
                );
                println!("TERZAGHI_DONE diverged=true");
                col.done_printed = true;
                return;
            }

            let tv_now = col.c_v * col.time / (col.h_d * col.h_d);
            let f_top = cfg.load * col.dx * col.dx;
            let max_f = (0..col.cols.base_surface_slice)
                .map(|s| (atoms.force[col.cols.representative(s)][2] as f64).abs())
                .fold(0.0f64, f64::max);
            let resid_rel = max_f / f_top;

            while col.next_snapshot < cfg.snapshot_tvs.len()
                && tv_now + 1.0e-12 >= cfg.snapshot_tvs[col.next_snapshot]
            {
                let tv_target = cfg.snapshot_tvs[col.next_snapshot];
                emit_snapshot(&atoms, &pd, &poro, &col, &cfg, tv_target, resid_rel);
                col.next_snapshot += 1;
            }

            let total_steps = run_config.current_stage(0).steps as usize;
            if run_state.total_cycle + 1 >= total_steps {
                println!("TERZAGHI_DONE diverged=false");
                col.done_printed = true;
            }
        }
    }
}
