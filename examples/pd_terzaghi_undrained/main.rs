//! 1D coupled poroelastic Terzaghi consolidation in the incompressible-fluid
//! and high-beta regime (`S_eps -> 0`, `beta = alpha^2 / (S_eps * M) >= 1`).
//!
//! Validates `peri_poro`'s fixed-stress implicit backward-Euler solver
//! ([`peri_poro::fixed_stress_implicit_iteration`]) and undrained-split
//! coupling ([`peri_poro::PoroCouplingScheme::UndrainedExplicit`]) against the
//! classical Terzaghi/Biot Fourier-series reference in
//! `examples/pd_terzaghi_consolidation/reference.py`.
//!
//! Supports two driver modes via `[terzaghi] solver_mode`:
//! - `"fixed_stress_implicit"` (default): quasi-static iterative fixed-stress
//!   backward-Euler (Kim, Tchelepi & Juanes 2011) coupled to QuickMin
//!   mechanical equilibration of `peri_state` + `peri_poro` Biot effective
//!   stress. Unconditionally stable for all `beta >= 0`, including the exact
//!   incompressible-fluid Terzaghi limit `S_eps = 0` (`beta = infinity`).
//! - `"dynamic"`: full `PeriStatePlugin` + `PeriPoroPlugin` +
//!   `VelocityVerletPlugin` with critical axial viscous damping, used to
//!   contrast `drained_explicit` (unstable for `beta >= 1`) against
//!   `undrained_explicit` (stable for finite `beta > 1`).

#![allow(clippy::unnecessary_cast)]

use std::f64::consts::PI;

use peri_core::prelude::*;
use serde::Deserialize;

/// Drainage boundary condition at the base `z = H`.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
enum DrainageMode {
    /// Top drained (`z = 0`), impermeable base (`z = H`), `H_d = H`.
    #[default]
    Single,
    /// Both top (`z = 0`) and base (`z = H`) drained, `H_d = H / 2`.
    Double,
}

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
    drainage: DrainageMode,
    /// Driver mode (`"fixed_stress_implicit"` or `"dynamic"`).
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
            drainage: DrainageMode::Single,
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

/// One horizontal `z`-plane of the 3-D lattice.
struct ZPlane {
    z0: f64,
    center: usize,
    atoms: Vec<usize>,
}

/// Runtime state of the consolidation column.
#[derive(Default)]
struct ColumnState {
    initialized: bool,
    prev_theta_seeded: bool,
    dx: f64,
    planes: Vec<ZPlane>,
    iz_top: usize,
    iz_base: usize,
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

    // PreForce: initialize column once families exist; enforce 1-D kinematics in dynamic mode.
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

    // Force: apply surcharge and damping in dynamic mode.
    app.add_update_system(
        apply_load_and_damping
            .after("peri_state_force")
            .after("peri_poro_force")
            .label("terzaghi_load_damp"),
        ParticleSimScheduleSet::Force,
    );

    // PostForce: enforce hydraulic BCs after explicit/undrained Darcy step in dynamic mode.
    app.add_update_system(
        post_darcy_hydraulic_bcs
            .after("peri_poro_darcy")
            .label("terzaghi_post_darcy"),
        ParticleSimScheduleSet::PostForce,
    );

    // PostFinalIntegration: run quasi-static fixed-stress consolidation loop (on step 1
    // in fixed_stress_implicit mode) or record dynamic snapshots.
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
    // In fixed_stress_implicit mode, the driver executes the full quasi-static
    // consolidation loop in PostFinalIntegration on step 0, so disable automatic
    // per-step plugin pressure updates during the 1-step bootstrap.
    if cfg.solver_mode != SolverMode::Dynamic {
        poro_cfg.update_pressure = false;
    }
}

fn family_ready(registry: &AtomDataRegistry, nlocal: usize) -> bool {
    let bond_store = registry.expect::<BondStore>("family_ready");
    bond_store.bonds.len() >= nlocal && bond_store.bonds.iter().take(nlocal).any(|b| !b.is_empty())
}

fn build_planes(nlocal: usize, pd: &PeriAtom, dx: f64, height: f64) -> (Vec<ZPlane>, usize, usize) {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for i in 0..nlocal {
        x_min = x_min.min(pd.ref_pos[i][0]);
        x_max = x_max.max(pd.ref_pos[i][0]);
        y_min = y_min.min(pd.ref_pos[i][1]);
        y_max = y_max.max(pd.ref_pos[i][1]);
    }
    let xc = 0.5 * (x_min + x_max);
    let yc = 0.5 * (y_min + y_max);

    let mut by_iz: std::collections::BTreeMap<i64, Vec<usize>> = std::collections::BTreeMap::new();
    for i in 0..nlocal {
        let iz = (pd.ref_pos[i][2] / dx).round() as i64;
        by_iz.entry(iz).or_default().push(i);
    }

    let mut planes = Vec::with_capacity(by_iz.len());
    for (_iz, atoms_in_plane) in by_iz {
        let z0 = pd.ref_pos[atoms_in_plane[0]][2];
        let center = *atoms_in_plane
            .iter()
            .min_by(|&&a, &&b| {
                let da = (pd.ref_pos[a][0] - xc).powi(2) + (pd.ref_pos[a][1] - yc).powi(2);
                let db = (pd.ref_pos[b][0] - xc).powi(2) + (pd.ref_pos[b][1] - yc).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .unwrap();
        planes.push(ZPlane {
            z0,
            center,
            atoms: atoms_in_plane,
        });
    }

    let iz_top = planes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.z0.abs().partial_cmp(&b.z0.abs()).unwrap())
        .map(|(idx, _)| idx)
        .unwrap();
    let iz_base = planes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.z0 - height)
                .abs()
                .partial_cmp(&(b.z0 - height).abs())
                .unwrap()
        })
        .map(|(idx, _)| idx)
        .unwrap();

    (planes, iz_top, iz_base)
}

fn enforce_1d_kinematics(atoms: &mut Atom, pd: &PeriAtom, col: &ColumnState, cfg: &TerzaghiConfig) {
    match cfg.drainage {
        DrainageMode::Single => {
            let base_plane = &col.planes[col.iz_base];
            for &i in &base_plane.atoms {
                atoms.pos[i] = [
                    pd.ref_pos[i][0] as Real,
                    pd.ref_pos[i][1] as Real,
                    pd.ref_pos[i][2] as Real,
                ];
                atoms.vel[i] = [0.0; 3];
            }
            for plane in &col.planes[..col.iz_base] {
                let c = plane.center;
                let uz = atoms.pos[c][2] as f64 - pd.ref_pos[c][2];
                let vz = atoms.vel[c][2];
                for &i in &plane.atoms {
                    atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                    atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                    atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                    atoms.vel[i][0] = 0.0;
                    atoms.vel[i][1] = 0.0;
                    atoms.vel[i][2] = vz;
                }
            }
            for k in 1..(col.planes.len() - col.iz_base) {
                let iz_collar = col.iz_base + k;
                let iz_mirror = col.iz_base.saturating_sub(k);
                let c_mir = col.planes[iz_mirror].center;
                let uz_mir = atoms.pos[c_mir][2] as f64 - pd.ref_pos[c_mir][2];
                let vz_mir = atoms.vel[c_mir][2];
                for &i in &col.planes[iz_collar].atoms {
                    atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                    atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                    atoms.pos[i][2] = (pd.ref_pos[i][2] - uz_mir) as Real;
                    atoms.vel[i][0] = 0.0;
                    atoms.vel[i][1] = 0.0;
                    atoms.vel[i][2] = -vz_mir;
                }
            }
        }
        DrainageMode::Double => {
            let iz_mid = (col.iz_top + col.iz_base) / 2;
            for (iz, plane) in col.planes.iter().enumerate() {
                if iz == iz_mid {
                    for &i in &plane.atoms {
                        atoms.pos[i] = [
                            pd.ref_pos[i][0] as Real,
                            pd.ref_pos[i][1] as Real,
                            pd.ref_pos[i][2] as Real,
                        ];
                        atoms.vel[i] = [0.0; 3];
                    }
                } else {
                    let c = plane.center;
                    let uz = atoms.pos[c][2] as f64 - pd.ref_pos[c][2];
                    let vz = atoms.vel[c][2];
                    for &i in &plane.atoms {
                        atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                        atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                        atoms.vel[i][0] = 0.0;
                        atoms.vel[i][1] = 0.0;
                        atoms.vel[i][2] = vz;
                    }
                }
            }
        }
    }
}

fn enforce_hydraulic_bcs(poro: &mut PeriPoroAtom, col: &ColumnState, drainage: DrainageMode) {
    for plane in &col.planes[..=col.iz_top] {
        for &i in &plane.atoms {
            poro.pore_pressure[i] = 0.0;
        }
    }
    let last_free = match drainage {
        DrainageMode::Single => col.iz_base,
        DrainageMode::Double => col.iz_base - 1,
    };
    for plane in &col.planes[(col.iz_top + 1)..=last_free] {
        let p_c = poro.pore_pressure[plane.center];
        for &i in &plane.atoms {
            poro.pore_pressure[i] = p_c;
        }
    }
    match drainage {
        DrainageMode::Double => {
            for plane in &col.planes[col.iz_base..] {
                for &i in &plane.atoms {
                    poro.pore_pressure[i] = 0.0;
                }
            }
        }
        DrainageMode::Single => {
            for k in 1..(col.planes.len() - col.iz_base) {
                let iz_collar = col.iz_base + k;
                let iz_mirror = col.iz_base.saturating_sub(k);
                let p_mir = poro.pore_pressure[col.planes[iz_mirror].center];
                for &i in &col.planes[iz_collar].atoms {
                    poro.pore_pressure[i] = p_mir;
                }
            }
        }
    }
}

fn sync_theta_planes(st: &mut PeriStateAtom, col: &ColumnState, drainage: DrainageMode) {
    match drainage {
        DrainageMode::Single => {
            for plane in &col.planes[..=col.iz_base] {
                let th_c = st.theta[plane.center];
                for &i in &plane.atoms {
                    st.theta[i] = th_c;
                }
            }
            for k in 1..(col.planes.len() - col.iz_base) {
                let iz_collar = col.iz_base + k;
                let iz_mirror = col.iz_base.saturating_sub(k);
                let th_mir = st.theta[col.planes[iz_mirror].center];
                for &i in &col.planes[iz_collar].atoms {
                    st.theta[i] = th_mir;
                }
            }
        }
        DrainageMode::Double => {
            for plane in &col.planes {
                let th_c = st.theta[plane.center];
                for &i in &plane.atoms {
                    st.theta[i] = th_c;
                }
            }
        }
    }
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
        let (planes, iz_top, iz_base) = build_planes(nlocal, &pd, dx, cfg.height);
        let mat = &table.materials[0];
        let m_constrained = mat.bulk_modulus + (4.0 / 3.0) * mat.shear_modulus;
        let alpha = poro_cfg.biot_alpha;
        let s_eps = poro_cfg.storage;
        let s_uni = s_eps + (alpha * alpha) / m_constrained;
        let k0 = poro_cfg.permeability.eval(0.0);
        let c_v = (k0 / poro_cfg.viscosity) / s_uni;
        let h_d = match cfg.drainage {
            DrainageMode::Single => cfg.height,
            DrainageMode::Double => 0.5 * cfg.height,
        };
        let p0 = (alpha / (s_uni * m_constrained)) * cfg.load;
        let s_final = cfg.load * cfg.height / m_constrained;
        let s_undrained = (s_eps / s_uni) * s_final;
        let c_p = (m_constrained / mat.density).sqrt();
        let omega_1 = PI * c_p / (2.0 * h_d);
        let damping_rate = 2.0 * cfg.damping_ratio * omega_1;

        col.dx = dx;
        col.planes = planes;
        col.iz_top = iz_top;
        col.iz_base = iz_base;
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
        match cfg.drainage {
            DrainageMode::Single => {
                for plane in &col.planes {
                    let uz = -eps_u * (cfg.height - plane.z0);
                    for &i in &plane.atoms {
                        atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                        atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                        atoms.vel[i] = [0.0; 3];
                    }
                }
            }
            DrainageMode::Double => {
                let z_mid = 0.5 * cfg.height;
                for plane in &col.planes {
                    let uz = eps_u * (plane.z0 - z_mid);
                    for &i in &plane.atoms {
                        atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                        atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                        atoms.vel[i] = [0.0; 3];
                    }
                }
            }
        }
        enforce_1d_kinematics(&mut atoms, &pd, &col, &cfg);

        // Enforce exact 1-D lateral invariance on weighted_volume: copy the
        // untruncated bulk value to all physical planes (and single-drained
        // mirror base collar), while keeping the truncated top/bottom platen
        // collars at their own discrete weighted_volume.
        {
            let mut st = registry.expect_mut::<PeriStateAtom>("init_and_enforce_kinematics");
            let m_bulk = st.weighted_volume[col.planes[col.iz_top].center];
            for (iz, plane) in col.planes.iter().enumerate() {
                let m_plane = match cfg.drainage {
                    DrainageMode::Single => {
                        if iz >= col.iz_top {
                            m_bulk
                        } else {
                            st.weighted_volume[plane.center]
                        }
                    }
                    DrainageMode::Double => {
                        if iz >= col.iz_top && iz <= col.iz_base {
                            m_bulk
                        } else {
                            st.weighted_volume[plane.center]
                        }
                    }
                };
                for &i in &plane.atoms {
                    st.weighted_volume[i] = m_plane;
                }
            }
        }

        // Initialize hydraulic state and Dirichlet masks.
        {
            let mut poro = registry.expect_mut::<PeriPoroAtom>("init_and_enforce_kinematics");
            for (iz, plane) in col.planes.iter().enumerate() {
                let is_top_drained = iz <= col.iz_top;
                let is_bot_collar = iz > col.iz_base;
                let is_bot_drained = cfg.drainage == DrainageMode::Double && iz >= col.iz_base;
                let fixed = is_top_drained || is_bot_collar || is_bot_drained;
                let p_init = if is_top_drained || is_bot_drained {
                    0.0
                } else {
                    p0
                };
                for &i in &plane.atoms {
                    poro.pore_pressure[i] = p_init;
                    poro.prev_pressure[i] = p_init;
                    // In FixedStressImplicit mode, lateral collar points are
                    // projections of the centerline plane; marking them fixed
                    // restricts the PCG solve and convergence norm to the
                    // untruncated centerline points while enforce_hydraulic_bcs
                    // updates the lateral planes after every outer iteration.
                    let is_lateral =
                        cfg.solver_mode == SolverMode::FixedStressImplicit && i != plane.center;
                    poro.fixed_pressure[i] = if fixed || is_lateral { 1.0 } else { 0.0 };
                }
            }
            enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);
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

        let nz_phys = col.iz_base - col.iz_top;
        let beta = if s_eps > 0.0 {
            (alpha * alpha) / (s_eps * m_constrained)
        } else {
            f64::INFINITY
        };
        let drainage_str = match cfg.drainage {
            DrainageMode::Single => "single",
            DrainageMode::Double => "double",
        };
        println!(
            "CONFIG drainage={drainage_str} mode={:?} scheme={:?} H={:.17e} H_d={:.17e} nz={nz_phys} nplanes={} npoints={nlocal} dx={dx:.17e} delta={:.17e} m_ratio={:.6}",
            cfg.solver_mode,
            poro_cfg.coupling_scheme,
            cfg.height,
            col.h_d,
            col.planes.len(),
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
        enforce_1d_kinematics(&mut atoms, &pd, &col, &cfg);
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
    sync_theta_planes(&mut st, &col, cfg.drainage);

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
    for &i in &col.planes[0].atoms {
        atoms.force[i][2] += f_top as Real;
    }

    match cfg.drainage {
        DrainageMode::Single => {
            if col.damping_rate > 0.0 {
                for plane in &col.planes[..col.iz_base] {
                    for &i in &plane.atoms {
                        let f_damp = col.damping_rate
                            * (atoms.mass[i] as f64)
                            * (atoms.vel[i][2] as f64);
                        atoms.force[i][2] -= f_damp as Real;
                    }
                }
            }
            for plane in &col.planes[col.iz_base..] {
                for &i in &plane.atoms {
                    atoms.force[i][2] = 0.0;
                }
            }
        }
        DrainageMode::Double => {
            let last = col.planes.len() - 1;
            for &i in &col.planes[last].atoms {
                atoms.force[i][2] -= f_top as Real;
            }
            let iz_mid = (col.iz_top + col.iz_base) / 2;
            if col.damping_rate > 0.0 {
                for (iz, plane) in col.planes.iter().enumerate() {
                    if iz == iz_mid {
                        continue;
                    }
                    for &i in &plane.atoms {
                        let f_damp = col.damping_rate
                            * (atoms.mass[i] as f64)
                            * (atoms.vel[i][2] as f64);
                        atoms.force[i][2] -= f_damp as Real;
                    }
                }
            }
            for &i in &col.planes[iz_mid].atoms {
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
    enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);
    if poro_cfg.coupling_scheme == PoroCouplingScheme::UndrainedExplicit {
        let nlocal = atoms.nlocal() as usize;
        for i in 0..nlocal {
            poro.prev_pressure[i] = poro.pore_pressure[i];
        }
    }
}

/// Computes `st.theta[c]` on each plane's centerline point `c` only (O(nplanes)
/// instead of O(nlocal)) and projects across every plane via `sync_theta_planes`.
fn compute_centerline_dilatation(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &mut PeriStateAtom,
    bond_store: &BondStore,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    col: &ColumnState,
    drainage: DrainageMode,
    map: &TagIndex,
) {
    let delta = table.horizon;
    for plane in &col.planes {
        let i = plane.center;
        let m_i = st.weighted_volume[i];
        if m_i <= 0.0 {
            st.theta[i] = 0.0;
            continue;
        }
        let xi = atoms.pos[i];
        let mut sum = 0.0f64;
        for bond in &bond_store.bonds[i] {
            if bond.bond_type != BOND_INTACT {
                continue;
            }
            let Some(j) = map.get(bond.partner_tag) else {
                continue;
            };
            let r0 = bond.r0;
            if r0 <= 0.0 {
                continue;
            }
            let dx = f64::from(atoms.pos[j][0]) - f64::from(xi[0]);
            let dy = f64::from(atoms.pos[j][1]) - f64::from(xi[1]);
            let dz = f64::from(atoms.pos[j][2]) - f64::from(xi[2]);
            let y_len = (dx * dx + dy * dy + dz * dz).sqrt();
            let v_j = pd.volume[j];
            let frac = state_cfg
                .partial_volume
                .fraction(r0, delta, cell_spacing(v_j));
            if frac <= 0.0 {
                continue;
            }
            let omega = state_cfg.influence.omega(r0, delta);
            sum += omega * r0 * (y_len - r0) * frac * v_j;
        }
        st.theta[i] = 3.0 * sum / m_i;
    }
    sync_theta_planes(st, col, drainage);
}

/// Relaxes 1-D axial displacements on the centerline to quasi-static
/// mechanical equilibrium under the current pore-pressure field using QuickMin
/// with `peri_state` + `peri_poro` forces. Returns `(qm_iters, resid_rel)`.
#[allow(clippy::too_many_arguments)]
fn equilibrate_mechanics_quickmin(
    atoms: &mut Atom,
    registry: &AtomDataRegistry,
    table: &PeriMaterialTable,
    state_cfg: &StateConfig,
    poro_cfg: &PoroConfig,
    cfg: &TerzaghiConfig,
    col: &ColumnState,
    map: &TagIndex,
) -> (usize, f64) {
    let nplanes = col.planes.len();
    let f_top = cfg.load * col.dx * col.dx;
    let dt_qm = 0.25 * col.dx / col.c_p;
    let iz_mid = (col.iz_top + col.iz_base) / 2;

    let mut is_free = vec![false; nplanes];
    match cfg.drainage {
        DrainageMode::Single => {
            for f in is_free.iter_mut().take(col.iz_base) {
                *f = true;
            }
        }
        DrainageMode::Double => {
            for (iz, f) in is_free.iter_mut().enumerate() {
                if iz != iz_mid {
                    *f = true;
                }
            }
        }
    }

    let mut vz = vec![0.0f64; nplanes];
    let mut fz = vec![0.0f64; nplanes];
    let mut last_resid = f64::INFINITY;
    let mut iters = 0usize;

    let pd = registry.expect::<PeriAtom>("equilibrate_mechanics_quickmin");
    let bond_store = registry.expect::<BondStore>("equilibrate_mechanics_quickmin");

    for iter in 0..cfg.qm_max_iters {
        iters = iter + 1;
        enforce_1d_kinematics(atoms, &pd, col, cfg);

        // Recompute dilatation on centerline planes only and project across planes.
        {
            let mut st = registry.expect_mut::<PeriStateAtom>("equilibrate_mechanics_quickmin");
            compute_centerline_dilatation(
                atoms,
                &pd,
                &mut st,
                &bond_store,
                table,
                state_cfg,
                col,
                cfg.drainage,
                map,
            );
        }

        // Evaluate axial force on each free centerline plane.
        let st = registry.expect::<PeriStateAtom>("equilibrate_mechanics_quickmin");
        let poro = registry.expect::<PeriPoroAtom>("equilibrate_mechanics_quickmin");
        let mut max_res = 0.0f64;
        for iz in 0..nplanes {
            if !is_free[iz] {
                fz[iz] = 0.0;
                continue;
            }
            let c = col.planes[iz].center;
            let f_el =
                state_force_on_point(c, atoms, &pd, &st, &bond_store, table, state_cfg, map);
            let f_p = poro_force_on_point(
                c, atoms, &pd, &st, &poro, &bond_store, table, state_cfg, poro_cfg, map,
            );
            let mut f_tot = f_el[2] + f_p[2];
            if iz == 0 {
                f_tot += f_top;
            }
            if cfg.drainage == DrainageMode::Double && iz == nplanes - 1 {
                f_tot -= f_top;
            }
            fz[iz] = f_tot;
            max_res = max_res.max(f_tot.abs());
        }

        last_resid = max_res / f_top;
        if last_resid <= cfg.qm_tol {
            break;
        }

        // QuickMin velocity projection and update.
        let mut power = 0.0f64;
        let mut f_sq = 0.0f64;
        for iz in 0..nplanes {
            if is_free[iz] {
                power += vz[iz] * fz[iz];
                f_sq += fz[iz] * fz[iz];
            }
        }
        if power <= 0.0 || f_sq <= 0.0 {
            vz.fill(0.0);
        } else {
            let scale = power / f_sq;
            for iz in 0..nplanes {
                if is_free[iz] {
                    vz[iz] = scale * fz[iz];
                }
            }
        }

        for iz in 0..nplanes {
            if !is_free[iz] {
                continue;
            }
            let c = col.planes[iz].center;
            let inv_m = 1.0 / (atoms.mass[c] as f64);
            vz[iz] += dt_qm * fz[iz] * inv_m;
            atoms.pos[c][2] += (dt_qm * vz[iz]) as Real;
        }
    }

    // Final kinematic & dilatation sync at equilibrated positions.
    enforce_1d_kinematics(atoms, &pd, col, cfg);
    {
        let mut st = registry.expect_mut::<PeriStateAtom>("equilibrate_mechanics_quickmin");
        compute_centerline_dilatation(
            atoms,
            &pd,
            &mut st,
            &bond_store,
            table,
            state_cfg,
            col,
            cfg.drainage,
            map,
        );
    }

    (iters, last_resid)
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
    let nz_phys = col.iz_base - col.iz_top;

    // Trapezoidal integral of p(z)/p0 over z in [0, H].
    let mut p_int = 0.0f64;
    let mut p_max = 0.0f64;
    for iz in col.iz_top..=col.iz_base {
        let p_c = poro.pore_pressure[col.planes[iz].center];
        p_max = p_max.max(p_c.abs());
        let w = if iz == col.iz_top || iz == col.iz_base {
            0.5
        } else {
            1.0
        };
        p_int += w * p_c * col.dx;
    }
    let u_p = 1.0 - p_int / (col.p0 * cfg.height);

    // Settlement s(t) = u_z(z=0) - u_z(z=H).
    let c_top = col.planes[col.iz_top].center;
    let c_base = col.planes[col.iz_base].center;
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
        let iz = col.iz_top + k;
        let plane = &col.planes[iz];
        let c = plane.center;
        let p_c = poro.pore_pressure[c];
        let uz_c = atoms.pos[c][2] as f64 - pd.ref_pos[c][2];
        println!(
            "PROFILE Tv_target={tv_target:.6} k={k} z={:.12e} p_ratio={:.12e} uz={:.12e}",
            plane.z0,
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

    match cfg.solver_mode {
        SolverMode::FixedStressImplicit => {
            // Execute the entire quasi-static iterative fixed-stress consolidation
            // loop cleanly in one pass on step 0.
            let nlocal = atoms.nlocal() as usize;
            let map = tag_index_map(&atoms);
            let mut fs_cfg = *poro_cfg;
            fs_cfg.coupling_scheme = PoroCouplingScheme::FixedStressImplicit;
            fs_cfg.update_pressure = true;

            // Equilibrate initial undrained state at t = 0^+.
            let (_qm0, _res0) = equilibrate_mechanics_quickmin(
                &mut atoms, &registry, &table, &state_cfg, &fs_cfg, &cfg, &col, &map,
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
                        enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);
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
                            let mut poro =
                                registry.expect_mut::<PeriPoroAtom>("fs_sync_1d");
                            enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);
                        },
                        |v| v,
                    );
                    total_pcg_iters += pcg_iters;
                    {
                        let mut poro = registry.expect_mut::<PeriPoroAtom>("fs_loop");
                        enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);
                    }
                    let (_qm_iters, qm_res) = equilibrate_mechanics_quickmin(
                        &mut atoms, &registry, &table, &state_cfg, &fs_cfg, &cfg, &col, &map,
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
                    for i in 0..nlocal {
                        p_n[i] = poro.pore_pressure[i];
                        theta_n[i] = st.theta[i];
                        poro.prev_pressure[i] = p_n[i];
                        poro.prev_theta[i] = theta_n[i];
                    }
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

            let (_qm0, _res0) = equilibrate_mechanics_quickmin(
                &mut atoms, &registry, &table, &state_cfg, &dr_cfg, &cfg, &col, &map,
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
                    enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);
                }
                let (_qm_iters, _qm_res) = equilibrate_mechanics_quickmin(
                    &mut atoms, &registry, &table, &state_cfg, &dr_cfg, &cfg, &col, &map,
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
            let max_f = col.planes[..col.iz_base]
                .iter()
                .map(|pl| (atoms.force[pl.center][2] as f64).abs())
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
