//! 1D coupled poroelastic Terzaghi consolidation (single- and double-drained).
//!
//! Models a saturated poroelastic column of height `H` under a constant
//! vertical compressive surcharge `q` using ordinary state-based peridynamics
//! ([`peri_state::PeriStatePlugin`]) coupled to nonlocal Darcy pore-pressure
//! diffusion and Biot effective stress ([`peri_poro::PeriPoroPlugin`]).
//!
//! ## Geometry and boundary conditions
//!
//! The column occupies `z in [0, H]` (`z = 0` top face, `z = H` base) inside a
//! 3-D cubic lattice padded by:
//! - lateral collars of width `m * dx` on each `x, y` side (`2*m + 1`
//!   points across), with 1-D oedometric translational invariance
//!   (`u_x = u_y = 0`, centerline `(u_z, v_z, p)` projected across each
//!   `z`-plane) so every centerline point has a complete, untruncated 3-D
//!   horizon sphere;
//! - a top drained platen collar `z in [-m*dx, 0)` at `p = 0` carrying the
//!   downward surcharge `q`;
//! - a bottom rigid-base collar `z in (H, H + m*dx]` with antisymmetric
//!   displacement reflection `u_z(H + d) = -u_z(H - d)` (`u_z(H) = 0`) so a
//!   uniform axial strain is continuous across `z = H`.
//!
//! Hydraulic boundary conditions:
//! - **Single-drained**: `p = 0` on `z <= 0`; impermeable base at `z = H`
//!   implemented by symmetric reflection `p(H + d) = p(H - d)` in the base
//!   collar (`H_d = H`).
//! - **Double-drained**: `p = 0` on `z <= 0` and `z >= H` (`H_d = H / 2`).
//!
//! ## Analytic reference
//!
//! Classical 1-D Biot/Terzaghi consolidation (`reference.py`):
//!
//! ```text
//! M_constrained = K + (4/3) * mu
//! S_uni         = S_eps + alpha^2 / M_constrained
//! c_v           = (kappa / mu_f) / S_uni
//! T_v           = c_v * t / H_d^2
//! p_0           = (alpha / (S_uni * M_constrained)) * q
//! s_undrained   = (S_eps / S_uni) * (q * H / M_constrained)
//! s_final       = q * H / M_constrained
//! ```
//!
//! Both the normalized excess pore-pressure profile `p(z, t) / p_0` and the
//! average degree of consolidation `U(T_v)` — measured independently from the
//! integrated pore pressure (`U_p`) and from the consolidation settlement
//! (`U_s = (s(t) - s_undrained) / (s_final - s_undrained)`) — are compared
//! against the Terzaghi Fourier series in `reference.py`.
//!
//! ```bash
//! cargo run --release --example pd_terzaghi_consolidation --no-default-features \
//!   --features precision-double -- examples/pd_terzaghi_consolidation/config.toml
//! ```

#![allow(clippy::unnecessary_cast)]

use std::f64::consts::PI;

use peri_core::prelude::*;
use peri_poro::{compute_stable_dt, PeriPoroAtom, PeriPoroPlugin, PoroConfig};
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
    /// Dimensionless viscous damping ratio `zeta` applied to the fundamental
    /// axial mode `omega_1 = pi * c_p / (2 * H)` to damp inertial transients
    /// without impeding quasi-static consolidation.
    #[serde(default = "default_damping_ratio")]
    damping_ratio: f64,
    /// Dimensionless Terzaghi time factors `T_v` at which to emit snapshots.
    #[serde(default = "default_snapshot_tvs")]
    snapshot_tvs: Vec<f64>,
}

fn default_damping_ratio() -> f64 {
    1.0
}

fn default_snapshot_tvs() -> Vec<f64> {
    vec![0.05, 0.197, 0.5, 1.0, 1.5]
}

impl Default for TerzaghiConfig {
    fn default() -> Self {
        Self {
            height: 1.0,
            load: 1.0e5,
            drainage: DrainageMode::Single,
            damping_ratio: default_damping_ratio(),
            snapshot_tvs: default_snapshot_tvs(),
        }
    }
}

/// One horizontal `z`-plane of the 3-D lattice.
struct ZPlane {
    /// Reference `z` coordinate [m].
    z0: f64,
    /// Local atom index of the centerline point `(x_c, y_c, z0)`.
    center: usize,
    /// All local atom indices belonging to this `z`-plane.
    atoms: Vec<usize>,
}

/// Runtime state of the consolidation column.
#[derive(Default)]
struct ColumnState {
    initialized: bool,
    prev_theta_seeded: bool,
    dx: f64,
    planes: Vec<ZPlane>,
    /// Index in `planes` corresponding to `z = 0` (top of physical column).
    iz_top: usize,
    /// Index in `planes` corresponding to `z = H` (base of physical column).
    iz_base: usize,
    /// Constrained (oedometric) modulus `M = K + (4/3) mu` [Pa].
    m_constrained: f64,
    /// Uniaxial specific storage `S_uni = S_eps + alpha^2 / M` [1/Pa].
    s_uni: f64,
    /// Biot consolidation diffusivity `c_v = (k / mu_f) / S_uni` [m^2/s].
    c_v: f64,
    /// Drainage path length `H_d` (`H` or `H / 2`) [m].
    h_d: f64,
    /// Initial undrained excess pore pressure `p_0` [Pa].
    p0: f64,
    /// Instantaneous undrained settlement `s(0^+)` [m].
    s_undrained: f64,
    /// Final drained settlement `s(infinity)` [m].
    s_final: f64,
    /// Viscous damping rate `2 * zeta * omega_1` [1/s].
    damping_rate: f64,
    /// Elapsed physical consolidation time [s].
    time: f64,
    /// Next snapshot index in `TerzaghiConfig::snapshot_tvs`.
    next_snapshot: usize,
    /// Whether the final `TERZAGHI_DONE` sentinel has been printed.
    done_printed: bool,
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(StateBasedDefaultPlugins)
        .add_plugins(PeriPoroPlugin);

    let cfg = Config::load::<TerzaghiConfig>(&mut app, "terzaghi");
    assert!(cfg.height > 0.0, "[terzaghi] height must be > 0");
    assert!(cfg.load > 0.0, "[terzaghi] load must be > 0");
    let _ = cfg;

    app.add_resource(ColumnState::default());

    app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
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
            .before("peri_poro_darcy")
            .label("terzaghi_load_damp"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        sync_and_report.label("terzaghi_sync_report"),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

fn set_timestep(mut atoms: ResMut<Atom>, run_config: Res<RunConfig>) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }
}

fn family_ready(registry: &AtomDataRegistry, nlocal: usize) -> bool {
    let st = registry.expect::<PeriStateAtom>("family_ready");
    st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0)
}

/// Groups all local atoms by their reference `z` coordinate, sorts planes from
/// lowest `z` (top collar) to highest `z` (bottom collar), and identifies the
/// centerline atom `(x_c, y_c)` on each plane.
fn build_planes(nlocal: usize, pd: &PeriAtom, dx: f64, height: f64) -> (Vec<ZPlane>, usize, usize) {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for r in pd.ref_pos.iter().take(nlocal) {
        x_min = x_min.min(r[0]);
        x_max = x_max.max(r[0]);
        y_min = y_min.min(r[1]);
        y_max = y_max.max(r[1]);
    }
    let xc = 0.5 * (x_min + x_max);
    let yc = 0.5 * (y_min + y_max);

    let mut indices: Vec<usize> = (0..nlocal).collect();
    indices.sort_by(|&a, &b| pd.ref_pos[a][2].partial_cmp(&pd.ref_pos[b][2]).unwrap());

    let tol = 0.25 * dx;
    let mut planes: Vec<ZPlane> = Vec::new();
    for i in indices {
        let z = pd.ref_pos[i][2];
        if let Some(last) = planes.last_mut() {
            if (z - last.z0).abs() <= tol {
                last.atoms.push(i);
                continue;
            }
        }
        planes.push(ZPlane {
            z0: z,
            center: i,
            atoms: vec![i],
        });
    }

    for plane in &mut planes {
        let mut best = plane.atoms[0];
        let mut best_d2 = f64::INFINITY;
        for &i in &plane.atoms {
            let rx = pd.ref_pos[i][0] - xc;
            let ry = pd.ref_pos[i][1] - yc;
            let d2 = rx * rx + ry * ry;
            if d2 < best_d2 {
                best_d2 = d2;
                best = i;
            }
        }
        plane.center = best;
    }

    let iz_top = planes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.z0.abs().partial_cmp(&b.z0.abs()).unwrap())
        .map(|(idx, _)| idx)
        .expect("column must contain z = 0 plane");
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
        .expect("column must contain z = H plane");

    assert!(
        planes[iz_top].z0.abs() < 1.0e-6 * dx,
        "z = 0 plane misaligned: got {}",
        planes[iz_top].z0
    );
    assert!(
        (planes[iz_base].z0 - height).abs() < 1.0e-6 * dx,
        "z = H plane misaligned: got {}, expected {}",
        planes[iz_base].z0,
        height
    );
    assert!(iz_base > iz_top, "column must have positive thickness");

    (planes, iz_top, iz_base)
}

/// Projects 1-D kinematics from the centerline to each `z`-plane and enforces
/// the mechanical boundary conditions:
/// - `Single`: fixed base at `z = H` (`u_z = 0`) with antisymmetric reflection
///   `u_z(H + d) = -u_z(H - d)` in the bottom collar so axial strain is
///   continuous across `z = H`.
/// - `Double`: pinned midplane `z = H/2` (`u_z = 0`) with symmetric free-moving
///   drained platens at top (`z < 0`) and bottom (`z > H`).
fn enforce_1d_kinematics(
    atoms: &mut Atom,
    pd: &PeriAtom,
    col: &ColumnState,
    cfg: &TerzaghiConfig,
) {
    match cfg.drainage {
        DrainageMode::Single => {
            // Pin base plane z = H.
            let base_plane = &col.planes[col.iz_base];
            for &i in &base_plane.atoms {
                atoms.pos[i] = [
                    pd.ref_pos[i][0] as Real,
                    pd.ref_pos[i][1] as Real,
                    pd.ref_pos[i][2] as Real,
                ];
                atoms.vel[i] = [0.0; 3];
            }

            // Project centerline (u_z, v_z) across every plane up to z = H - dx.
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

            // Antisymmetric reflection in the bottom rigid-base collar (z > H).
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

/// Projects centerline pore pressure across each `z`-plane and enforces the
/// hydraulic boundary conditions (Dirichlet `p = 0` on drained collars,
/// Neumann mirror `p(H + d) = p(H - d)` on the single-drained base collar).
fn enforce_hydraulic_bcs(poro: &mut PeriPoroAtom, col: &ColumnState, drainage: DrainageMode) {
    // Top drained platen collar and z = 0: p = 0.
    for plane in &col.planes[..=col.iz_top] {
        for &i in &plane.atoms {
            poro.pore_pressure[i] = 0.0;
        }
    }

    // Free interior planes: project centerline pressure across the plane.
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

/// One-time initialization of the undrained equilibrium state (right after
/// `build_state_families` finishes on step 0), followed by per-step kinematic
/// enforcement before `state_dilatation`.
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
            "pd_terzaghi_consolidation is single-process only"
        );
        let dx = cell_spacing(pd.volume[0]);
        let (planes, iz_top, iz_base) = build_planes(nlocal, &pd, dx, cfg.height);
        let mat = &table.materials[0];
        let m_constrained = mat.bulk_modulus + (4.0 / 3.0) * mat.shear_modulus;
        let alpha = poro_cfg.biot_alpha;
        let s_eps = poro_cfg.storage;
        let k0 = poro_cfg.permeability.eval(0.0);
        let s_uni = s_eps + (alpha * alpha) / m_constrained;
        let c_v = (k0 / poro_cfg.viscosity) / s_uni;
        let h_d = match cfg.drainage {
            DrainageMode::Single => cfg.height,
            DrainageMode::Double => 0.5 * cfg.height,
        };
        let p0 = (alpha / (s_uni * m_constrained)) * cfg.load;
        let s_final = cfg.load * cfg.height / m_constrained;
        let s_undrained = (s_eps / s_uni) * s_final;
        let c_p = (m_constrained / mat.density).sqrt();
        // Fundamental axial mode: quarter-wave over H_d (base-pinned over H for
        // single-drained; midplane-pinned over H/2 for double-drained).
        let omega_1 = 0.5 * PI * c_p / h_d;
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
        col.damping_rate = damping_rate;
        col.time = 0.0;
        col.next_snapshot = 0;

        // Initialize undrained mechanical equilibrium:
        //   eps_zz = (alpha * p_0 - q) / M in [0, H]
        //   eps_zz = -q / M                in drained platen collar(s)
        let eps_undrained = (alpha * p0 - cfg.load) / m_constrained;
        let eps_drained = -cfg.load / m_constrained;
        for (iz, plane) in col.planes.iter().enumerate() {
            let uz = match cfg.drainage {
                DrainageMode::Single => {
                    let uz_top = -eps_undrained * cfg.height;
                    if iz < col.iz_top {
                        uz_top + eps_drained * plane.z0
                    } else if iz <= col.iz_base {
                        -eps_undrained * (cfg.height - plane.z0)
                    } else {
                        eps_undrained * (plane.z0 - cfg.height)
                    }
                }
                DrainageMode::Double => {
                    let z_mid = 0.5 * cfg.height;
                    let uz_top = -eps_undrained * z_mid;
                    let uz_bot = eps_undrained * z_mid;
                    if iz < col.iz_top {
                        uz_top + eps_drained * plane.z0
                    } else if iz <= col.iz_base {
                        -eps_undrained * (z_mid - plane.z0)
                    } else {
                        uz_bot + eps_drained * (plane.z0 - cfg.height)
                    }
                }
            };
            for &i in &plane.atoms {
                atoms.pos[i][0] = pd.ref_pos[i][0] as Real;
                atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
                atoms.pos[i][2] = (pd.ref_pos[i][2] + uz) as Real;
                atoms.vel[i] = [0.0; 3];
                atoms.force[i] = [0.0; 3];
            }
        }

        // Enforce exact 1-D lateral periodicity on weighted_volume: copy the
        // untruncated centerline m_bulk to all lateral padding points on each
        // plane, and into the single-drained bottom mirror collar.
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
                poro.fixed_pressure[i] = if fixed { 1.0 } else { 0.0 };
            }
        }
        enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);

        let bond_store = registry.expect::<BondStore>("init_and_enforce_kinematics");
        let map = tag_index_map(&atoms);
        let dt_darcy_crit =
            compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);

        let nz_phys = col.iz_base - col.iz_top;
        let beta = (alpha * alpha) / (s_eps * m_constrained);
        let drainage_str = match cfg.drainage {
            DrainageMode::Single => "single",
            DrainageMode::Double => "double",
        };
        println!(
            "CONFIG drainage={drainage_str} H={:.17e} H_d={:.17e} nz={nz_phys} nplanes={} npoints={nlocal} dx={dx:.17e} delta={:.17e} m_ratio={:.6}",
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
            "PORO alpha={alpha:.17e} S_eps={s_eps:.17e} S_uni={s_uni:.17e} beta={beta:.17e} k0={k0:.17e} visc={:.17e} c_v={c_v:.17e} couple_dilatation={}",
            poro_cfg.viscosity,
            poro_cfg.couple_dilatation_rate
        );
        println!(
            "LOAD q={:.17e} p0={p0:.17e} s_undrained={s_undrained:.17e} s_final={s_final:.17e}",
            cfg.load
        );
        println!(
            "STABILITY dt={:.17e} dt_darcy_crit={dt_darcy_crit:.17e} dt_ratio={:.6} t_wave={:.17e} t_cons={:.17e} damping_rate={damping_rate:.17e}",
            atoms.dt,
            atoms.dt / dt_darcy_crit,
            cfg.height / c_p,
            col.h_d * col.h_d / c_v
        );

        col.initialized = true;
    } else {
        enforce_1d_kinematics(&mut atoms, &pd, &col, &cfg);
    }
}

/// Projects centerline dilatation `theta` across each `z`-plane (exact 1-D
/// lateral periodicity) and sets the bottom collar dilatation (`theta(H + d) =
/// theta(H - d)` for single-drained; `theta = -q / M` for double-drained). On
/// step 0, also seeds `prev_theta = theta` so the first Darcy step sees
/// `d(theta)/dt = 0`.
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
    match cfg.drainage {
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

    if !col.prev_theta_seeded {
        let nlocal = atoms.nlocal() as usize;
        let mut poro = registry.expect_mut::<PeriPoroAtom>("sync_state_theta");
        for i in 0..nlocal {
            poro.prev_theta[i] = st.theta[i];
        }
        col.prev_theta_seeded = true;
    }
}

/// Applies the downward surcharge `q` on the top platen face `iz = 0`, adds
/// axial viscous damping on free points, and zeroes constrained force
/// components.
fn apply_load_and_damping(
    mut atoms: ResMut<Atom>,
    cfg: Res<TerzaghiConfig>,
    col: Res<ColumnState>,
) {
    if !col.initialized {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        atoms.force[i][0] = 0.0;
        atoms.force[i][1] = 0.0;
    }

    // Apply downward surcharge q on the top face (iz = 0): F_z = +q * dx^2.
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
            // Equal and opposite upward surcharge on the bottom face.
            let last_plane = col.planes.len() - 1;
            for &i in &col.planes[last_plane].atoms {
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

/// Syncs 1-D symmetry for both kinematics and pore pressure after each step,
/// advances consolidation time, and emits `SNAPSHOT` + `PROFILE` lines at each
/// requested `T_v`.
#[allow(clippy::too_many_arguments)]
fn sync_and_report(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<TerzaghiConfig>,
    mut col: ResMut<ColumnState>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    if !col.initialized {
        return;
    }
    let pd = registry.expect::<PeriAtom>("sync_and_report");
    let st = registry.expect::<PeriStateAtom>("sync_and_report");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("sync_and_report");

    enforce_1d_kinematics(&mut atoms, &pd, &col, &cfg);
    enforce_hydraulic_bcs(&mut poro, &col, cfg.drainage);

    col.time += atoms.dt;
    let tv_now = col.c_v * col.time / (col.h_d * col.h_d);

    let step = run_state.total_cycle;
    let last = step + 1 >= run_config.current_stage(0).steps as usize;

    while col.next_snapshot < cfg.snapshot_tvs.len() {
        let tv_target = cfg.snapshot_tvs[col.next_snapshot];
        if tv_now + 1.0e-12 < tv_target && !last {
            break;
        }
        emit_snapshot(&atoms, &pd, &st, &poro, &cfg, &col, step, tv_now, tv_target);
        col.next_snapshot += 1;
    }

    if last && !col.done_printed {
        println!("TERZAGHI_DONE steps={} final_t={:.17e} final_Tv={tv_now:.17e}", step + 1, col.time);
        col.done_printed = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_snapshot(
    atoms: &Atom,
    pd: &PeriAtom,
    st: &PeriStateAtom,
    poro: &PeriPoroAtom,
    cfg: &TerzaghiConfig,
    col: &ColumnState,
    step: usize,
    tv_now: f64,
    tv_target: f64,
) {
    let nz = col.iz_base - col.iz_top;
    // Trapezoidal integral of p(z) / p_0 over [0, H].
    let mut p_int = 0.0f64;
    let mut max_f_resid = 0.0f64;
    for k in 0..=nz {
        let iz = col.iz_top + k;
        let c = col.planes[iz].center;
        let w = if k == 0 || k == nz { 0.5 } else { 1.0 };
        p_int += w * poro.pore_pressure[c];
        if iz < col.iz_base {
            max_f_resid = max_f_resid.max((atoms.force[c][2] as f64).abs());
        }
    }
    let p_avg = p_int / (nz as f64);
    let u_p = 1.0 - p_avg / col.p0;

    let c_top = col.planes[col.iz_top].center;
    let c_bot = col.planes[col.iz_base].center;
    let uz_top = atoms.pos[c_top][2] as f64 - pd.ref_pos[c_top][2];
    let uz_bot = atoms.pos[c_bot][2] as f64 - pd.ref_pos[c_bot][2];
    let settlement = uz_top - uz_bot;
    let ds_total = col.s_final - col.s_undrained;
    let u_s = if ds_total.abs() > 0.0 {
        (settlement - col.s_undrained) / ds_total
    } else {
        f64::NAN
    };
    let f_scale = cfg.load * col.dx * col.dx;
    let resid_rel = if f_scale > 0.0 {
        max_f_resid / f_scale
    } else {
        f64::NAN
    };

    println!(
        "SNAPSHOT step={step} Tv_target={tv_target:.6} Tv={tv_now:.17e} t={:.17e} U_p={u_p:.17e} U_s={u_s:.17e} settlement={settlement:.17e} resid_rel={resid_rel:.6e}",
        col.time
    );

    for k in 0..=nz {
        let iz = col.iz_top + k;
        let c = col.planes[iz].center;
        let z = col.planes[iz].z0;
        let z_over_h = z / cfg.height;
        let p = poro.pore_pressure[c];
        let p_ratio = p / col.p0;
        let uz = atoms.pos[c][2] as f64 - pd.ref_pos[c][2];
        let theta = st.theta[c];
        println!(
            "PROFILE Tv_target={tv_target:.6} z={z:.17e} z_over_H={z_over_h:.17e} p={p:.17e} p_over_p0={p_ratio:.17e} uz={uz:.17e} theta={theta:.17e}"
        );
    }
}
