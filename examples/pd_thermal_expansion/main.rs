//! Thermoelastic thermal expansion validation driver (bond-based and ordinary
//! state-based / LPS force paths).
//!
//! Wires [`peri_thermal::coupling`] into both the bond-based force path
//! (`BondBasedDefaultPlugins` + `PeriThermalDataPlugin` +
//! `PeriThermalBondCouplingPlugin`) and the ordinary state-based (LPS) force
//! path (`StateBasedDefaultPlugins` + `PeriThermalDataPlugin` +
//! `PeriThermalStateCouplingPlugin`), selected by `PERI_MODEL=bond|state`.
//!
//! Supports four classical linear thermoelastic boundary-value problems
//! (selected via `[thermal_expansion] case` in the TOML config) for comparison
//! against `examples/pd_thermal_expansion/reference.py`:
//!
//! 1. `free_block` — free 3D block under uniform temperature change `dT`.
//!    Exact solution: `u_i = alpha * dT * (x_i - x0_i)`, `eps_ij = alpha * dT * delta_ij`, `sigma_ij = 0`.
//! 2. `clamped_bar` — 3D bar clamped axially at both ends (`u_x = 0` in end
//!    collars, lateral faces free) under uniform `dT`.
//!    Exact solution: `sigma_xx = -E * alpha * dT`, `eps_yy = eps_zz = (1 + nu) * alpha * dT`.
//! 3. `linear_gradient_bar` — 3D bar fixed at `x = 0`, free at `x = L`, under
//!    linear temperature `dT(x) = dT0 + g * x`.
//!    Exact solution (centerline): `u_x(x) = alpha * (dT0 * x + 0.5 * g * x^2)`, `sigma_xx = 0`.
//! 4. `constrained_3d` — fully constrained 3D block (`u = 0` everywhere) under
//!    uniform `dT`.
//!    Exact solution: `sigma_xx = sigma_yy = sigma_zz = -E * alpha * dT / (1 - 2 * nu)`, shear = 0.
//!
//! Equilibrium for the three relaxed cases is found by quenched dynamics
//! ("quickmin": zero velocity whenever `F . v < 0`).
//!
//! ```bash
//! PERI_MODEL=state cargo run --release --example pd_thermal_expansion \
//!   --no-default-features --features precision-double -- \
//!   examples/pd_thermal_expansion/config.toml
//! ```

#![allow(clippy::unnecessary_cast)]

use peri_core::prelude::*;
use serde::Deserialize;

/// Which constitutive force path is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelKind {
    Bond,
    State,
}

impl ModelKind {
    fn as_str(self) -> &'static str {
        match self {
            ModelKind::Bond => "bond",
            ModelKind::State => "state",
        }
    }
}

/// Which thermoelastic boundary-value problem to run.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
enum ExpansionCase {
    #[default]
    FreeBlock,
    ClampedBar,
    LinearGradientBar,
    #[serde(rename = "constrained_3d")]
    Constrained3d,
}

impl ExpansionCase {
    fn as_str(self) -> &'static str {
        match self {
            ExpansionCase::FreeBlock => "free_block",
            ExpansionCase::ClampedBar => "clamped_bar",
            ExpansionCase::LinearGradientBar => "linear_gradient_bar",
            ExpansionCase::Constrained3d => "constrained_3d",
        }
    }
}

/// The `[thermal_expansion]` configuration section.
#[derive(Deserialize, Clone, Copy, Debug)]
struct ExpansionConfig {
    /// Boundary-value problem to run.
    #[serde(default)]
    case: ExpansionCase,
    /// Reference-box lower corner [m] (must match the lattice).
    min: [f64; 3],
    /// Reference-box upper corner [m] (must match the lattice).
    max: [f64; 3],
    /// Uniform temperature change `dT` (or `dT0` at `x = min[0]` for
    /// `linear_gradient_bar`) relative to `T_ref` [K].
    dt_uniform: f64,
    /// Linear temperature gradient `g` [K/m] along `x` (used by
    /// `linear_gradient_bar`).
    #[serde(default)]
    dt_grad: f64,
    /// Nonlocal Dirichlet collar thickness [m] (must be >= horizon for bar
    /// cases).
    #[serde(default)]
    collar: f64,
    /// Steps between relaxation diagnostics.
    #[serde(default = "default_report_every")]
    report_every: usize,
}

fn default_report_every() -> usize {
    1000
}

impl Default for ExpansionConfig {
    fn default() -> Self {
        Self {
            case: ExpansionCase::FreeBlock,
            min: [0.0; 3],
            max: [0.008; 3],
            dt_uniform: 50.0,
            dt_grad: 0.0,
            collar: 0.003015,
            report_every: 1000,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ActiveModel(ModelKind);

#[derive(Default)]
struct RunDiagnostics {
    started: bool,
    reaction_left: f64,
    reaction_right: f64,
    max_interior_force: f64,
}

fn main() {
    let model_env = std::env::var("PERI_MODEL").unwrap_or_else(|_| "state".to_string());
    let model = match model_env.as_str() {
        "bond" => ModelKind::Bond,
        "state" => ModelKind::State,
        other => panic!("PERI_MODEL must be 'bond' or 'state', got '{other}'"),
    };

    let mut app = App::new();
    app.add_plugins(CorePlugins);
    match model {
        ModelKind::Bond => {
            app.add_plugins(BondBasedDefaultPlugins)
                .add_plugins(PeriThermalDataPlugin)
                .add_plugins(PeriThermalBondCouplingPlugin);
            app.add_resource(StateConfig::default());
        }
        ModelKind::State => {
            app.add_plugins(StateBasedDefaultPlugins)
                .add_plugins(PeriThermalDataPlugin)
                .add_plugins(PeriThermalStateCouplingPlugin);
        }
    }

    let cfg = Config::load::<ExpansionConfig>(&mut app, "thermal_expansion");
    app.add_resource(ActiveModel(model));
    app.add_resource(RunDiagnostics::default());
    println!("MODEL {} CASE {}", model.as_str(), cfg.case.as_str());

    app.add_setup_system(setup_timestep_and_temperature, ScheduleSetupSet::PostSetup);
    app.add_update_system(apply_kinematics, ParticleSimScheduleSet::PostInitialIntegration);
    app.add_update_system(record_and_clamp_forces, ParticleSimScheduleSet::PostForce);
    app.add_update_system(quickmin_and_report, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();
}

/// Sets `Atom::dt` from `[run].dt` and prescribes the temperature field
/// `T(x) = T_ref + dT(x)` on all local points.
fn setup_timestep_and_temperature(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    run_config: Res<RunConfig>,
    thermal_cfg: Res<ThermalConfig>,
    exp_cfg: Res<ExpansionConfig>,
    comm: Res<CommResource>,
) {
    assert_eq!(
        comm.size(),
        1,
        "pd_thermal_expansion is a single-process validation example"
    );
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("setup_timestep_and_temperature");
    let mut th = registry.expect_mut::<PeriThermalAtom>("setup_timestep_and_temperature");
    let t_ref = thermal_cfg.reference_temperature();

    for i in 0..nlocal {
        let x_rel = pd.ref_pos[i][0] - exp_cfg.min[0];
        let dt_local = match exp_cfg.case {
            ExpansionCase::LinearGradientBar => exp_cfg.dt_uniform + exp_cfg.dt_grad * x_rel,
            ExpansionCase::FreeBlock
            | ExpansionCase::ClampedBar
            | ExpansionCase::Constrained3d => exp_cfg.dt_uniform,
        };
        th.temperature[i] = t_ref + dt_local;
    }
}

fn family_ready(registry: &AtomDataRegistry, model: ModelKind, nlocal: usize) -> bool {
    match model {
        ModelKind::Bond => {
            let pd = registry.expect::<PeriAtom>("family_ready");
            pd.n0.iter().take(nlocal).any(|&n| n > 0.0)
        }
        ModelKind::State => {
            let st = registry.expect::<PeriStateAtom>("family_ready");
            st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0)
        }
    }
}

/// Enforces Dirichlet displacement boundary conditions after `InitialIntegration`
/// (once the reference family has been built).
fn apply_kinematics(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    thermal_cfg: Res<ThermalConfig>,
    exp_cfg: Res<ExpansionConfig>,
    model: Res<ActiveModel>,
    mut diag: ResMut<RunDiagnostics>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !family_ready(&registry, model.0, nlocal) {
        return;
    }
    diag.started = true;
    let pd = registry.expect::<PeriAtom>("apply_kinematics");

    match exp_cfg.case {
        ExpansionCase::FreeBlock => {
            // Traction-free on all 6 faces; no kinematic constraints.
        }
        ExpansionCase::ClampedBar => {
            for i in 0..nlocal {
                let x0 = pd.ref_pos[i][0];
                if x0 < exp_cfg.min[0] + exp_cfg.collar || x0 > exp_cfg.max[0] - exp_cfg.collar {
                    atoms.pos[i][0] = x0 as Real;
                    atoms.vel[i][0] = 0.0;
                }
            }
        }
        ExpansionCase::LinearGradientBar => {
            let alpha = thermal_cfg.thermal_expansion;
            let yc = 0.5 * (exp_cfg.min[1] + exp_cfg.max[1]);
            let zc = 0.5 * (exp_cfg.min[2] + exp_cfg.max[2]);
            for i in 0..nlocal {
                let x0 = pd.ref_pos[i][0];
                if x0 < exp_cfg.min[0] + exp_cfg.collar {
                    let xr = x0 - exp_cfg.min[0];
                    let yr = pd.ref_pos[i][1] - yc;
                    let zr = pd.ref_pos[i][2] - zc;
                    // Exact 3D stress-free compatible axial displacement in the
                    // left Dirichlet collar; lateral DOFs remain free.
                    let ux = alpha
                        * (exp_cfg.dt_uniform * xr
                            + 0.5 * exp_cfg.dt_grad * (xr * xr - yr * yr - zr * zr));
                    atoms.pos[i][0] = (x0 + ux) as Real;
                    atoms.vel[i][0] = 0.0;
                }
            }
        }
        ExpansionCase::Constrained3d => {
            for i in 0..nlocal {
                let r = pd.ref_pos[i];
                atoms.pos[i] = [r[0] as Real, r[1] as Real, r[2] as Real];
                atoms.vel[i] = [0.0; 3];
            }
        }
    }
}

/// Records collar reactions and interior force residuals before zeroing force
/// and velocity on constrained degrees of freedom.
fn record_and_clamp_forces(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    exp_cfg: Res<ExpansionConfig>,
    mut diag: ResMut<RunDiagnostics>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !diag.started {
        return;
    }
    let pd = registry.expect::<PeriAtom>("record_and_clamp_forces");
    let delta = table.horizon;

    match exp_cfg.case {
        ExpansionCase::FreeBlock => {}
        ExpansionCase::ClampedBar => {
            let mut left = 0.0f64;
            let mut right = 0.0f64;
            for i in 0..nlocal {
                let x0 = pd.ref_pos[i][0];
                if x0 < exp_cfg.min[0] + exp_cfg.collar {
                    left += atoms.force[i][0] as f64;
                    atoms.force[i][0] = 0.0;
                    atoms.vel[i][0] = 0.0;
                } else if x0 > exp_cfg.max[0] - exp_cfg.collar {
                    right += atoms.force[i][0] as f64;
                    atoms.force[i][0] = 0.0;
                    atoms.vel[i][0] = 0.0;
                }
            }
            diag.reaction_left = left;
            diag.reaction_right = right;
        }
        ExpansionCase::LinearGradientBar => {
            let mut left = 0.0f64;
            for i in 0..nlocal {
                let x0 = pd.ref_pos[i][0];
                if x0 < exp_cfg.min[0] + exp_cfg.collar {
                    left += atoms.force[i][0] as f64;
                    atoms.force[i][0] = 0.0;
                    atoms.vel[i][0] = 0.0;
                }
            }
            diag.reaction_left = left;
            diag.reaction_right = 0.0;
        }
        ExpansionCase::Constrained3d => {
            let dx = cell_spacing(pd.volume[0]);
            // Deep-interior margin: both point `i` and all of its neighbors `j`
            // within `delta + 0.5*dx` have complete families.
            let margin = 2.0 * delta + dx;
            let mut left = 0.0f64;
            let mut right = 0.0f64;
            let mut max_int_f = 0.0f64;
            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let f = atoms.force[i];
                if p[0] < exp_cfg.min[0] + exp_cfg.collar {
                    left += f[0] as f64;
                } else if p[0] > exp_cfg.max[0] - exp_cfg.collar {
                    right += f[0] as f64;
                }
                let inside = (0..3)
                    .all(|a| p[a] >= exp_cfg.min[a] + margin && p[a] <= exp_cfg.max[a] - margin);
                if inside {
                    let fm = ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64).sqrt();
                    max_int_f = max_int_f.max(fm);
                }
                atoms.force[i] = [0.0; 3];
                atoms.vel[i] = [0.0; 3];
            }
            diag.reaction_left = left;
            diag.reaction_right = right;
            diag.max_interior_force = max_int_f;
        }
    }
}

/// Quenched-dynamics ("quickmin") damping and end-of-run measurements.
#[allow(clippy::too_many_arguments)]
fn quickmin_and_report(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    thermal_cfg: Res<ThermalConfig>,
    exp_cfg: Res<ExpansionConfig>,
    model: Res<ActiveModel>,
    diag: Res<RunDiagnostics>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !diag.started {
        return;
    }

    if exp_cfg.case != ExpansionCase::Constrained3d {
        for i in 0..nlocal {
            let f = atoms.force[i];
            let v = atoms.vel[i];
            let p = (f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) as f64;
            if p < 0.0 {
                atoms.vel[i] = [0.0; 3];
            }
        }
        // Remove any tiny rigid-body drift velocity in the unconstrained block.
        if exp_cfg.case == ExpansionCase::FreeBlock {
            let mut vmean = [0.0f64; 3];
            for i in 0..nlocal {
                for a in 0..3 {
                    vmean[a] += atoms.vel[i][a] as f64;
                }
            }
            let inv_n = 1.0 / (nlocal as f64);
            for vm in &mut vmean {
                *vm *= inv_n;
            }
            for i in 0..nlocal {
                for a in 0..3 {
                    atoms.vel[i][a] -= vmean[a] as Real;
                }
            }
        }
    }

    let step = run_state.total_cycle;
    let last = step + 1 >= run_config.current_stage(0).steps as usize;
    if !step.is_multiple_of(exp_cfg.report_every.max(1)) && !last {
        return;
    }

    let pd = registry.expect::<PeriAtom>("quickmin_and_report");
    let mat = &table.materials[0];
    let delta = table.horizon;
    let dx = cell_spacing(pd.volume[0]);
    let alpha = thermal_cfg.thermal_expansion;
    let dt_scale = exp_cfg.dt_uniform.abs().max(
        (exp_cfg.dt_uniform + exp_cfg.dt_grad * (exp_cfg.max[0] - exp_cfg.min[0])).abs(),
    );
    let f_ref = (mat.youngs_mod * alpha * dt_scale * dx * dx).max(1.0e-30);

    let mut resid = 0.0f64;
    let mut ke = 0.0f64;
    for i in 0..nlocal {
        let v = atoms.vel[i];
        ke += 0.5
            * atoms.mass[i] as f64
            * ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64);
        let f = atoms.force[i];
        let fm = ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) as f64).sqrt();
        resid = resid.max(fm);
    }
    let resid_rel = resid / f_ref;
    println!("RELAX step={step} ke={ke:.6e} resid_rel={resid_rel:.6e}");

    if !last {
        return;
    }

    let th = registry.expect::<PeriThermalAtom>("quickmin_and_report");
    let bond_store = registry.expect::<BondStore>("quickmin_and_report");
    let map = ThermalTagIndex::build(&atoms);

    // Helper closure to evaluate per-point thermoelastic virial stress.
    let virial_at = |i: usize| -> [f64; 6] {
        match model.0 {
            ModelKind::Bond => bond_thermo_virial_stress_on_point(
                i,
                &atoms,
                &pd,
                &th,
                &bond_store,
                &table,
                &thermal_cfg,
                &map,
            ),
            ModelKind::State => {
                let st = registry.expect::<PeriStateAtom>("quickmin_and_report");
                state_thermo_virial_stress_on_point(
                    i,
                    &atoms,
                    &pd,
                    &st,
                    &th,
                    &bond_store,
                    &table,
                    &state_cfg,
                    &thermal_cfg,
                    &map,
                )
            }
        }
    };

    let l_x = exp_cfg.max[0] - exp_cfg.min[0];
    let l_y = exp_cfg.max[1] - exp_cfg.min[1];
    let l_z = exp_cfg.max[2] - exp_cfg.min[2];
    let area = l_y * l_z;
    let xc = 0.5 * (exp_cfg.min[0] + exp_cfg.max[0]);
    let yc = 0.5 * (exp_cfg.min[1] + exp_cfg.max[1]);
    let zc = 0.5 * (exp_cfg.min[2] + exp_cfg.max[2]);

    println!(
        "RESULT model={} case={} npoints={} dx={:.17e} delta={:.17e} m_ratio={:.6} steps={}",
        model.0.as_str(),
        exp_cfg.case.as_str(),
        nlocal,
        dx,
        delta,
        delta / dx,
        step
    );
    println!(
        "RESULT E_in={:.17e} nu_in={:.17e} alpha={:.17e} dt_uniform={:.17e} dt_grad={:.17e} L={:.17e} W={:.17e}",
        mat.youngs_mod, mat.poisson_ratio, alpha, exp_cfg.dt_uniform, exp_cfg.dt_grad, l_x, l_y
    );
    println!("RESULT resid_rel={resid_rel:.17e} ke={ke:.17e}");

    match exp_cfg.case {
        ExpansionCase::FreeBlock => {
            // Mean displacement (should be ~0 by symmetry)
            let mut umean = [0.0f64; 3];
            for i in 0..nlocal {
                for a in 0..3 {
                    umean[a] += atoms.pos[i][a] as f64 - pd.ref_pos[i][a];
                }
            }
            for um in &mut umean {
                *um /= nlocal as f64;
            }

            let center = [xc, yc, zc];
            let eps_ref = alpha * exp_cfg.dt_uniform;
            let mut l2_num = 0.0f64;
            let mut l2_den = 0.0f64;
            let mut linf_num = 0.0f64;
            let mut linf_den = 0.0f64;
            let mut s_dd = [0.0f64; 3];
            let mut s_ud = [0.0f64; 3];
            let mut max_sig = 0.0f64;
            let mut n_int = 0usize;
            let margin = delta + 0.5 * dx;

            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let mut e2 = 0.0;
                let mut a2 = 0.0;
                for a in 0..3 {
                    let d = p[a] - center[a];
                    let u = (atoms.pos[i][a] as f64 - p[a]) - umean[a];
                    let ua = eps_ref * d;
                    e2 += (u - ua) * (u - ua);
                    a2 += ua * ua;
                    s_dd[a] += d * d;
                    s_ud[a] += u * d;
                }
                l2_num += e2;
                l2_den += a2;
                linf_num = linf_num.max(e2.sqrt());
                linf_den = linf_den.max(a2.sqrt());

                let inside = (0..3)
                    .all(|a| p[a] >= exp_cfg.min[a] + margin && p[a] <= exp_cfg.max[a] - margin);
                if inside {
                    n_int += 1;
                    let sig = virial_at(i);
                    for s in sig {
                        max_sig = max_sig.max(s.abs());
                    }
                }
            }
            let eps_xx = s_ud[0] / s_dd[0];
            let eps_yy = s_ud[1] / s_dd[1];
            let eps_zz = s_ud[2] / s_dd[2];
            let l2_rel = (l2_num / l2_den).sqrt();
            let linf_rel = linf_num / linf_den;
            println!(
                "FREE_BLOCK n_int={n_int} eps_xx={eps_xx:.17e} eps_yy={eps_yy:.17e} eps_zz={eps_zz:.17e} u_l2_rel={l2_rel:.17e} u_linf_rel={linf_rel:.17e} max_int_stress={max_sig:.17e}"
            );
        }
        ExpansionCase::ClampedBar => {
            // Heating produces compressive axial stress (negative):
            // bar pushes left collar in -x (reaction_left < 0) and right collar in +x (reaction_right > 0).
            let sig_xx_left = diag.reaction_left / area;
            let sig_xx_right = -diag.reaction_right / area;
            let sig_xx_collar = 0.5 * (sig_xx_left + sig_xx_right);

            // Mid-span band clear of end collars for lateral strain & interior stress.
            let x_band = (0.25 * l_x).max(2.0 * delta);
            let mut syy = 0.0f64;
            let mut suy = 0.0f64;
            let mut szz = 0.0f64;
            let mut suz = 0.0f64;
            let mut max_ux_mid = 0.0f64;
            let mut sig_sum = [0.0f64; 6];
            let mut n_band = 0usize;
            let mut n_int = 0usize;
            let lat_margin = delta + 0.5 * dx;

            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                if (p[0] - xc).abs() > x_band {
                    continue;
                }
                n_band += 1;
                let ux = atoms.pos[i][0] as f64 - p[0];
                let uy = atoms.pos[i][1] as f64 - p[1];
                let uz = atoms.pos[i][2] as f64 - p[2];
                max_ux_mid = max_ux_mid.max(ux.abs());
                let dy = p[1] - yc;
                let dz = p[2] - zc;
                syy += dy * dy;
                suy += uy * dy;
                szz += dz * dz;
                suz += uz * dz;

                let inside_lat = p[1] >= exp_cfg.min[1] + lat_margin
                    && p[1] <= exp_cfg.max[1] - lat_margin
                    && p[2] >= exp_cfg.min[2] + lat_margin
                    && p[2] <= exp_cfg.max[2] - lat_margin;
                if inside_lat {
                    n_int += 1;
                    let sig = virial_at(i);
                    for k in 0..6 {
                        sig_sum[k] += sig[k];
                    }
                }
            }
            let eps_yy = suy / syy;
            let eps_zz = suz / szz;
            let eps_lat = 0.5 * (eps_yy + eps_zz);
            let mut sig_int = [0.0f64; 6];
            if n_int > 0 {
                for k in 0..6 {
                    sig_int[k] = sig_sum[k] / (n_int as f64);
                }
            }
            println!(
                "CLAMPED_BAR n_band={n_band} n_int={n_int} sig_xx_left={sig_xx_left:.17e} sig_xx_right={sig_xx_right:.17e} sig_xx_collar={sig_xx_collar:.17e} sig_xx_int={:.17e} sig_yy_int={:.17e} sig_zz_int={:.17e} eps_yy={eps_yy:.17e} eps_zz={eps_zz:.17e} eps_lat={eps_lat:.17e} max_ux_mid={max_ux_mid:.17e}",
                sig_int[0], sig_int[1], sig_int[2]
            );
        }
        ExpansionCase::LinearGradientBar => {
            // Measure centerline u_x(x) for x >= min[0] + collar + delta
            let x_start = exp_cfg.min[0] + exp_cfg.collar;
            let mut l2_num = 0.0f64;
            let mut l2_den = 0.0f64;
            let mut linf_num = 0.0f64;
            let mut linf_den = 0.0f64;
            let mut tip_x = f64::NEG_INFINITY;
            let mut tip_u = 0.0f64;
            let mut tip_u_ref = 0.0f64;
            let mut n_center = 0usize;

            // Mid-span axial strain regression and stress
            let x_mid = xc;
            let mut sx = 0.0f64;
            let mut su = 0.0f64;
            let mut sxx = 0.0f64;
            let mut sxu = 0.0f64;
            let mut n_mid = 0usize;
            let mut sig_xx_mid_sum = 0.0f64;
            let mut n_sig = 0usize;
            let lat_margin = delta + 0.5 * dx;

            for i in 0..nlocal {
                let p = pd.ref_pos[i];
                let xr = p[0] - exp_cfg.min[0];
                let ux = atoms.pos[i][0] as f64 - p[0];

                // Centerline points (within one cell of y_c, z_c)
                if p[0] >= x_start && (p[1] - yc).abs() <= dx && (p[2] - zc).abs() <= dx {
                    let ua = alpha * (exp_cfg.dt_uniform * xr + 0.5 * exp_cfg.dt_grad * xr * xr);
                    let err = (ux - ua).abs();
                    l2_num += err * err;
                    l2_den += ua * ua;
                    linf_num = linf_num.max(err);
                    linf_den = linf_den.max(ua.abs());
                    n_center += 1;
                    if xr > tip_x {
                        tip_x = xr;
                        tip_u = ux;
                        tip_u_ref = ua;
                    }
                    if (p[0] - x_mid).abs() <= 0.2 * l_x {
                        sx += xr;
                        su += ux;
                        sxx += xr * xr;
                        sxu += xr * ux;
                        n_mid += 1;
                    }
                }

                // Interior mid-span virial stress
                if (p[0] - x_mid).abs() <= 0.2 * l_x
                    && p[1] >= exp_cfg.min[1] + lat_margin
                    && p[1] <= exp_cfg.max[1] - lat_margin
                    && p[2] >= exp_cfg.min[2] + lat_margin
                    && p[2] <= exp_cfg.max[2] - lat_margin
                {
                    let sig = virial_at(i);
                    sig_xx_mid_sum += sig[0];
                    n_sig += 1;
                }
            }
            let l2_rel = (l2_num / l2_den).sqrt();
            let linf_rel = linf_num / linf_den;
            let eps_xx_mid = if n_mid >= 2 {
                let n_f = n_mid as f64;
                (n_f * sxu - sx * su) / (n_f * sxx - sx * sx)
            } else {
                f64::NAN
            };
            let sig_xx_mid = if n_sig > 0 {
                sig_xx_mid_sum / (n_sig as f64)
            } else {
                0.0
            };
            let reaction_left_stress = diag.reaction_left / area;
            println!(
                "LINEAR_GRADIENT_BAR n_center={n_center} n_sig={n_sig} u_l2_rel={l2_rel:.17e} u_linf_rel={linf_rel:.17e} tip_x={tip_x:.17e} tip_u={tip_u:.17e} tip_u_ref={tip_u_ref:.17e} eps_xx_mid={eps_xx_mid:.17e} sig_xx_mid={sig_xx_mid:.17e} reaction_left_stress={reaction_left_stress:.17e}"
            );
        }
        ExpansionCase::Constrained3d => {
            let margin = 2.0 * delta + dx;
            let mut sig_sum = [0.0f64; 6];
            let mut n_int = 0usize;
            for (i, &p) in pd.ref_pos.iter().enumerate().take(nlocal) {
                let inside = (0..3)
                    .all(|a| p[a] >= exp_cfg.min[a] + margin && p[a] <= exp_cfg.max[a] - margin);
                if inside {
                    n_int += 1;
                    let sig = virial_at(i);
                    for k in 0..6 {
                        sig_sum[k] += sig[k];
                    }
                }
            }
            let mut sig_int = [0.0f64; 6];
            if n_int > 0 {
                for k in 0..6 {
                    sig_int[k] = sig_sum[k] / (n_int as f64);
                }
            }
            let sig_xx_collar = 0.5 * (diag.reaction_left / area - diag.reaction_right / area);
            let max_int_f_rel = diag.max_interior_force / f_ref;
            println!(
                "CONSTRAINED_3D n_int={n_int} sig_xx={:.17e} sig_yy={:.17e} sig_zz={:.17e} sig_yz={:.17e} sig_xz={:.17e} sig_xy={:.17e} sig_xx_collar={sig_xx_collar:.17e} max_int_f_rel={max_int_f_rel:.17e}",
                sig_int[0], sig_int[1], sig_int[2], sig_int[3], sig_int[4], sig_int[5]
            );
        }
    }

    println!("THERMAL_EXPANSION_DONE");
}
