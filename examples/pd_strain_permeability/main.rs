//! Strain-dependent permeability feedback in a compressed porous column.
//!
//! A 3-D porous column of free axial length `L = x_max - x_min` and lateral
//! cross-section `W × W` is flanked by drained nonlocal Dirichlet collars at
//! `x < x_min` and `x > x_max` (`p = 0`, `fixed_pressure = 1`). The free
//! column starts at uniform excess pore pressure `p_0` and is subjected to a
//! prescribed 1-D uniaxial compressive strain field (`u_y = u_z = 0`):
//!
//! ```text
//! eps_v(x, t) = -alpha(t) * [eps0 + eps1 * sin(pi * (x - x_min) / L)]
//! ```
//!
//! where `alpha(t) = 1` for a statically pre-compressed column (`ramp_time <= 0`)
//! and `alpha(t) = min(1, t / ramp_time)` for a dynamically compressed column.
//!
//! Each step:
//! 1. `apply_compression` updates `atoms.pos` to the prescribed compressed
//!    configuration before `peri_state_dilatation`.
//! 2. `PeriStatePlugin` computes the per-point dilatation `theta_i` from the
//!    deformed lattice positions.
//! 3. `PeriPoroPlugin::poro_update_mobility` evaluates the configured
//!    `PermeabilityLaw` (`constant`, `kozeny_carman`, or `exponential`) at
//!    `theta_i` and updates the per-point Darcy micro-mobility `c_i`.
//! 4. `PeriPoroPlugin::poro_darcy_update` advances the pore pressure via
//!    explicit nonlocal Darcy diffusion with harmonic-mean bond mobility
//!    `c_ij = 2 c_i c_j / (c_i + c_j)`.
//!
//! Centerline histories and final axial profiles of `p(x)`, `theta(x)`, and
//! `k_eff(x)` are printed for independent comparison against a 1-D implicit
//! finite-difference reference in `verify.py`.
//!
//! ```bash
//! cargo run --release --example pd_strain_permeability --no-default-features \
//!   --features precision-double -- examples/pd_strain_permeability/config.toml
//! ```

use std::collections::HashMap;

use peri_core::prelude::*;
use peri_poro::darcy;
use peri_poro::{compute_stable_dt, PeriPoroAtom, PeriPoroPlugin, PermeabilityLaw, PoroConfig};
use serde::Deserialize;

/// The `[column]` configuration section: free-column bounds, compression
/// profile, and diagnostic cadence.
#[derive(Deserialize, Clone, Copy, Debug)]
struct ColumnConfig {
    /// Start of the free (undrained-boundary-free) column along x [m].
    /// Points with `ref_pos[0] < x_min` form the left drained collar (`p = 0`).
    x_min: f64,
    /// End of the free column along x [m].
    /// Points with `ref_pos[0] > x_max` form the right drained collar (`p = 0`).
    x_max: f64,
    /// Lateral box lower corner `[y_min, z_min]` [m], used to locate the
    /// interior centerline `(y_c, z_c)`.
    lateral_min: [f64; 2],
    /// Lateral box upper corner `[y_max, z_max]` [m].
    lateral_max: [f64; 2],
    /// Uniform compressive strain magnitude `eps0 >= 0` (applied as `-eps0`).
    eps0: f64,
    /// Sinusoidal compressive strain amplitude `eps1 >= 0` peaking at mid-span.
    eps1: f64,
    /// Linear ramp duration [s]. Values `<= 0` apply full compression from t = 0.
    ramp_time: f64,
    /// Steps between `HISTORY` diagnostic lines.
    report_every: usize,
}

impl Default for ColumnConfig {
    fn default() -> Self {
        Self {
            x_min: 0.0,
            x_max: 0.024,
            lateral_min: [0.0, 0.0],
            lateral_max: [0.023, 0.023],
            eps0: 0.02,
            eps1: 0.06,
            ramp_time: 0.0,
            report_every: 20,
        }
    }
}

#[derive(Default)]
struct ColumnDiagnostics {
    dt_crit_initial: f64,
    printed_config: bool,
    /// `(collar_tag, interior_mirror_tag, sign)` tuples for the
    /// Oterkus-Madenci-Agwai (2014) nonlocal boundary conditions:
    /// - odd reflection (`sign = -1.0`) across the drained axial faces `x_min`, `x_max`
    /// - even reflection (`sign = +1.0`) across the impermeable lateral faces `y`, `z`.
    mirror_pairs: Vec<(u32, u32, f64)>,
}

/// C^1-continuous axial displacement `u_x(x, alpha)` whose derivative in
/// `[x_min, x_max]` is `-alpha * (eps0 + eps1 * sin(pi * (x - x_min) / L))`
/// and `-alpha * eps0` in both drained collars.
#[inline]
fn axial_displacement(x0: f64, col: &ColumnConfig, alpha: f64) -> f64 {
    let l = col.x_max - col.x_min;
    let s = x0 - col.x_min;
    if s < 0.0 {
        -alpha * col.eps0 * s
    } else if s <= l {
        alpha * (-col.eps0 * s + (col.eps1 * l / std::f64::consts::PI) * ((std::f64::consts::PI * s / l).cos() - 1.0))
    } else {
        alpha * (-col.eps0 * s - 2.0 * col.eps1 * l / std::f64::consts::PI)
    }
}

/// Ramp factor `alpha(t)` in `[0, 1]`.
#[inline]
fn ramp_factor(t: f64, ramp_time: f64) -> f64 {
    if ramp_time <= 0.0 {
        1.0
    } else {
        (t / ramp_time).clamp(0.0, 1.0)
    }
}

fn law_name(law: PermeabilityLaw) -> &'static str {
    match law {
        PermeabilityLaw::Constant { .. } => "constant",
        PermeabilityLaw::KozenyCarman { .. } => "kozeny_carman",
        PermeabilityLaw::Exponential { .. } => "exponential",
    }
}

fn law_k0(law: PermeabilityLaw) -> f64 {
    match law {
        PermeabilityLaw::Constant { k0 }
        | PermeabilityLaw::KozenyCarman { k0, .. }
        | PermeabilityLaw::Exponential { k0, .. } => k0,
    }
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriStatePlugin)
        .add_plugins(PeriPoroPlugin);

    let col = Config::load::<ColumnConfig>(&mut app, "column");
    assert!(col.x_max > col.x_min, "[column] x_max must be > x_min");
    assert!(col.eps0 >= 0.0 && col.eps1 >= 0.0, "[column] eps0 and eps1 must be non-negative");
    assert!(col.report_every > 0, "[column] report_every must be > 0");
    app.add_resource(ColumnDiagnostics::default());
    let _ = col;

    app.add_setup_system(
        setup_column.after("peri_poro_init"),
        ScheduleSetupSet::PostSetup,
    );
    app.add_update_system(
        apply_compression.before("peri_state_dilatation"),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(
        enforce_mirror_dirichlet.after("peri_poro_darcy"),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(report_column, ParticleSimScheduleSet::PostFinalIntegration);
    app.start();
}

/// Sets `atoms.dt` from `[run]`, builds exact mirror pairs across `x_min` and
/// `x_max`, and installs the Oterkus-Madenci-Agwai (2014) odd-reflection
/// nonlocal Dirichlet condition (`p = 0` at `x_min` and `x_max`) on the collars.
fn setup_column(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    run_config: Res<RunConfig>,
    col: Res<ColumnConfig>,
    mut diag: ResMut<ColumnDiagnostics>,
) {
    let dt = run_config.current_stage(0).dt;
    if dt > 0.0 {
        atoms.dt = dt;
    }

    let pd = registry.expect::<PeriAtom>("setup_column");
    let mut poro = registry.expect_mut::<PeriPoroAtom>("setup_column");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let dx = cell_spacing(pd.volume[0]);
    let cell_key = |r: [f64; 3]| -> (i64, i64, i64) {
        (
            ((r[0] - col.x_min) / dx - 0.5).round() as i64,
            ((r[1] - col.lateral_min[0]) / dx - 0.5).round() as i64,
            ((r[2] - col.lateral_min[1]) / dx - 0.5).round() as i64,
        )
    };

    let mut grid: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nlocal);
    for (i, &r) in pd.ref_pos.iter().enumerate().take(nlocal) {
        grid.insert(cell_key(r), i);
    }

    diag.mirror_pairs.clear();
    for i in 0..nlocal {
        let r = pd.ref_pos[i];
        let mut x_m = r[0];
        let mut y_m = r[1];
        let mut z_m = r[2];
        let mut sign = 1.0;
        let mut is_collar = false;

        if r[0] < col.x_min {
            x_m = 2.0 * col.x_min - r[0];
            sign = -sign;
            is_collar = true;
        } else if r[0] > col.x_max {
            x_m = 2.0 * col.x_max - r[0];
            sign = -sign;
            is_collar = true;
        }
        if r[1] < col.lateral_min[0] {
            y_m = 2.0 * col.lateral_min[0] - r[1];
            is_collar = true;
        } else if r[1] > col.lateral_max[0] {
            y_m = 2.0 * col.lateral_max[0] - r[1];
            is_collar = true;
        }
        if r[2] < col.lateral_min[1] {
            z_m = 2.0 * col.lateral_min[1] - r[2];
            is_collar = true;
        } else if r[2] > col.lateral_max[1] {
            z_m = 2.0 * col.lateral_max[1] - r[2];
            is_collar = true;
        }

        if is_collar {
            poro.fixed_pressure[i] = 1.0;
            let key = cell_key([x_m, y_m, z_m]);
            if let Some(&mirror_i) = grid.get(&key) {
                diag.mirror_pairs.push((atoms.tag[i], atoms.tag[mirror_i], sign));
                poro.pore_pressure[i] = sign * poro.pore_pressure[mirror_i];
            } else {
                poro.pore_pressure[i] = 0.0;
            }
        }
    }
}

/// Refreshes the nonlocal boundary collar pressures (`-p_mirror` on drained
/// axial collars, `+p_mirror` on impermeable lateral collars) after each
/// explicit Darcy step.
fn enforce_mirror_dirichlet(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    diag: Res<ColumnDiagnostics>,
) {
    let mut poro = registry.expect_mut::<PeriPoroAtom>("enforce_mirror_dirichlet");
    let map = tag_index_map(&atoms);
    for &(collar_tag, mirror_tag, sign) in &diag.mirror_pairs {
        if let (Some(ci), Some(mi)) = (map.get(collar_tag), map.get(mirror_tag)) {
            poro.pore_pressure[ci] = sign * poro.pore_pressure[mi];
        }
    }
}

/// Applies the prescribed 1-D uniaxial compression field before dilatation and
/// permeability are evaluated.
fn apply_compression(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    col: Res<ColumnConfig>,
    run_state: Res<RunState>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_compression");
    // Evaluate the ramp at the step midpoint t = (step + 0.5) * dt so the
    // time-varying mobility matches a midpoint-evaluated reference.
    let t_mid = (run_state.total_cycle as f64 + 0.5) * atoms.dt;
    let alpha = ramp_factor(t_mid, col.ramp_time);
    for i in 0..nlocal {
        let x0 = pd.ref_pos[i][0];
        atoms.pos[i][0] = (x0 + axial_displacement(x0, &col, alpha)) as Real;
        atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
        atoms.pos[i][2] = pd.ref_pos[i][2] as Real;
    }
}

/// Reports centerline pressure/permeability history and final axial profiles.
#[allow(clippy::too_many_arguments)]
fn report_column(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    poro_cfg: Res<PoroConfig>,
    col: Res<ColumnConfig>,
    run_state: Res<RunState>,
    run_config: Res<RunConfig>,
    mut diag: ResMut<ColumnDiagnostics>,
) {
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("report_column");
    let st = registry.expect::<PeriStateAtom>("report_column");
    let poro = registry.expect::<PeriPoroAtom>("report_column");
    let bond_store = registry.expect::<BondStore>("report_column");

    let dx = cell_spacing(pd.volume[0]);
    let delta = table.horizon;
    let l = col.x_max - col.x_min;
    let w_y = col.lateral_max[0] - col.lateral_min[0];
    let w_z = col.lateral_max[1] - col.lateral_min[1];
    let yc = 0.5 * (col.lateral_min[0] + col.lateral_max[0]);
    let zc = 0.5 * (col.lateral_min[1] + col.lateral_max[1]);
    let xc = 0.5 * (col.x_min + col.x_max);

    let step = run_state.total_cycle;
    let steps = run_config.current_stage(0).steps as usize;
    let t_now = (step + 1) as f64 * atoms.dt;

    if !diag.printed_config {
        let map = tag_index_map(&atoms);
        let dt_crit = compute_stable_dt(&atoms, &pd, &poro, &bond_store, &table, &state_cfg, &map);
        diag.dt_crit_initial = dt_crit;
        diag.printed_config = true;
        println!(
            "CONFIG L={l:.17e} W_y={w_y:.17e} W_z={w_z:.17e} dx={dx:.17e} delta={delta:.17e} \
             m_ratio={:.6} dt={:.17e} dt_crit={dt_crit:.17e} steps={steps} t_end={:.17e} \
             eps0={:.17e} eps1={:.17e} ramp_time={:.17e} law={} k0={:.17e} mu={:.17e} \
             storage={:.17e} p0={:.17e}",
            delta / dx,
            atoms.dt,
            steps as f64 * atoms.dt,
            col.eps0,
            col.eps1,
            col.ramp_time,
            law_name(poro_cfg.permeability),
            law_k0(poro_cfg.permeability),
            poro_cfg.viscosity,
            poro_cfg.storage,
            poro_cfg.initial_pressure,
        );
    }

    let last = step + 1 >= steps;
    if !(step + 1).is_multiple_of(col.report_every) && !last {
        return;
    }

    // Collect centerline points in the free column [x_min, x_max].
    let half_dx = 0.5001 * dx;
    let mut centerline: Vec<(f64, usize)> = Vec::new();
    for (i, &r) in pd.ref_pos.iter().enumerate().take(nlocal) {
        if r[0] < col.x_min || r[0] > col.x_max {
            continue;
        }
        if (r[1] - yc).abs() <= half_dx && (r[2] - zc).abs() <= half_dx {
            centerline.push((r[0] - col.x_min, i));
        }
    }
    centerline.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    // Mid-column centerline average (closest point(s) to xc).
    let mut min_dist = f64::INFINITY;
    for &(_, i) in &centerline {
        min_dist = min_dist.min((pd.ref_pos[i][0] - xc).abs());
    }
    let (mut p_mid_sum, mut th_mid_sum, mut k_mid_sum, mut mid_cnt) = (0.0, 0.0, 0.0, 0usize);
    let c_unit = darcy::micro_mobility(1.0, poro_cfg.viscosity, delta, poro_cfg.dim);
    for &(_, i) in &centerline {
        if (pd.ref_pos[i][0] - xc).abs() <= min_dist + 1.0e-9 * dx {
            p_mid_sum += poro.pore_pressure[i];
            th_mid_sum += st.theta[i];
            k_mid_sum += poro.mobility[i] / c_unit;
            mid_cnt += 1;
        }
    }
    let p_mid = p_mid_sum / mid_cnt as f64;
    let theta_mid = th_mid_sum / mid_cnt as f64;
    let k_mid = k_mid_sum / mid_cnt as f64;

    println!(
        "HISTORY step={} t={t_now:.17e} p_mid={p_mid:.17e} theta_mid={theta_mid:.17e} k_mid={k_mid:.17e}",
        step + 1
    );

    if last {
        let mut max_mob_rel_err = 0.0f64;
        for &(x_rel, i) in &centerline {
            let expected_k = poro_cfg.permeability.eval(st.theta[i]);
            let expected_c = darcy::micro_mobility(expected_k, poro_cfg.viscosity, delta, poro_cfg.dim);
            let rel_err = if expected_c > 0.0 {
                (poro.mobility[i] - expected_c).abs() / expected_c
            } else {
                poro.mobility[i].abs()
            };
            max_mob_rel_err = max_mob_rel_err.max(rel_err);
            let k_eff = poro.mobility[i] / c_unit;
            println!(
                "PROFILE x={x_rel:.17e} p={:.17e} theta={:.17e} mobility={:.17e} k_eff={k_eff:.17e}",
                poro.pore_pressure[i], st.theta[i], poro.mobility[i]
            );
        }
        println!(
            "SUMMARY npoints={nlocal} n_centerline={} p_mid={p_mid:.17e} theta_mid={theta_mid:.17e} \
             k_mid={k_mid:.17e} max_mob_rel_err={max_mob_rel_err:.17e} dt_crit={:.17e}",
            centerline.len(),
            diag.dt_crit_initial,
        );
        println!("STRAIN_PERMEABILITY_DONE");
    }
}
