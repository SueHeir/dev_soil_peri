//! Anisotropic peridynamics validation driver covering:
//! 1. 5-constant transversely isotropic correspondence (`peri_corr`) stiffness
//!    recovery and rotated-axis response (`mode = "corr_stiffness"`).
//! 2. Spatially varying per-point direction field `d(X)` in both `peri_corr`
//!    (`mode = "corr_varying_field"`) and `peri_aniso` (`mode = "aniso_varying_field"`).
//! 3. Dynamic elastic plane-wave speeds along, across, and oblique to the
//!    symmetry axis in both `peri_corr` (`mode = "corr_wave"`) and `peri_aniso`
//!    (`mode = "aniso_wave"`).
//!
//! ```bash
//! cargo run --release --example pd_anisotropic_response --no-default-features \
//!   --features precision-double -- examples/pd_anisotropic_response/config.toml
//! ```

use std::collections::HashMap;
use std::f64::consts::PI;

use peri_core::peri_aniso::{
    aniso_direction_ghost_sync, aniso_force_on_point_with_directions,
    aniso_strain_energy_density_on_point_with_directions, set_direction_field, AnisoMaterialTable,
    PeriAnisoAtom, PeriAnisoDataPlugin, PeriAnisoPlugin,
};
use peri_core::prelude::*;
use peri_corr::tensor::{frob, sub, Mat3};
use peri_corr::{
    compute_kinematics_and_stress, corr_force_on_point, corr_ghost_sync, flat_to_mat3,
    normalise_direction, set_corr_direction_field, tag_index_map as corr_tag_index_map, CorrConfig,
    PeriCorrAtom, PeriCorrDataPlugin, PeriCorrPlugin,
};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct AnisoResponseConfig {
    /// "corr_stiffness" | "corr_varying_field" | "aniso_varying_field" | "corr_wave" | "aniso_wave"
    #[serde(default = "default_mode")]
    mode: String,
    /// Strain amplitude for affine patch tests.
    #[serde(default = "default_patch_eps")]
    patch_eps: f64,
    /// Standing-wave displacement amplitude [m].
    #[serde(default = "default_wave_amp")]
    wave_amp: f64,
    /// Standing-wave polarisation vector [px, py, pz] (normalised internally).
    #[serde(default = "default_pol")]
    polarisation: [f64; 3],
    /// Integer wavenumber n_x so k = 2*pi*n_x / L_x.
    #[serde(default = "default_wave_mode_x")]
    wave_mode_x: usize,
    /// Steps between wave diagnostic samples.
    #[serde(default = "default_sample_every")]
    sample_every: usize,
}

fn default_mode() -> String {
    "corr_stiffness".to_string()
}
fn default_patch_eps() -> f64 {
    1.0e-6
}
fn default_wave_amp() -> f64 {
    1.0e-7
}
fn default_pol() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}
fn default_wave_mode_x() -> usize {
    1
}
fn default_sample_every() -> usize {
    5
}

impl Default for AnisoResponseConfig {
    fn default() -> Self {
        Self {
            mode: default_mode(),
            patch_eps: default_patch_eps(),
            wave_amp: default_wave_amp(),
            polarisation: default_pol(),
            wave_mode_x: default_wave_mode_x(),
            sample_every: default_sample_every(),
        }
    }
}

#[derive(Default)]
struct DriverState {
    done: bool,
    perturbed: bool,
    vel_compensated: bool,
    init_step: usize,
    total_steps: usize,
    all_finite: bool,
    max_com_vel: f64,
    summary_printed: bool,
}

fn main() {
    // Peek at [aniso_response].mode before building the plugin graph so we wire
    // the exact plugin set needed for the requested mode.
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);

    let cfg = Config::load::<AnisoResponseConfig>(&mut app, "aniso_response");
    app.add_resource(DriverState {
        all_finite: true,
        ..Default::default()
    });

    match cfg.mode.as_str() {
        "corr_stiffness" => {
            app.add_plugins(PeriCorrDataPlugin);
            app.add_update_system(run_corr_stiffness, ParticleSimScheduleSet::PostForce);
        }
        "corr_varying_field" => {
            app.add_plugins(PeriCorrDataPlugin);
            app.add_update_system(run_corr_varying_field, ParticleSimScheduleSet::PostForce);
        }
        "aniso_varying_field" => {
            app.add_plugins(PeriAnisoDataPlugin);
            app.add_update_system(run_aniso_varying_field, ParticleSimScheduleSet::PostForce);
        }
        "corr_wave" => {
            app.add_plugins(VelocityVerletPlugin::new())
                .add_plugins(PeriCorrPlugin);
            app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
            app.add_update_system(
                apply_corr_wave_perturbation
                    .before("peri_corr_kinematics")
                    .label("aniso_resp_perturb"),
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                corr_ghost_sync
                    .after("aniso_resp_perturb")
                    .before("peri_corr_kinematics")
                    .label("aniso_resp_ghost_sync"),
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                compensate_initial_half_kick,
                ParticleSimScheduleSet::PostForce,
            );
            app.add_update_system(
                sample_wave_mode,
                ParticleSimScheduleSet::PostFinalIntegration,
            );
        }
        "aniso_wave" => {
            app.add_plugins(VelocityVerletPlugin::new())
                .add_plugins(PeriAnisoPlugin);
            app.add_setup_system(set_timestep, ScheduleSetupSet::PostSetup);
            app.add_update_system(
                apply_aniso_wave_perturbation.label("aniso_resp_perturb"),
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                aniso_direction_ghost_sync
                    .after("aniso_resp_perturb")
                    .label("aniso_resp_ghost_sync"),
                ParticleSimScheduleSet::PreForce,
            );
            app.add_update_system(
                compensate_initial_half_kick,
                ParticleSimScheduleSet::PostForce,
            );
            app.add_update_system(
                sample_wave_mode,
                ParticleSimScheduleSet::PostFinalIntegration,
            );
        }
        other => panic!("unknown aniso_response.mode '{other}'"),
    }

    app.start();
}

fn set_timestep(
    mut atoms: ResMut<Atom>,
    run_config: Res<RunConfig>,
    mut state: ResMut<DriverState>,
) {
    let stage = run_config.current_stage(0);
    if stage.dt > 0.0 {
        atoms.dt = stage.dt;
    }
    state.total_steps = stage.steps as usize;
}

#[inline]
fn disp_min_image(
    pos: [f64; 3],
    ref_pos: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
) -> [f64; 3] {
    let mut d = [
        pos[0] - ref_pos[0],
        pos[1] - ref_pos[1],
        pos[2] - ref_pos[2],
    ];
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            d[k] -= box_size[k] * (d[k] / box_size[k]).round();
        }
    }
    d
}

fn apply_affine_displacement(atoms: &mut Atom, ref_pos: &[[f64; 3]], grad_u: &Mat3) {
    for i in 0..atoms.len() {
        let x = ref_pos[i];
        for r in 0..3 {
            let u = grad_u[r][0] * x[0] + grad_u[r][1] * x[1] + grad_u[r][2] * x[2];
            atoms.pos[i][r] = (x[r] + u) as Real;
        }
    }
}

// ── Mode 1: Correspondence TI stiffness recovery ─────────────────────────────

#[allow(clippy::too_many_arguments)]
fn run_corr_stiffness(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    corr_cfg: Res<CorrConfig>,
    cfg: Res<AnisoResponseConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut state: ResMut<DriverState>,
) {
    if state.done {
        return;
    }
    assert_eq!(comm.size(), 1, "corr_stiffness mode is single-process");

    let pd = registry.expect::<PeriAtom>("run_corr_stiffness");
    let bond_store = registry.expect::<BondStore>("run_corr_stiffness");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("run_corr_stiffness");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
        return;
    }

    let max_trace = corr
        .shape_trace
        .iter()
        .take(nlocal)
        .copied()
        .fold(0.0_f64, f64::max);
    let is_interior: Vec<bool> = (0..nlocal)
        .map(|i| corr.shape_trace[i] >= 0.999 * max_trace && corr.valid[i] > 0.5)
        .collect();
    let map = corr_tag_index_map(&atoms);
    let deep_interior: Vec<usize> = (0..nlocal)
        .filter(|&i| {
            is_interior[i]
                && bond_store.bonds[i].iter().all(|b| {
                    map.get(b.partner_tag)
                        .is_some_and(|j| j < nlocal && is_interior[j])
                })
        })
        .collect();
    assert!(
        !deep_interior.is_empty(),
        "lattice too small: no deep-interior points found"
    );

    let eps = cfg.patch_eps;
    let unit_modes: [Mat3; 6] = [
        [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, eps]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * eps], [0.0, 0.5 * eps, 0.0]],
        [[0.0, 0.0, 0.5 * eps], [0.0, 0.0, 0.0], [0.5 * eps, 0.0, 0.0]],
        [[0.0, 0.5 * eps, 0.0], [0.5 * eps, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ];

    let mut c_mat = [[0.0_f64; 6]; 6];
    let mut max_f_err = 0.0_f64;
    let mut max_force_res = 0.0_f64;
    let mut max_spatial_spread = 0.0_f64;

    for (col, grad_u) in unit_modes.iter().enumerate() {
        apply_affine_displacement(&mut atoms, &pd.ref_pos, grad_u);
        compute_kinematics_and_stress(
            &atoms, &pd, &mut corr, &bond_store, &table, &corr_cfg, &domain, &map,
        );

        let f_exact: Mat3 = [
            [1.0 + grad_u[0][0], grad_u[0][1], grad_u[0][2]],
            [grad_u[1][0], 1.0 + grad_u[1][1], grad_u[1][2]],
            [grad_u[2][0], grad_u[2][1], 1.0 + grad_u[2][2]],
        ];

        let p_ref = flat_to_mat3(&corr.pk1[deep_interior[0]]);
        c_mat[0][col] = p_ref[0][0] / eps;
        c_mat[1][col] = p_ref[1][1] / eps;
        c_mat[2][col] = p_ref[2][2] / eps;
        c_mat[3][col] = p_ref[1][2] / eps;
        c_mat[4][col] = p_ref[0][2] / eps;
        c_mat[5][col] = p_ref[0][1] / eps;

        for &i in &deep_interior {
            let f_i = flat_to_mat3(&corr.def_grad[i]);
            max_f_err = max_f_err.max(frob(&sub(&f_i, &f_exact)));

            let p_i = flat_to_mat3(&corr.pk1[i]);
            max_spatial_spread = max_spatial_spread.max(frob(&sub(&p_i, &p_ref)) / eps);

            let force = corr_force_on_point(
                i, &atoms, &pd, &corr, &bond_store, &table, &corr_cfg, &domain, &map,
            );
            let fnrm = (force[0] * force[0] + force[1] * force[1] + force[2] * force[2]).sqrt();
            max_force_res = max_force_res.max(fnrm);
        }
    }

    for (r, row) in c_mat.iter().enumerate() {
        println!(
            "CORR_STIFFNESS_ROW {r} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }
    println!(
        "CORR_STIFFNESS_META {} {:.6e} {:.6e} {:.6e}",
        deep_interior.len(),
        max_f_err,
        max_force_res,
        max_spatial_spread
    );
    state.done = true;
}

// ── Mode 2: Spatially varying direction field in peri_corr ───────────────────

#[allow(clippy::too_many_arguments)]
fn run_corr_varying_field(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    corr_cfg: Res<CorrConfig>,
    cfg: Res<AnisoResponseConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut state: ResMut<DriverState>,
) {
    if state.done {
        return;
    }
    assert_eq!(comm.size(), 1, "corr_varying_field mode is single-process");

    let pd = registry.expect::<PeriAtom>("run_corr_varying_field");
    let bond_store = registry.expect::<BondStore>("run_corr_varying_field");
    let mut corr = registry.expect_mut::<PeriCorrAtom>("run_corr_varying_field");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
        return;
    }

    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..nlocal {
        let x = pd.ref_pos[i];
        x_min = x_min.min(x[0]);
        x_max = x_max.max(x[0]);
        y_min = y_min.min(x[1]);
        y_max = y_max.max(x[1]);
        z_min = z_min.min(x[2]);
        z_max = z_max.max(x[2]);
    }
    let y_mid = 0.5 * (y_min + y_max);
    let z_mid = 0.5 * (z_min + z_max);
    let dx = cell_spacing(pd.volume[0]);

    // Prescribe smoothly varying direction field d(x) = [cos(theta(x)), 0, sin(theta(x))]
    set_corr_direction_field(&atoms, &pd, &mut corr, |p| {
        let frac = ((p[0] - x_min) / (x_max - x_min)).clamp(0.0, 1.0);
        let theta = 0.5 * PI * frac;
        [theta.cos(), 0.0, theta.sin()]
    });

    let eps = cfg.patch_eps;
    let grad_u: Mat3 = [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    apply_affine_displacement(&mut atoms, &pd.ref_pos, &grad_u);

    let map = corr_tag_index_map(&atoms);
    compute_kinematics_and_stress(
        &atoms, &pd, &mut corr, &bond_store, &table, &corr_cfg, &domain, &map,
    );

    let max_trace = corr
        .shape_trace
        .iter()
        .take(nlocal)
        .copied()
        .fold(0.0_f64, f64::max);

    let mut pts: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::new();
    for i in 0..nlocal {
        if corr.shape_trace[i] < 0.999 * max_trace || corr.valid[i] <= 0.5 {
            continue;
        }
        let p = pd.ref_pos[i];
        if (p[1] - y_mid).abs() < 0.55 * dx && (p[2] - z_mid).abs() < 0.55 * dx {
            let frac = ((p[0] - x_min) / (x_max - x_min)).clamp(0.0, 1.0);
            let theta_deg = 90.0 * frac;
            let pk = flat_to_mat3(&corr.pk1[i]);
            pts.push((p[0], theta_deg, pk[0][0], pk[1][1], pk[2][2], pk[0][2]));
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (x, th, sxx, syy, szz, sxz) in pts {
        println!(
            "CORR_FIELD_POINT {:.6e} {:.4} {:.12e} {:.12e} {:.12e} {:.12e}",
            x, th, sxx, syy, szz, sxz
        );
    }
    state.done = true;
}

// ── Mode 3: Spatially varying direction field in peri_aniso ──────────────────

#[allow(clippy::too_many_arguments)]
fn run_aniso_varying_field(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    aniso_table: Res<AnisoMaterialTable>,
    cfg: Res<AnisoResponseConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut state: ResMut<DriverState>,
) {
    if state.done {
        return;
    }
    assert_eq!(comm.size(), 1, "aniso_varying_field mode is single-process");

    let pd = registry.expect::<PeriAtom>("run_aniso_varying_field");
    let bond_store = registry.expect::<BondStore>("run_aniso_varying_field");
    let mut aniso_atom = registry.expect_mut::<PeriAnisoAtom>("run_aniso_varying_field");
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 || bond_store.bonds.len() < nlocal || !pd.n0.iter().take(nlocal).any(|&n| n > 0.0) {
        return;
    }

    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..nlocal {
        let x = pd.ref_pos[i];
        x_min = x_min.min(x[0]);
        x_max = x_max.max(x[0]);
        y_min = y_min.min(x[1]);
        y_max = y_max.max(x[1]);
        z_min = z_min.min(x[2]);
        z_max = z_max.max(x[2]);
    }
    let y_mid = 0.5 * (y_min + y_max);
    let z_mid = 0.5 * (z_min + z_max);
    let dx = cell_spacing(pd.volume[0]);

    set_direction_field(&atoms, &pd, &mut aniso_atom, |p| {
        let frac = ((p[0] - x_min) / (x_max - x_min)).clamp(0.0, 1.0);
        let theta = 0.5 * PI * frac;
        [theta.cos(), 0.0, theta.sin()]
    });

    let eps = cfg.patch_eps;
    let grad_u: Mat3 = [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    apply_affine_displacement(&mut atoms, &pd.ref_pos, &grad_u);

    let mut tag_map: HashMap<u32, usize> = HashMap::with_capacity(atoms.len());
    for idx in 0..atoms.len() {
        tag_map.insert(atoms.tag[idx], idx);
    }

    let max_bonds = (0..nlocal)
        .map(|i| bond_store.bonds[i].len())
        .max()
        .unwrap_or(0);

    let mut sum_f = [0.0_f64; 3];
    let mut sum_abs_f = 0.0_f64;
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..nlocal {
        let f = aniso_force_on_point_with_directions(
            i,
            &atoms,
            &pd,
            &bond_store,
            &aniso_table,
            Some(&aniso_atom.direction),
            &domain,
            &tag_map,
        );
        sum_f[0] += f[0];
        sum_f[1] += f[1];
        sum_f[2] += f[2];
        sum_abs_f += (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();

        if bond_store.bonds[i].len() == max_bonds {
            let p = pd.ref_pos[i];
            if (p[1] - y_mid).abs() < 0.55 * dx && (p[2] - z_mid).abs() < 0.55 * dx {
                let frac = ((p[0] - x_min) / (x_max - x_min)).clamp(0.0, 1.0);
                let theta_deg = 90.0 * frac;
                let w = aniso_strain_energy_density_on_point_with_directions(
                    i,
                    &atoms,
                    &pd,
                    &bond_store,
                    &aniso_table,
                    Some(&aniso_atom.direction),
                    &domain,
                    &tag_map,
                );
                pts.push((p[0], theta_deg, w));
            }
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (x, th, w) in pts {
        println!("ANISO_FIELD_POINT {:.6e} {:.4} {:.12e}", x, th, w);
    }
    let net_norm = (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
    let rel_bal = if sum_abs_f > 0.0 {
        net_norm / sum_abs_f
    } else {
        0.0
    };
    println!(
        "ANISO_FIELD_MOMENTUM {:.6e} {:.6e} {:.6e} {:.6e} {:.6e}",
        sum_f[0], sum_f[1], sum_f[2], sum_abs_f, rel_bal
    );
    state.done = true;
}

// ── Modes 4 & 5: Dynamic standing waves in peri_corr and peri_aniso ──────────

fn apply_wave_ic(
    atoms: &mut Atom,
    pd: &PeriAtom,
    domain: &Domain,
    cfg: &AnisoResponseConfig,
    run_state: &RunState,
    state: &mut DriverState,
) {
    let nlocal = atoms.nlocal() as usize;
    let pol = normalise_direction(cfg.polarisation)
        .expect("aniso_response.polarisation must be non-zero");
    let lx = domain.size[0];
    let k_wave = 2.0 * PI * (cfg.wave_mode_x as f64) / lx;

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let x_rel = x0[0] - domain.boundaries_low[0];
        let amp = cfg.wave_amp * (k_wave * x_rel).sin();
        atoms.pos[i][0] = (x0[0] + amp * pol[0]) as Real;
        atoms.pos[i][1] = (x0[1] + amp * pol[1]) as Real;
        atoms.pos[i][2] = (x0[2] + amp * pol[2]) as Real;
        atoms.vel[i] = [0.0, 0.0, 0.0];
    }

    state.perturbed = true;
    state.init_step = run_state.total_cycle;
}

fn apply_corr_wave_perturbation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<AnisoResponseConfig>,
    run_state: Res<RunState>,
    mut state: ResMut<DriverState>,
) {
    if state.perturbed {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    {
        let corr = registry.expect::<PeriCorrAtom>("apply_corr_wave_perturbation");
        if !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
            return;
        }
    }
    let pd = registry.expect::<PeriAtom>("apply_corr_wave_perturbation");
    apply_wave_ic(&mut atoms, &pd, &domain, &cfg, &run_state, &mut state);
}

fn apply_aniso_wave_perturbation(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    domain: Res<Domain>,
    cfg: Res<AnisoResponseConfig>,
    run_state: Res<RunState>,
    mut state: ResMut<DriverState>,
) {
    if state.perturbed {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    let pd = registry.expect::<PeriAtom>("apply_aniso_wave_perturbation");
    if !pd.n0.iter().take(nlocal).any(|&n| n > 0.0) {
        return;
    }
    apply_wave_ic(&mut atoms, &pd, &domain, &cfg, &run_state, &mut state);
}

fn compensate_initial_half_kick(mut atoms: ResMut<Atom>, mut state: ResMut<DriverState>) {
    if !state.perturbed || state.vel_compensated {
        return;
    }
    let dt = atoms.dt;
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let half_dt_over_m = 0.5 * dt * atoms.inv_mass[i];
        atoms.vel[i][0] -= half_dt_over_m * atoms.force[i][0];
        atoms.vel[i][1] -= half_dt_over_m * atoms.force[i][1];
        atoms.vel[i][2] -= half_dt_over_m * atoms.force[i][2];
    }
    state.vel_compensated = true;
}

#[allow(clippy::too_many_arguments)]
fn sample_wave_mode(
    atoms: Res<Atom>,
    registry: Res<AtomDataRegistry>,
    cfg: Res<AnisoResponseConfig>,
    domain: Res<Domain>,
    run_state: Res<RunState>,
    comm: Res<CommResource>,
    mut state: ResMut<DriverState>,
) {
    if !state.perturbed || !state.vel_compensated {
        return;
    }
    assert_eq!(comm.size(), 1, "wave mode is single-process");

    let nlocal = atoms.nlocal() as usize;
    let pd = registry.expect::<PeriAtom>("sample_wave_mode");
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let k_wave = 2.0 * PI * (cfg.wave_mode_x as f64) / box_size[0];
    let pol = normalise_direction(cfg.polarisation).unwrap();

    let rel_step = run_state.total_cycle.saturating_sub(state.init_step);
    let t = (rel_step as f64) * atoms.dt;
    let sample_every = cfg.sample_every.max(1);
    let is_last = run_state.total_cycle + 1 >= state.total_steps;

    let mut amp_sum = 0.0_f64;
    let mut vel_sum = 0.0_f64;
    let mut mom = [0.0_f64; 3];
    let mut total_mass = 0.0_f64;

    for i in 0..nlocal {
        let x0 = pd.ref_pos[i];
        let u = disp_min_image(atoms.pos[i], x0, pflags, box_size);
        let v = atoms.vel[i];
        for c in 0..3 {
            if !(u[c].is_finite() && v[c].is_finite()) {
                state.all_finite = false;
            }
        }
        let x_rel = x0[0] - domain.boundaries_low[0];
        let sin_kx = (k_wave * x_rel).sin();
        let u_pol = u[0] * pol[0] + u[1] * pol[1] + u[2] * pol[2];
        let v_pol = v[0] * pol[0] + v[1] * pol[1] + v[2] * pol[2];
        amp_sum += u_pol * sin_kx;
        vel_sum += v_pol * sin_kx;

        let m = atoms.mass[i];
        total_mass += m;
        mom[0] += m * v[0];
        mom[1] += m * v[1];
        mom[2] += m * v[2];
    }

    let n_f = nlocal as f64;
    let mode_amp = 2.0 * amp_sum / n_f;
    let mode_vel = 2.0 * vel_sum / n_f;
    let com_vel = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt() / total_mass.max(1e-30);
    state.max_com_vel = state.max_com_vel.max(com_vel);

    if rel_step % sample_every == 0 || is_last {
        println!(
            "WAVE_SAMPLE {} {:.12e} {:.12e} {:.12e} {:.6e}",
            rel_step, t, mode_amp, mode_vel, com_vel
        );
    }

    if is_last && !state.summary_printed {
        println!(
            "WAVE_SUMMARY {} {:.12e} {:.6e} {}",
            rel_step, t, state.max_com_vel, state.all_finite
        );
        state.summary_printed = true;
    }
}
