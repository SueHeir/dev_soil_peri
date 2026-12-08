//! Off-axis 9-constant orthotropic correspondence peridynamics validation driver.
//!
//! Exercises `soil_peri_corr::Orthotropic` registered as `"orthotropic"` in
//! `PeriCorrPlugin`'s `ConstitutiveLawRegistry` with per-point orthonormal
//! frames `(PeriCorrAtom::direction, PeriCorrAtom::direction2)` in two modes:
//!
//! 1. `mode = "patch"`: 3-D periodic homogeneous affine patch tests recovering
//!    the full 6×6 Voigt stiffness matrix across aligned, in-plane off-axis
//!    (`15°, 30°, 45°, 60°`), and general 3-D oblique frames; spatially varying
//!    per-point orthonormal frame field `(d1(x), d2(x))` stress and Newton-3rd-law
//!    momentum check; and finite-strain objectivity + material frame equivariance
//!    with active non-affine stabilisation.
//! 2. `mode = "uniaxial"`: free-standing 3-D orthotropic bar in off-axis uniaxial
//!    tension via `CorrespondenceDefaultPlugins` + `SyncTimestepPlugin` +
//!    `AxialCollarPlugin` + `QuickminPlugin`, measuring off-axis modulus `E_x(θ)`,
//!    both distinct lateral Poisson's ratios `ν_xy(θ)` and `ν_xz(θ)`, extension-shear
//!    coupling `η_xy,x(θ)`, collar reaction balance, and centerline displacement
//!    profile for `δ`- and `m`-convergence sweeps.

use std::sync::{Arc, Mutex};

use soil_peri_core::axial_collar::{
    free_point_max_force, AxialCollarConfig, AxialCollarPlugin, AxialCollarState,
};
use soil_peri_core::prelude::*;
use soil_peri_core::quickmin::{kinetic_energy, QuickminPlugin, QUICKMIN_QUENCH_LABEL};
use soil_peri_core::soil_core::RunConfig;
use soil_peri_core::sync_timestep::SyncTimestepPlugin;
use soil_peri_corr::tensor::{add, det, frob, identity, mul, mul_vec, rotation, sub, transpose, Mat3};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
struct BenchConfig {
    mode: String,
    #[serde(default)]
    min: [f64; 3],
    #[serde(default)]
    max: [f64; 3],
    #[serde(default)]
    strain: f64,
    #[serde(default)]
    collar: f64,
    #[serde(default)]
    theta_deg: f64,
    #[serde(default)]
    report_every: usize,
}

fn default_bench() -> BenchConfig {
    BenchConfig {
        mode: "uniaxial".to_string(),
        min: [0.0, 0.0, 0.0],
        max: [0.036, 0.012, 0.012],
        strain: 1.0e-4,
        collar: 0.003,
        theta_deg: 30.0,
        report_every: 1000,
    }
}

impl Default for BenchConfig {
    fn default() -> Self {
        default_bench()
    }
}

fn main() {
    let mut app = App::new();
    app.add_plugins(CorePlugins);

    let bench = Config::load::<BenchConfig>(&mut app, "bench");
    match bench.mode.as_str() {
        "patch" => run_patch(app),
        "uniaxial" => run_uniaxial(app, bench),
        other => panic!("pd_corr_orthotropic: unknown bench.mode '{other}'"),
    }
}

// ── Mode 1: Homogeneous Patch, Varying Frame Field & Objectivity ─────────────

fn run_patch(mut app: App) {
    app.add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriCorrDataPlugin);

    let ran = Arc::new(Mutex::new(false));
    let ran_flag = Arc::clone(&ran);

    app.add_update_system(
        move |mut atoms: ResMut<Atom>,
              registry: Res<AtomDataRegistry>,
              table: Res<PeriMaterialTable>,
              cfg: Res<CorrConfig>,
              laws: Res<CorrMaterialLaws>,
              domain: Res<Domain>,
              comm: Res<CommResource>| {
            assert_eq!(
                comm.size(),
                1,
                "pd_corr_orthotropic runs single-process only (--no-default-features)"
            );
            let mut done = ran_flag.lock().unwrap();
            if *done {
                return;
            }
            let bond_store = registry.expect::<BondStore>("patch");
            let pd = registry.expect::<PeriAtom>("patch");
            let mut corr = registry.expect_mut::<PeriCorrAtom>("patch");
            let nlocal = atoms.nlocal() as usize;
            if nlocal == 0 || !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
                return;
            }
            *done = true;

            assert_eq!(
                laws.law_name(0),
                ORTHOTROPIC_CONSTITUTIVE_LAW,
                "expected material 0 to use built-in 'orthotropic' law"
            );

            let map = soil_peri_corr::tag_index_map(&atoms);
            let eps = 1.0e-6;
            let unit_strains: [Mat3; 6] = [
                [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, eps]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * eps], [0.0, 0.5 * eps, 0.0]],
                [[0.0, 0.0, 0.5 * eps], [0.0, 0.0, 0.0], [0.5 * eps, 0.0, 0.0]],
                [[0.0, 0.5 * eps, 0.0], [0.5 * eps, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ];

            let orientations: Vec<(&str, [f64; 3], [f64; 3])> = vec![
                ("deg_0", [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                (
                    "deg_15",
                    [15f64.to_radians().cos(), 15f64.to_radians().sin(), 0.0],
                    [-15f64.to_radians().sin(), 15f64.to_radians().cos(), 0.0],
                ),
                (
                    "deg_30",
                    [30f64.to_radians().cos(), 30f64.to_radians().sin(), 0.0],
                    [-30f64.to_radians().sin(), 30f64.to_radians().cos(), 0.0],
                ),
                (
                    "deg_45",
                    [45f64.to_radians().cos(), 45f64.to_radians().sin(), 0.0],
                    [-45f64.to_radians().sin(), 45f64.to_radians().cos(), 0.0],
                ),
                (
                    "deg_60",
                    [60f64.to_radians().cos(), 60f64.to_radians().sin(), 0.0],
                    [-60f64.to_radians().sin(), 60f64.to_radians().cos(), 0.0],
                ),
                ("oblique_3d", [1.0, 2.0, 1.0], [-2.0, 1.0, 1.0]),
            ];

            // Pick a central interior point for stiffness readout.
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            let mut z_min = f64::INFINITY;
            let mut z_max = f64::NEG_INFINITY;
            for &p in &pd.ref_pos[..nlocal] {
                x_min = x_min.min(p[0]);
                x_max = x_max.max(p[0]);
                y_min = y_min.min(p[1]);
                y_max = y_max.max(p[1]);
                z_min = z_min.min(p[2]);
                z_max = z_max.max(p[2]);
            }
            let mid = [
                0.5 * (x_min + x_max),
                0.5 * (y_min + y_max),
                0.5 * (z_min + z_max),
            ];
            let lx = (x_max - x_min).max(1e-12);
            let probe_i = (0..nlocal)
                .min_by(|&a, &b| {
                    let da = dist2(pd.ref_pos[a], mid);
                    let db = dist2(pd.ref_pos[b], mid);
                    da.partial_cmp(&db).unwrap()
                })
                .unwrap();

            let mut orient_entries = Vec::new();
            for (label, d1, d2) in &orientations {
                set_corr_frame_field(&atoms, &pd, &mut corr, |_x| (*d1, *d2));
                let mut c_pd = [[0.0_f64; 6]; 6];
                let mut max_f_err = 0.0_f64;
                let mut max_force_res = 0.0_f64;

                for (col, h_mat) in unit_strains.iter().enumerate() {
                    let f_exact = add(&identity(), h_mat);
                    apply_affine_centered(&mut atoms, &pd, mid, &f_exact);
                    compute_kinematics_and_stress_with_laws(
                        &atoms,
                        &pd,
                        &mut corr,
                        &bond_store,
                        &table,
                        &cfg,
                        &domain,
                        &map,
                        &laws,
                    );
                    let f_i = flat_to_mat3(&corr.def_grad[probe_i]);
                    max_f_err = max_f_err.max(frob(&sub(&f_i, &f_exact)));

                    let p_i = flat_to_mat3(&corr.pk1[probe_i]);
                    c_pd[0][col] = p_i[0][0] / eps;
                    c_pd[1][col] = p_i[1][1] / eps;
                    c_pd[2][col] = p_i[2][2] / eps;
                    c_pd[3][col] = p_i[1][2] / eps;
                    c_pd[4][col] = p_i[0][2] / eps;
                    c_pd[5][col] = p_i[0][1] / eps;

                    let force_i = corr_force_on_point_with_laws(
                        probe_i,
                        &atoms,
                        &pd,
                        &corr,
                        &bond_store,
                        &table,
                        &cfg,
                        &domain,
                        &map,
                        &laws,
                    );
                    let f_norm = (force_i[0] * force_i[0]
                        + force_i[1] * force_i[1]
                        + force_i[2] * force_i[2])
                        .sqrt();
                    max_force_res = max_force_res.max(f_norm);
                }

                let [e1, e2, _] = frame_axes(*d1, *d2).unwrap();
                orient_entries.push(format!(
                    "{{\"label\":\"{label}\",\"d1\":[{:.15e},{:.15e},{:.15e}],\"d2\":[{:.15e},{:.15e},{:.15e}],\"max_f_err\":{:.15e},\"max_force_res\":{:.15e},\"c_voigt\":{}}}",
                    e1[0], e1[1], e1[2], e2[0], e2[1], e2[2], max_f_err, max_force_res, mat6_json(&c_pd)
                ));
            }

            // Spatially varying orthonormal frame field (d1(x), d2(x)) rotating 0 -> 90 deg along x.
            set_corr_frame_field(&atoms, &pd, &mut corr, |ref_pos| {
                let frac = ((ref_pos[0] - x_min) / lx).clamp(0.0, 1.0);
                let theta = std::f64::consts::FRAC_PI_2 * frac;
                let (s, c) = theta.sin_cos();
                ([c, s, 0.0], [-s, c, 0.0])
            });
            let f_uni = add(
                &identity(),
                &[[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            );
            apply_affine_centered(&mut atoms, &pd, mid, &f_uni);
            compute_kinematics_and_stress_with_laws(
                &atoms,
                &pd,
                &mut corr,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
                &laws,
            );
            let mut vary_max_rel = 0.0_f64;
            let mut sum_f = [0.0_f64; 3];
            let mut max_f_mag = 0.0_f64;
            for i in 0..nlocal {
                let p_got = flat_to_mat3(&corr.pk1[i]);
                let p_exp = laws
                    .law(0)
                    .pk1_with_frame(&f_uni, corr.direction[i], corr.direction2[i])
                    .unwrap();
                let rel = frob(&sub(&p_got, &p_exp)) / frob(&p_exp);
                vary_max_rel = vary_max_rel.max(rel);

                let fi = corr_force_on_point_with_laws(
                    i,
                    &atoms,
                    &pd,
                    &corr,
                    &bond_store,
                    &table,
                    &cfg,
                    &domain,
                    &map,
                    &laws,
                );
                for k in 0..3 {
                    sum_f[k] += fi[k];
                }
                max_f_mag = max_f_mag.max((fi[0] * fi[0] + fi[1] * fi[1] + fi[2] * fi[2]).sqrt());
            }
            let sum_f_norm =
                (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
            let momentum_rel = if max_f_mag > 0.0 {
                sum_f_norm / (max_f_mag * nlocal as f64)
            } else {
                0.0
            };

            // Finite-strain objectivity & material frame equivariance check (with non-affine perturbation).
            // Use a non-periodic deformation centered at `mid` (evaluate at probe_i where all
            // bonds lie inside the domain without wrapping).
            let f_fin: Mat3 = [
                [1.10, 0.06, -0.04],
                [0.02, 0.94, 0.05],
                [-0.03, 0.04, 1.07],
            ];
            let d1_obj = [0.4, -0.8, 0.6];
            let d2_obj = [0.7, 0.5, 0.2];
            let q_rot = rotation(&[1.0, -2.0, 0.5], 53.0_f64.to_radians());
            let qt = transpose(&q_rot);
            set_corr_frame_field(&atoms, &pd, &mut corr, |_x| (d1_obj, d2_obj));

            // Base deformed state (affine + tiny deterministic non-affine ripple so T_stab != 0)
            let base_disp: Vec<[f64; 3]> = (0..nlocal)
                .map(|i| {
                    let r = [
                        pd.ref_pos[i][0] - mid[0],
                        pd.ref_pos[i][1] - mid[1],
                        pd.ref_pos[i][2] - mid[2],
                    ];
                    let y_aff = mul_vec(&f_fin, &r);
                    let phase = 2.0 * std::f64::consts::PI * (r[0] / lx);
                    [
                        y_aff[0] + 1.0e-5 * phase.sin(),
                        y_aff[1] + 1.0e-5 * phase.cos(),
                        y_aff[2] - 0.5e-5 * phase.sin(),
                    ]
                })
                .collect();

            for (pos, &bd) in atoms.pos.iter_mut().zip(base_disp.iter()).take(nlocal) {
                *pos = [
                    (mid[0] + bd[0]) as _,
                    (mid[1] + bd[1]) as _,
                    (mid[2] + bd[2]) as _,
                ];
            }
            compute_kinematics_and_stress_with_laws(
                &atoms,
                &pd,
                &mut corr,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
                &laws,
            );
            let f_base = flat_to_mat3(&corr.def_grad[probe_i]);
            let p_base = flat_to_mat3(&corr.pk1[probe_i]);
            let force_base = corr_force_on_point_with_laws(
                probe_i,
                &atoms,
                &pd,
                &corr,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
                &laws,
            );

            // Superposed spatial rotation: y -> Q y (material frame unchanged)
            for (pos, bd) in atoms.pos.iter_mut().zip(base_disp.iter()).take(nlocal) {
                let yq = mul_vec(&q_rot, bd);
                *pos = [
                    (mid[0] + yq[0]) as _,
                    (mid[1] + yq[1]) as _,
                    (mid[2] + yq[2]) as _,
                ];
            }
            compute_kinematics_and_stress_with_laws(
                &atoms,
                &pd,
                &mut corr,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
                &laws,
            );
            let f_qf = flat_to_mat3(&corr.def_grad[probe_i]);
            let p_qf = flat_to_mat3(&corr.pk1[probe_i]);
            let force_qf = corr_force_on_point_with_laws(
                probe_i,
                &atoms,
                &pd,
                &corr,
                &bond_store,
                &table,
                &cfg,
                &domain,
                &map,
                &laws,
            );

            let q_f = mul(&q_rot, &f_base);
            let q_p = mul(&q_rot, &p_base);
            let q_force = mul_vec(&q_rot, &force_base);
            let obj_f_err = frob(&sub(&f_qf, &q_f)) / frob(&q_f);
            let obj_p_err = frob(&sub(&p_qf, &q_p)) / frob(&q_p);
            let q_force_norm = (q_force[0] * q_force[0]
                + q_force[1] * q_force[1]
                + q_force[2] * q_force[2])
                .sqrt();
            let obj_force_err = ((force_qf[0] - q_force[0]).powi(2)
                + (force_qf[1] - q_force[1]).powi(2)
                + (force_qf[2] - q_force[2]).powi(2))
            .sqrt()
                / q_force_norm.max(1e-30);

            // Material frame equivariance: P(Q F Q^T, Q d1, Q d2) == Q P(F, d1, d2) Q^T
            let f_rot_mat = mul(&mul(&q_rot, &f_fin), &qt);
            let d1_rot = mul_vec(&q_rot, &d1_obj);
            let d2_rot = mul_vec(&q_rot, &d2_obj);
            let p_eq_got = laws
                .law(0)
                .pk1_with_frame(&f_rot_mat, d1_rot, d2_rot)
                .unwrap();
            let p_orig = laws.law(0).pk1_with_frame(&f_fin, d1_obj, d2_obj).unwrap();
            let p_eq_exp = mul(&mul(&q_rot, &p_orig), &qt);
            let eq_p_err = frob(&sub(&p_eq_got, &p_eq_exp)) / frob(&p_eq_exp);

            println!(
                "ORTHO_JSON: {{\"mode\":\"patch\",\"nlocal\":{nlocal},\"orientations\":[{}],\"varying_field\":{{\"max_pk1_rel_err\":{:.15e},\"momentum_rel\":{:.15e}}},\"objectivity\":{{\"f_err\":{:.15e},\"p_err\":{:.15e},\"force_err\":{:.15e},\"equivariance_p_err\":{:.15e}}}}}",
                orient_entries.join(","),
                vary_max_rel,
                momentum_rel,
                obj_f_err,
                obj_p_err,
                obj_force_err,
                eq_p_err
            );
        },
        ParticleSimScheduleSet::PostForce,
    );

    app.start();
}

fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn apply_affine_centered(atoms: &mut Atom, pd: &PeriAtom, mid: [f64; 3], f: &Mat3) {
    let nlocal = atoms.nlocal() as usize;
    for i in 0..nlocal {
        let r = [
            pd.ref_pos[i][0] - mid[0],
            pd.ref_pos[i][1] - mid[1],
            pd.ref_pos[i][2] - mid[2],
        ];
        let y = mul_vec(f, &r);
        atoms.pos[i] = [
            (mid[0] + y[0]) as _,
            (mid[1] + y[1]) as _,
            (mid[2] + y[2]) as _,
        ];
    }
}

fn mat6_json(m: &[[f64; 6]; 6]) -> String {
    let rows: Vec<String> = m
        .iter()
        .map(|row| {
            let vals: Vec<String> = row.iter().map(|v| format!("{v:.15e}")).collect();
            format!("[{}]", vals.join(","))
        })
        .collect();
    format!("[{}]", rows.join(","))
}

// ── Mode 2: Off-Axis Free-Standing 3-D Uniaxial Tension Bar ──────────────────

struct UniaxialTracker {
    step: usize,
    reported: bool,
}

fn run_uniaxial(mut app: App, bench: BenchConfig) {
    let collar_cfg = AxialCollarConfig::new_x(
        bench.min[0],
        bench.max[0],
        bench.strain,
        bench.collar,
    )
    .with_init_linear_field(true);

    app.add_plugins(CorrespondenceDefaultPlugins)
        .add_plugins(SyncTimestepPlugin)
        .add_plugins(AxialCollarPlugin::new(collar_cfg))
        .add_plugins(QuickminPlugin);

    let tracker = Arc::new(Mutex::new(UniaxialTracker {
        step: 0,
        reported: false,
    }));
    let tracker_res = Arc::clone(&tracker);
    let bench_clone = bench.clone();

    app.add_update_system(
        (move |atoms: Res<Atom>,
               registry: Res<AtomDataRegistry>,
               table: Res<PeriMaterialTable>,
               laws: Res<CorrMaterialLaws>,
               collar_cfg: Res<AxialCollarConfig>,
               collar_state: Res<AxialCollarState>,
               run_cfg: Res<RunConfig>,
               comm: Res<CommResource>| {
            assert_eq!(
                comm.size(),
                1,
                "pd_corr_orthotropic runs single-process only (--no-default-features)"
            );
            let mut tr = tracker_res.lock().unwrap();
            tr.step += 1;
            let total_steps = run_cfg.current_stage(0).steps as usize;
            let is_final = tr.step >= total_steps;

            if !is_final && (bench_clone.report_every == 0 || !tr.step.is_multiple_of(bench_clone.report_every))
            {
                return;
            }
            if tr.reported {
                return;
            }

            let nlocal = atoms.nlocal() as usize;
            let pd = registry.expect::<PeriAtom>("uniaxial_report");
            let corr = registry.expect::<PeriCorrAtom>("uniaxial_report");

            let max_free_f = free_point_max_force(
                &atoms.force,
                &pd.ref_pos,
                nlocal,
                &collar_cfg,
            );
            let ke = kinetic_energy(&atoms.vel, &atoms.mass, nlocal);
            let r_low = collar_state.reaction_low;
            let r_high = collar_state.reaction_high;
            let r_avg = 0.5 * (r_low.abs() + r_high.abs());
            let r_bal = collar_state.reaction_balance_rel();

            // Count collar points to normalise free-point residual against per-point collar load.
            let n_collar = (0..nlocal)
                .filter(|&i| collar_cfg.is_in_collar(pd.ref_pos[i][0]))
                .count()
                .max(1);
            let f_scale = (r_avg / (0.5 * n_collar as f64)).max(1e-30);
            let resid_rel = max_free_f / f_scale;

            if !is_final {
                eprintln!(
                    "step {:>6}/{total_steps}: resid_rel={resid_rel:.3e} r_bal={r_bal:.3e} ke={ke:.3e}",
                    tr.step
                );
                return;
            }
            tr.reported = true;

            assert_eq!(
                laws.law_name(0),
                ORTHOTROPIC_CONSTITUTIVE_LAW,
                "expected material 0 to use built-in 'orthotropic' law"
            );

            let valid_count = (0..nlocal).filter(|&i| corr.valid[i] > 0.5).count();
            let lx = bench_clone.max[0] - bench_clone.min[0];
            let ly = bench_clone.max[1] - bench_clone.min[1];
            let lz = bench_clone.max[2] - bench_clone.min[2];
            let area = ly * lz;
            let xc = 0.5 * (bench_clone.min[0] + bench_clone.max[0]);
            let yc = 0.5 * (bench_clone.min[1] + bench_clone.max[1]);
            let zc = 0.5 * (bench_clone.min[2] + bench_clone.max[2]);
            let delta = table.horizon;

            // Central gauge region |x - xc| <= L/4 for linear strain fit.
            let gauge_half_x = 0.25 * lx;
            let mut gauge_pts = Vec::new();
            for i in 0..nlocal {
                if corr.valid[i] <= 0.5 {
                    continue;
                }
                let rx = pd.ref_pos[i][0] - xc;
                if rx.abs() <= gauge_half_x {
                    let ry = pd.ref_pos[i][1] - yc;
                    let rz = pd.ref_pos[i][2] - zc;
                    let ux = atoms.pos[i][0] - pd.ref_pos[i][0];
                    let uy = atoms.pos[i][1] - pd.ref_pos[i][1];
                    let uz = atoms.pos[i][2] - pd.ref_pos[i][2];
                    gauge_pts.push(([rx, ry, rz], [ux, uy, uz]));
                }
            }

            let grad_ux = fit_linear_3d(&gauge_pts, 0);
            let grad_uy = fit_linear_3d(&gauge_pts, 1);
            let grad_uz = fit_linear_3d(&gauge_pts, 2);

            let eps_xx = grad_ux[1];
            let eps_yy = grad_uy[2];
            let eps_zz = grad_uz[3];
            let gamma_xy = grad_ux[2] + grad_uy[1];
            let nu_xy = -eps_yy / eps_xx;
            let nu_xz = -eps_zz / eps_xx;
            let eta_xy_x = gamma_xy / eps_xx;

            // Interior full-family mean Cauchy stress <sigma_xx> (points at distance >= delta from all faces).
            let mut sig_xx_sum = 0.0_f64;
            let mut sig_yy_sum = 0.0_f64;
            let mut sig_zz_sum = 0.0_f64;
            let mut sig_xy_sum = 0.0_f64;
            let mut n_core = 0usize;
            for i in 0..nlocal {
                if corr.valid[i] <= 0.5 {
                    continue;
                }
                let p0 = pd.ref_pos[i];
                let in_x = (p0[0] - xc).abs() <= gauge_half_x;
                let in_y = p0[1] >= bench_clone.min[1] + delta && p0[1] <= bench_clone.max[1] - delta;
                let in_z = p0[2] >= bench_clone.min[2] + delta && p0[2] <= bench_clone.max[2] - delta;
                if in_x && in_y && in_z {
                    let f_i = flat_to_mat3(&corr.def_grad[i]);
                    let p_i = flat_to_mat3(&corr.pk1[i]);
                    let j = det(&f_i);
                    let sig = mul(&p_i, &transpose(&f_i));
                    sig_xx_sum += sig[0][0] / j;
                    sig_yy_sum += sig[1][1] / j;
                    sig_zz_sum += sig[2][2] / j;
                    sig_xy_sum += sig[0][1] / j;
                    n_core += 1;
                }
            }
            let sig_xx_mean = if n_core > 0 {
                sig_xx_sum / n_core as f64
            } else {
                f64::NAN
            };
            let sig_yy_mean = if n_core > 0 {
                sig_yy_sum / n_core as f64
            } else {
                f64::NAN
            };
            let sig_zz_mean = if n_core > 0 {
                sig_zz_sum / n_core as f64
            } else {
                f64::NAN
            };
            let sig_xy_mean = if n_core > 0 {
                sig_xy_sum / n_core as f64
            } else {
                f64::NAN
            };

            let e_x_interior = sig_xx_mean / eps_xx;
            let e_x_collar = r_avg / (area * bench_clone.strain.abs());

            // Centerline uy(x) and ux(x) profile binned by unique x-planes (sorted) for m-convergence.
            let dx = cell_spacing(pd.volume[0]);
            let mut x_bins: std::collections::BTreeMap<i64, (f64, f64, f64, usize)> =
                std::collections::BTreeMap::new();
            let uy_mean = grad_uy[0];
            for i in 0..nlocal {
                let ry = pd.ref_pos[i][1] - yc;
                let rz = pd.ref_pos[i][2] - zc;
                if ry.abs() <= 1.01 * dx && rz.abs() <= 1.01 * dx {
                    let key = ((pd.ref_pos[i][0] - bench_clone.min[0]) / dx).round() as i64;
                    let ux = atoms.pos[i][0] - pd.ref_pos[i][0];
                    let uy = (atoms.pos[i][1] - pd.ref_pos[i][1]) - uy_mean;
                    let entry = x_bins.entry(key).or_insert((0.0, 0.0, 0.0, 0));
                    entry.0 += pd.ref_pos[i][0] - xc;
                    entry.1 += ux;
                    entry.2 += uy;
                    entry.3 += 1;
                }
            }
            let profile_json: Vec<String> = x_bins
                .values()
                .map(|&(sx, sux, suy, cnt)| {
                    let c = cnt as f64;
                    format!("[{:.12e},{:.12e},{:.12e}]", sx / c, sux / c, suy / c)
                })
                .collect();

            // Also output full gauge-point displacement L2 norm relative to linear-fit vs exact
            // (exact comparison is computed independently in sweep.py from the linear fit and profile).
            // Compute per-point gauge displacement samples for exact continuum L2 in Python.
            let mut sum_u_sq = 0.0_f64;
            let mut sum_rx_sq = 0.0_f64;
            let mut sum_ry_sq = 0.0_f64;
            let mut sum_rz_sq = 0.0_f64;
            let mut sum_rx_ry = 0.0_f64;
            let mut sum_ux_rx = 0.0_f64;
            let mut sum_ux_ry = 0.0_f64;
            let mut sum_uy_rx = 0.0_f64;
            let mut sum_uy_ry = 0.0_f64;
            let mut sum_uz_rz = 0.0_f64;
            let ux_0 = grad_ux[0];
            let uy_0 = grad_uy[0];
            let uz_0 = grad_uz[0];
            for &(r, u) in &gauge_pts {
                let du = [u[0] - ux_0, u[1] - uy_0, u[2] - uz_0];
                sum_u_sq += du[0] * du[0] + du[1] * du[1] + du[2] * du[2];
                sum_rx_sq += r[0] * r[0];
                sum_ry_sq += r[1] * r[1];
                sum_rz_sq += r[2] * r[2];
                sum_rx_ry += r[0] * r[1];
                sum_ux_rx += du[0] * r[0];
                sum_ux_ry += du[0] * r[1];
                sum_uy_rx += du[1] * r[0];
                sum_uy_ry += du[1] * r[1];
                sum_uz_rz += du[2] * r[2];
            }

            println!(
                "ORTHO_JSON: {{\"mode\":\"uniaxial\",\"theta_deg\":{:.6},\"nlocal\":{nlocal},\"valid\":{valid_count},\"n_core\":{n_core},\"n_gauge\":{},\"dx\":{:.12e},\"delta\":{:.12e},\"m\":{:.6},\"strain\":{:.12e},\"steps\":{},\"resid_rel\":{:.12e},\"r_bal\":{:.12e},\"ke\":{:.12e},\"eps_xx\":{:.12e},\"eps_yy\":{:.12e},\"eps_zz\":{:.12e},\"gamma_xy\":{:.12e},\"nu_xy\":{:.12e},\"nu_xz\":{:.12e},\"eta_xy_x\":{:.12e},\"sig_xx_mean\":{:.12e},\"sig_yy_mean\":{:.12e},\"sig_zz_mean\":{:.12e},\"sig_xy_mean\":{:.12e},\"e_x_interior\":{:.12e},\"e_x_collar\":{:.12e},\"gauge_moments\":{{\"sum_u_sq\":{:.15e},\"sum_rx_sq\":{:.15e},\"sum_ry_sq\":{:.15e},\"sum_rz_sq\":{:.15e},\"sum_rx_ry\":{:.15e},\"sum_ux_rx\":{:.15e},\"sum_ux_ry\":{:.15e},\"sum_uy_rx\":{:.15e},\"sum_uy_ry\":{:.15e},\"sum_uz_rz\":{:.15e}}},\"profile\":[{}]}}",
                bench_clone.theta_deg,
                gauge_pts.len(),
                dx,
                delta,
                delta / dx,
                bench_clone.strain,
                tr.step,
                resid_rel,
                r_bal,
                ke,
                eps_xx,
                eps_yy,
                eps_zz,
                gamma_xy,
                nu_xy,
                nu_xz,
                eta_xy_x,
                sig_xx_mean,
                sig_yy_mean,
                sig_zz_mean,
                sig_xy_mean,
                e_x_interior,
                e_x_collar,
                sum_u_sq,
                sum_rx_sq,
                sum_ry_sq,
                sum_rz_sq,
                sum_rx_ry,
                sum_ux_rx,
                sum_ux_ry,
                sum_uy_rx,
                sum_uy_ry,
                sum_uz_rz,
                profile_json.join(",")
            );
        })
        .after(QUICKMIN_QUENCH_LABEL),
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    app.start();
}

/// Ordinary least squares fit `u_comp(x, y, z) = c0 + c1*x + c2*y + c3*z`
/// returning `[c0, c1, c2, c3]`.
fn fit_linear_3d(pts: &[([f64; 3], [f64; 3])], comp: usize) -> [f64; 4] {
    let mut ata = [[0.0_f64; 4]; 4];
    let mut atb = [0.0_f64; 4];
    for &(r, u) in pts {
        let row = [1.0, r[0], r[1], r[2]];
        let val = u[comp];
        for i in 0..4 {
            atb[i] += row[i] * val;
            for j in 0..4 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    solve_4x4(ata, atb)
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> [f64; 4] {
    for col in 0..4 {
        let mut piv = col;
        for row in (col + 1)..4 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let (a_head, a_tail) = a.split_at_mut(col + 1);
        let (b_head, b_tail) = b.split_at_mut(col + 1);
        let piv_row = &a_head[col];
        let diag = piv_row[col];
        let b_col = b_head[col];
        for (dst_row, dst_b) in a_tail.iter_mut().zip(b_tail.iter_mut()) {
            let factor = dst_row[col] / diag;
            for (dst, &src) in dst_row[col..4].iter_mut().zip(&piv_row[col..4]) {
                *dst -= factor * src;
            }
            *dst_b -= factor * b_col;
        }
    }
    let mut x = [0.0_f64; 4];
    for row in (0..4).rev() {
        let mut s = b[row];
        for k in (row + 1)..4 {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    x
}
