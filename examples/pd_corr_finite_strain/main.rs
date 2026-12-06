//! Homogeneous finite-strain patch test for non-ordinary state-based
//! (correspondence) peridynamics with compressible neo-Hookean elasticity,
//! plus small-strain agreement with the ordinary state-based (LPS) model.
//!
//! Runs in two modes selected by the `PERI_MODEL` environment variable
//! (default `corr`), using the **same point cloud and config**:
//!
//! * `PERI_MODEL=corr` (default) — [`PeriCorrDataPlugin`]: evaluates interior
//!   deformation gradient, Cauchy stress, neo-Hookean strain energy density,
//!   and deep-interior force residual across:
//!   1. **Finite uniaxial stretch (confined):** `F = diag(lam1, 1, 1)` for
//!      `lam1 in {0.75, 1.25, 1.50}`.
//!   2. **Finite uniaxial stretch (unconfined, zero lateral Cauchy stress):**
//!      `F = diag(lam1, lam2(lam1), lam2(lam1))` for `lam1 in {0.80, 1.25, 1.50}`.
//!   3. **Finite simple shear:** `F = I + gamma * (e_1 (x) e_2)` for
//!      `gamma in {0.10, 0.25, 0.50}` (capturing the Poynting normal stress
//!      `sigma_11 = mu * gamma^2`).
//!   4. **Finite rigid-body rotation:** 45-degree rotation around `[1, 2, -1]`
//!      (frame-indifference / zero stress and force).
//!   5. **Small-strain cases** (`eps = 1e-5`, plus ladder `1e-2..1e-5`) for
//!      direct comparison against LPS and classical linear elasticity.
//!
//! * `PERI_MODEL=lps` — [`PeriStateDataPlugin`]: evaluates the ordinary
//!   state-based (LPS) strain energy density, dilatation, and deep-interior
//!   force residual on the exact same small-strain deformations (`eps = 1e-5`).
//!
//! ```bash
//! cargo run --release --example pd_corr_finite_strain --no-default-features \
//!   --features precision-double -- examples/pd_corr_finite_strain/config.toml
//! ```

use peri_core::prelude::*;
use peri_corr::neo_hookean::NeoHookean;
use peri_corr::tensor::{det, frob, mul, mul_vec, norm, rotation, sub, transpose, Mat3};
use peri_corr::{
    compute_kinematics_and_stress, corr_force_on_point, flat_to_mat3, CorrConfig, PeriCorrAtom,
    PeriCorrDataPlugin, BOND_INTACT as CORR_BOND_INTACT,
};

/// Points whose reference shape-tensor trace / weighted volume is within this
/// relative slack of the maximum count as family-complete (interior).
const INTERIOR_SLACK: f64 = 1.0e-9;

/// Small-strain magnitude used for the correspondence vs LPS comparison.
const SMALL_EPS: f64 = 1.0e-5;

#[derive(Default)]
struct Done(bool);

struct LoadCase {
    name: String,
    kind: &'static str,
    param: f64,
    param2: f64,
    f_exact: Mat3,
}

/// Solves `mu * (lam2^2 - 1) + lambda * ln(lam1 * lam2^2) = 0` for `lam2 > 0`.
fn unconfined_lateral_stretch(lam1: f64, lambda: f64, mu: f64) -> f64 {
    let nu = lambda / (2.0 * (lambda + mu));
    let mut lam2 = lam1.powf(-nu);
    for _ in 0..60 {
        let j = lam1 * lam2 * lam2;
        let fval = mu * (lam2 * lam2 - 1.0) + lambda * j.ln();
        let df = 2.0 * mu * lam2 + 2.0 * lambda / lam2;
        let step = fval / df;
        lam2 -= step;
        if step.abs() <= 1.0e-15 * lam2.max(1.0) {
            break;
        }
    }
    lam2
}

fn small_strain_cases() -> Vec<LoadCase> {
    let eps = SMALL_EPS;
    vec![
        LoadCase {
            name: "small_hydrostatic".to_string(),
            kind: "small_hydrostatic",
            param: eps,
            param2: 0.0,
            f_exact: [
                [1.0 + eps, 0.0, 0.0],
                [0.0, 1.0 + eps, 0.0],
                [0.0, 0.0, 1.0 + eps],
            ],
        },
        LoadCase {
            name: "small_uniaxial".to_string(),
            kind: "small_uniaxial",
            param: eps,
            param2: 0.0,
            f_exact: [[1.0 + eps, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        LoadCase {
            name: "small_shear".to_string(),
            kind: "small_shear",
            param: eps,
            param2: 0.0,
            f_exact: [[1.0, eps, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
    ]
}

fn build_corr_cases(lambda: f64, mu: f64) -> Vec<LoadCase> {
    let mut cases = Vec::new();

    // 1. Finite uniaxial stretch (confined): F = diag(lam1, 1, 1)
    for &lam1 in &[0.75, 1.25, 1.50] {
        cases.push(LoadCase {
            name: format!("uniaxial_confined_{lam1:.2}"),
            kind: "uniaxial_confined",
            param: lam1,
            param2: 1.0,
            f_exact: [[lam1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        });
    }

    // 2. Finite uniaxial stretch (unconfined, zero lateral stress):
    //    F = diag(lam1, lam2, lam2)
    for &lam1 in &[0.80, 1.25, 1.50] {
        let lam2 = unconfined_lateral_stretch(lam1, lambda, mu);
        cases.push(LoadCase {
            name: format!("uniaxial_unconfined_{lam1:.2}"),
            kind: "uniaxial_unconfined",
            param: lam1,
            param2: lam2,
            f_exact: [[lam1, 0.0, 0.0], [0.0, lam2, 0.0], [0.0, 0.0, lam2]],
        });
    }

    // 3. Finite simple shear: F = I + gamma * (e_1 (x) e_2)
    for &gamma in &[0.10, 0.25, 0.50] {
        cases.push(LoadCase {
            name: format!("simple_shear_{gamma:.2}"),
            kind: "simple_shear",
            param: gamma,
            param2: 0.0,
            f_exact: [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        });
    }

    // 4. Finite rigid-body rotation (45 deg around [1, 2, -1]/sqrt(6))
    let raw_axis = [1.0, 2.0, -1.0];
    let n = norm(&raw_axis);
    let axis = [raw_axis[0] / n, raw_axis[1] / n, raw_axis[2] / n];
    let angle = std::f64::consts::FRAC_PI_4;
    cases.push(LoadCase {
        name: "rigid_rotation_45deg".to_string(),
        kind: "rigid_rotation",
        param: angle,
        param2: 0.0,
        f_exact: rotation(&axis, angle),
    });

    // 5. Small-strain cases for LPS comparison
    cases.extend(small_strain_cases());

    // 6. Small-strain asymptotic ladder (eps = 1e-2, 1e-3, 1e-4, 1e-5)
    for &e in &[1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5] {
        cases.push(LoadCase {
            name: format!("ladder_uniaxial_{e:.0e}"),
            kind: "ladder_uniaxial",
            param: e,
            param2: 0.0,
            f_exact: [[1.0 + e, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        });
        cases.push(LoadCase {
            name: format!("ladder_shear_{e:.0e}"),
            kind: "ladder_shear",
            param: e,
            param2: 0.0,
            f_exact: [[1.0, e, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        });
    }

    cases
}

fn cauchy_from_f_and_pk1(f: &Mat3, p: &Mat3) -> Mat3 {
    let j = det(f);
    let p_ft = mul(p, &transpose(f));
    let inv_j = 1.0 / j;
    let mut s = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            s[r][c] = p_ft[r][c] * inv_j;
        }
    }
    s
}

fn main() {
    let model = std::env::var("PERI_MODEL").unwrap_or_else(|_| "corr".to_string());
    let mut app = App::new();
    app.add_plugins(CorePlugins)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);
    app.add_resource(Done::default());
    match model.as_str() {
        "corr" => {
            app.add_plugins(PeriCorrDataPlugin);
            app.add_update_system(measure_corr, ParticleSimScheduleSet::PostForce);
        }
        "lps" => {
            app.add_plugins(PeriStateDataPlugin);
            app.add_update_system(measure_lps, ParticleSimScheduleSet::PostForce);
        }
        other => panic!("PERI_MODEL must be 'corr' or 'lps', got '{other}'"),
    }
    println!("MODEL {model}");
    app.start();
}

#[allow(clippy::too_many_arguments)]
fn measure_corr(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    corr_cfg: Res<CorrConfig>,
    domain: Res<Domain>,
    comm: Res<CommResource>,
    mut done: ResMut<Done>,
) {
    if done.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    {
        let corr = registry.expect::<PeriCorrAtom>("measure_corr");
        if !corr.shape_trace.iter().take(nlocal).any(|&t| t > 0.0) {
            return;
        }
    }
    done.0 = true;

    assert_eq!(
        atoms.len(),
        nlocal,
        "pd_corr_finite_strain is a single-process gate with no ghost rows: run with --no-default-features"
    );
    assert_eq!(comm.size(), 1, "pd_corr_finite_strain expects one rank");

    let delta = table.horizon;
    let mat = table.materials[0].clone();
    let nh = NeoHookean::from_youngs(mat.youngs_mod, mat.poisson_ratio);
    let dx = {
        let pd = registry.expect::<PeriAtom>("measure_corr");
        peri_corr::cell_spacing(pd.volume[0])
    };

    let (interior, deep, trace_max) = {
        let corr = registry.expect::<PeriCorrAtom>("measure_corr");
        let bond_store = registry.expect::<BondStore>("measure_corr");
        let map = peri_corr::tag_index_map(&atoms);

        let trace_max = corr
            .shape_trace
            .iter()
            .take(nlocal)
            .copied()
            .fold(0.0f64, f64::max);
        let interior: Vec<bool> = (0..nlocal)
            .map(|i| corr.shape_trace[i] >= (1.0 - INTERIOR_SLACK) * trace_max)
            .collect();
        let deep: Vec<bool> = (0..nlocal)
            .map(|i| {
                interior[i]
                    && !bond_store.bonds[i].is_empty()
                    && bond_store.bonds[i].iter().all(|b| {
                        b.bond_type != CORR_BOND_INTACT
                            || map
                                .get(b.partner_tag)
                                .is_some_and(|j| j < nlocal && interior[j])
                    })
            })
            .collect();
        (interior, deep, trace_max)
    };
    let n_interior = interior.iter().filter(|&&b| b).count();
    let n_deep = deep.iter().filter(|&&b| b).count();

    println!(
        "CONFIG influence={:?} partial_volume={:?} stabilisation_coeff={:.17e}",
        corr_cfg.influence, corr_cfg.partial_volume, corr_cfg.stabilisation_coeff
    );
    println!(
        "MESH npoints={nlocal} n_interior={n_interior} n_deep={n_deep} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} shape_trace_max={trace_max:.17e}",
        delta / dx
    );
    println!(
        "MATERIAL E={:.17e} nu={:.17e} K={:.17e} mu={:.17e} lambda={:.17e}",
        mat.youngs_mod, mat.poisson_ratio, mat.bulk_modulus, mat.shear_modulus, nh.lambda
    );

    let ref_pos: Vec<[f64; 3]> = {
        let pd = registry.expect::<PeriAtom>("measure_corr");
        (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
    };

    for case in &build_corr_cases(nh.lambda, nh.mu) {
        for i in 0..atoms.len() {
            let y = mul_vec(&case.f_exact, &ref_pos[i]);
            atoms.pos[i][0] = y[0] as Real;
            atoms.pos[i][1] = y[1] as Real;
            atoms.pos[i][2] = y[2] as Real;
        }

        let corr_map = peri_corr::tag_index_map(&atoms);
        let (
            n_valid_int,
            f_err_max,
            sigma_mean,
            sigma_spread_max,
            sigma_asym_max,
            w_corr_mean,
            f_deep_max,
            f_net_norm,
            p_mean_norm,
        ) = {
            let bond_store = registry.expect::<BondStore>("measure_corr");
            let pd = registry.expect::<PeriAtom>("measure_corr");
            let mut corr = registry.expect_mut::<PeriCorrAtom>("measure_corr");

            compute_kinematics_and_stress(
                &atoms,
                &pd,
                &mut corr,
                &bond_store,
                &table,
                &corr_cfg,
                &domain,
                &corr_map,
            );

            let mut n_valid_int = 0usize;
            let mut f_err_max = 0.0f64;
            let mut sigma_sum = [[0.0f64; 3]; 3];
            let mut p_sum = [[0.0f64; 3]; 3];
            let mut w_sum = 0.0f64;
            let mut sigmas_int: Vec<Mat3> = Vec::with_capacity(n_interior);
            let mut sigma_asym_max = 0.0f64;

            for i in 0..nlocal {
                if !interior[i] {
                    continue;
                }
                if corr.valid[i] > 0.5 {
                    n_valid_int += 1;
                }
                let f_i = flat_to_mat3(&corr.def_grad[i]);
                let p_i = flat_to_mat3(&corr.pk1[i]);
                f_err_max = f_err_max.max(frob(&sub(&f_i, &case.f_exact)));

                let s_i = cauchy_from_f_and_pk1(&f_i, &p_i);
                let asym = frob(&sub(&s_i, &transpose(&s_i)));
                sigma_asym_max = sigma_asym_max.max(asym);
                sigmas_int.push(s_i);

                for r in 0..3 {
                    for c in 0..3 {
                        sigma_sum[r][c] += s_i[r][c];
                        p_sum[r][c] += p_i[r][c];
                    }
                }
                w_sum += nh.energy(&f_i).unwrap_or(f64::NAN);
            }

            let inv_n = 1.0 / (n_interior.max(1) as f64);
            let mut sigma_mean = [[0.0f64; 3]; 3];
            let mut p_mean = [[0.0f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    sigma_mean[r][c] = sigma_sum[r][c] * inv_n;
                    p_mean[r][c] = p_sum[r][c] * inv_n;
                }
            }
            let w_corr_mean = w_sum * inv_n;

            let mut sigma_spread_max = 0.0f64;
            for s_i in &sigmas_int {
                sigma_spread_max = sigma_spread_max.max(frob(&sub(s_i, &sigma_mean)));
            }

            let mut f_deep_max = 0.0f64;
            let mut f_net = [0.0f64; 3];
            for (i, &is_deep) in deep.iter().enumerate().take(nlocal) {
                let fi = corr_force_on_point(
                    i,
                    &atoms,
                    &pd,
                    &corr,
                    &bond_store,
                    &table,
                    &corr_cfg,
                    &domain,
                    &corr_map,
                );
                for k in 0..3 {
                    f_net[k] += fi[k];
                }
                if is_deep {
                    f_deep_max = f_deep_max.max(norm(&fi));
                }
            }
            let f_net_norm = norm(&f_net);
            let p_mean_norm = frob(&p_mean);

            (
                n_valid_int,
                f_err_max,
                sigma_mean,
                sigma_spread_max,
                sigma_asym_max,
                w_corr_mean,
                f_deep_max,
                f_net_norm,
                p_mean_norm,
            )
        };

        let stress_scale = if p_mean_norm > 1.0e-9 * mat.youngs_mod {
            p_mean_norm
        } else {
            mat.youngs_mod
        };
        let f_scale = stress_scale * dx * dx;
        let f_deep_rel = f_deep_max / f_scale;
        let f_net_rel = f_net_norm / ((nlocal as f64) * f_scale);

        println!(
            "CORR_CASE name={} kind={} param={:.17e} param2={:.17e} n_valid_int={} \
f_err_max={:.17e} s11={:.17e} s22={:.17e} s33={:.17e} s12={:.17e} s13={:.17e} s23={:.17e} \
sigma_spread_max={:.17e} sigma_asym_max={:.17e} w_corr={:.17e} \
f_deep_max={:.17e} f_deep_rel={:.17e} f_net_rel={:.17e}",
            case.name,
            case.kind,
            case.param,
            case.param2,
            n_valid_int,
            f_err_max,
            sigma_mean[0][0],
            sigma_mean[1][1],
            sigma_mean[2][2],
            sigma_mean[0][1],
            sigma_mean[0][2],
            sigma_mean[1][2],
            sigma_spread_max,
            sigma_asym_max,
            w_corr_mean,
            f_deep_max,
            f_deep_rel,
            f_net_rel,
        );
    }
}

fn measure_lps(
    mut atoms: ResMut<Atom>,
    registry: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    state_cfg: Res<StateConfig>,
    comm: Res<CommResource>,
    mut done: ResMut<Done>,
) {
    if done.0 {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    if nlocal == 0 {
        return;
    }
    {
        let st = registry.expect::<PeriStateAtom>("measure_lps");
        if !st.weighted_volume.iter().take(nlocal).any(|&m| m > 0.0) {
            return;
        }
    }
    done.0 = true;

    assert_eq!(atoms.len(), nlocal, "pd_corr_finite_strain expects one rank");
    assert_eq!(comm.size(), 1, "pd_corr_finite_strain expects one rank");

    let delta = table.horizon;
    let mat = table.materials[0].clone();
    let dx = {
        let pd = registry.expect::<PeriAtom>("measure_lps");
        cell_spacing(pd.volume[0])
    };

    let (interior, deep, m_max) = {
        let st = registry.expect::<PeriStateAtom>("measure_lps");
        let bond_store = registry.expect::<BondStore>("measure_lps");
        let map = TagIndex::build(&atoms);
        let m_max = st
            .weighted_volume
            .iter()
            .take(nlocal)
            .copied()
            .fold(0.0f64, f64::max);
        let interior: Vec<bool> = (0..nlocal)
            .map(|i| st.weighted_volume[i] >= (1.0 - INTERIOR_SLACK) * m_max)
            .collect();
        let deep: Vec<bool> = (0..nlocal)
            .map(|i| {
                interior[i]
                    && bond_store.bonds[i].iter().all(|b| {
                        map.get(b.partner_tag)
                            .map(|j| j >= nlocal || interior[j])
                            .unwrap_or(true)
                    })
            })
            .collect();
        (interior, deep, m_max)
    };
    let n_interior = interior.iter().filter(|&&b| b).count();
    let n_deep = deep.iter().filter(|&&b| b).count();

    println!(
        "MESH npoints={nlocal} n_interior={n_interior} n_deep={n_deep} dx={dx:.17e} delta={delta:.17e} m_ratio={:.6} m_max={m_max:.17e}",
        delta / dx
    );
    println!(
        "MATERIAL E={:.17e} nu={:.17e} K={:.17e} mu={:.17e}",
        mat.youngs_mod, mat.poisson_ratio, mat.bulk_modulus, mat.shear_modulus
    );

    let ref_pos: Vec<[f64; 3]> = {
        let pd = registry.expect::<PeriAtom>("measure_lps");
        (0..atoms.len()).map(|i| pd.ref_pos[i]).collect()
    };

    for case in &small_strain_cases() {
        for i in 0..atoms.len() {
            let y = mul_vec(&case.f_exact, &ref_pos[i]);
            atoms.pos[i][0] = y[0] as Real;
            atoms.pos[i][1] = y[1] as Real;
            atoms.pos[i][2] = y[2] as Real;
        }

        let state_map = TagIndex::build(&atoms);
        let (w_lps_mean, w_lps_dil_mean, w_lps_dev_mean, theta_lps_mean, f_lps_deep_max) = {
            let bond_store = registry.expect::<BondStore>("measure_lps");
            let pd = registry.expect::<PeriAtom>("measure_lps");
            let mut st = registry.expect_mut::<PeriStateAtom>("measure_lps");
            compute_dilatation(
                &atoms,
                &pd,
                &mut st,
                &bond_store,
                &table,
                &state_cfg,
                &state_map,
            );
            let energies = compute_energy_densities(
                &atoms,
                &pd,
                &st,
                &bond_store,
                &table,
                &state_cfg,
                &state_map,
            );
            let mut w_dil_sum = 0.0f64;
            let mut w_dev_sum = 0.0f64;
            let mut th_sum = 0.0f64;
            let mut f_lps_deep_max = 0.0f64;
            for i in 0..nlocal {
                if interior[i] {
                    w_dil_sum += energies[i][0];
                    w_dev_sum += energies[i][1];
                    th_sum += st.theta[i];
                }
                if deep[i] {
                    let fi = state_force_on_point(
                        i,
                        &atoms,
                        &pd,
                        &st,
                        &bond_store,
                        &table,
                        &state_cfg,
                        &state_map,
                    );
                    f_lps_deep_max = f_lps_deep_max.max(norm(&fi));
                }
            }
            let inv_n = 1.0 / (n_interior.max(1) as f64);
            let w_dil = w_dil_sum * inv_n;
            let w_dev = w_dev_sum * inv_n;
            (w_dil + w_dev, w_dil, w_dev, th_sum * inv_n, f_lps_deep_max)
        };

        println!(
            "LPS_CASE name={} param={:.17e} w_lps={:.17e} w_lps_dil={:.17e} \
w_lps_dev={:.17e} theta_lps={:.17e} f_lps_deep_max={:.17e}",
            case.name,
            case.param,
            w_lps_mean,
            w_lps_dil_mean,
            w_lps_dev_mean,
            theta_lps_mean,
            f_lps_deep_max,
        );
    }
}
