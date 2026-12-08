//! Correspondence force vector states with zero-energy-mode (hourglass)
//! stabilisation for state-based peridynamics.

use std::f64::consts::PI;

use crate::tensor::{mul, Mat3, Vec3};

#[inline]
fn mat_vec_mul(m: &Mat3, v: &Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Computes the correspondence force vector state for a single bond.
///
/// Formula:
/// ```text
/// T_j = omega_j * (P * K^{-1}) * xi_j
/// ```
/// where `pk_inv = P * K^{-1}`, `xi` is the reference bond vector, and `omega`
/// is the scalar influence value.
///
/// Primary source: Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E. (2007),
/// "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*, 88(2), 151-184,
/// doi:10.1007/s10659-007-9125-1.
#[inline]
pub fn correspondence_bond_force_state(pk_inv: &Mat3, xi: &Vec3, omega: f64) -> Vec3 {
    let v = mat_vec_mul(pk_inv, xi);
    [omega * v[0], omega * v[1], omega * v[2]]
}

/// Computes the correspondence force vector state for each bond in a family.
///
/// Formula:
/// ```text
/// T_j = omega_j * P * K^{-1} * xi_j
/// ```
/// where `P` (`pk1`) is the first Piola-Kirchhoff stress tensor, `K^{-1}` (`k_inv`)
/// is the inverse of the reference shape tensor `K = sum_j omega_j (xi_j (x) xi_j) V_j`,
/// `xi_j` is the reference bond vector, and `omega_j` is the scalar influence value.
///
/// Primary source: Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E. (2007),
/// "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*, 88(2), 151-184,
/// doi:10.1007/s10659-007-9125-1.
///
/// # Panics
/// Panics if `xi.len() != omega.len()`.
pub fn correspondence_force_states(
    pk1: &Mat3,
    k_inv: &Mat3,
    xi: &[Vec3],
    omega: &[f64],
) -> Vec<Vec3> {
    assert_eq!(xi.len(), omega.len(), "xi and omega must have equal length");
    let pk_inv = mul(pk1, k_inv);
    xi.iter()
        .zip(omega.iter())
        .map(|(xi_j, &w_j)| correspondence_bond_force_state(&pk_inv, xi_j, w_j))
        .collect()
}

/// Computes the zero-energy-mode (hourglass) stabilisation force vector state
/// for a single bond.
///
/// Formula:
/// ```text
/// z_j   = y_j - F * xi_j
/// T_s_j = g * c_bond * omega_j * z_j
/// ```
///
/// See [`stabilisation_force_states`] for the dimensional consistency requirement
/// on `c_bond * omega`.
///
/// Primary sources:
/// - Littlewood, D. J. (2010), "Simulation of Dynamic Fracture Using Peridynamics,
///   Finite Element Modeling, and Contact", *Proc. ASME IMECE 2010*, Vol. 9,
///   pp. 209-217, doi:10.1115/IMECE2010-40621.
/// - Silling, S. A. (2017), "Stability of peridynamic correspondence material
///   models and their particle discretizations", *Comput. Methods Appl. Mech.
///   Eng.* 322, 42-57, doi:10.1016/j.cma.2017.03.043 (Section 4, non-uniform
///   deformation state `z = Y - F xi`).
#[inline]
pub fn stabilisation_bond_force_state(
    f: &Mat3,
    xi: &Vec3,
    y: &Vec3,
    omega: f64,
    c_bond: f64,
    g: f64,
) -> Vec3 {
    let f_xi = mat_vec_mul(f, xi);
    let s = g * c_bond * omega;
    [s * (y[0] - f_xi[0]), s * (y[1] - f_xi[1]), s * (y[2] - f_xi[2])]
}

/// Computes the zero-energy-mode (hourglass) stabilisation force vector state
/// by penalising the non-affine part of the deformation state.
///
/// Formula:
/// ```text
/// z_j     = y_j - F * xi_j
/// T_s_j   = g * c_bond * omega_j * z_j
/// ```
/// where `F` (`f`) is the approximate deformation gradient, `xi_j` is the reference
/// bond vector, `y_j` is the deformed bond vector, `omega_j` is the influence value,
/// `c_bond` is the stabilisation stiffness modulus, and `g` is a dimensionless
/// stabilisation gain (`g = 0` disables stabilisation).
///
/// **Dimensional consistency:** Because `T_corr = omega_j * P * K^{-1} * xi_j` has
/// units of `[N/m^6]` and `z_j = y_j - F * xi_j` has units of `[m]`, the product
/// `c_bond * omega_j` must have units of `[N/m^7]`. Specifically:
/// - With `omega_j = 1 / |xi_j|` (units `[1/m]`, as in `shape.rs`), `c_bond` has
///   units `[N/m^6]`, matching [`micromodulus_3d`] (`18 * K / (pi * delta^4)`).
/// - With a dimensionless influence function `omega_j` (as in Silling 2017),
///   `c_bond` must have units `[N/m^7]` (e.g., `micromodulus_3d(K, delta) / delta`
///   `= 18 * K / (pi * delta^5)`).
///
/// Primary sources:
/// - Littlewood, D. J. (2010), "Simulation of Dynamic Fracture Using Peridynamics,
///   Finite Element Modeling, and Contact", *Proc. ASME IMECE 2010*, Vol. 9,
///   pp. 209-217, doi:10.1115/IMECE2010-40621.
/// - Silling, S. A. (2017), "Stability of peridynamic correspondence material
///   models and their particle discretizations", *Comput. Methods Appl. Mech.
///   Eng.* 322, 42-57, doi:10.1016/j.cma.2017.03.043 (Section 4, non-uniform
///   deformation state `z = Y - F xi`).
///
/// # Panics
/// Panics if `xi`, `y`, and `omega` do not all have the same length.
pub fn stabilisation_force_states(
    f: &Mat3,
    xi: &[Vec3],
    y: &[Vec3],
    omega: &[f64],
    c_bond: f64,
    g: f64,
) -> Vec<Vec3> {
    assert_eq!(xi.len(), y.len(), "xi and y must have equal length");
    assert_eq!(xi.len(), omega.len(), "xi and omega must have equal length");
    xi.iter()
        .zip(y.iter())
        .zip(omega.iter())
        .map(|((xi_j, y_j), &w_j)| stabilisation_bond_force_state(f, xi_j, y_j, w_j, c_bond, g))
        .collect()
}

/// Returns the 3D bond-based micromodulus `c` for bulk modulus `K` (`bulk`) and
/// horizon `delta`, commonly used as `c_bond` in stabilisation force states.
///
/// Formula:
/// ```text
/// c = 18 * K / (pi * delta^4)
/// ```
///
/// Primary source: Silling, S. A., & Askari, E. (2005), "A meshfree method based on
/// the peridynamic model of solid mechanics", *Computers & Structures*, 83(17-18), 1526-1535,
/// doi:10.1016/j.compstruc.2004.11.026.
///
/// # Panics
/// Panics if `delta <= 0.0`.
pub fn micromodulus_3d(bulk: f64, delta: f64) -> f64 {
    assert!(delta > 0.0, "horizon delta must be positive");
    18.0 * bulk / (PI * delta.powi(4))
}

/// Computes the net peridynamic internal force density at a material point from
/// the pairwise force vector states across its family.
///
/// Formula:
/// ```text
/// L_i = sum_j (T_ij - T_ji) * V_j
/// ```
/// where `T_ij` (`t_ij`) is the force state at point `i` for bond `j - i`,
/// `T_ji` (`t_ji`) is the force state at point `j` for bond `i - j`, and
/// `V_j` (`vol`) is the nodal volume of neighbour `j`.
///
/// Primary source: Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E. (2007),
/// "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*, 88(2), 151-184,
/// doi:10.1007/s10659-007-9125-1.
///
/// # Panics
/// Panics if `t_ij`, `t_ji`, and `vol` do not all have the same length.
pub fn net_force_density(t_ij: &[Vec3], t_ji: &[Vec3], vol: &[f64]) -> Vec3 {
    assert_eq!(t_ij.len(), t_ji.len(), "t_ij and t_ji must have equal length");
    assert_eq!(t_ij.len(), vol.len(), "t_ij and vol must have equal length");
    let mut acc = [0.0; 3];
    for ((a, b), &v) in t_ij.iter().zip(t_ji.iter()).zip(vol.iter()) {
        acc[0] += (a[0] - b[0]) * v;
        acc[1] += (a[1] - b[1]) * v;
        acc[2] += (a[2] - b[2]) * v;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{det, inverse, transpose};

    fn cubic_family() -> (Vec<Vec3>, Vec<f64>, Vec<f64>) {
        let mut xi = Vec::new();
        let mut omega = Vec::new();
        let mut vol = Vec::new();
        for ix in -3_i32..=3 {
            for iy in -3_i32..=3 {
                for iz in -3_i32..=3 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    if ix * ix + iy * iy + iz * iz <= 9 {
                        xi.push([ix as f64, iy as f64, iz as f64]);
                        omega.push(1.0);
                        vol.push(1.0);
                    }
                }
            }
        }
        (xi, omega, vol)
    }

    fn shape_tensor(xi: &[Vec3], omega: &[f64], vol: &[f64]) -> Mat3 {
        let mut k = [[0.0; 3]; 3];
        for ((x, &w), &v) in xi.iter().zip(omega.iter()).zip(vol.iter()) {
            let wv = w * v;
            for r in 0..3 {
                for c in 0..3 {
                    k[r][c] += wv * x[r] * x[c];
                }
            }
        }
        k
    }

    fn best_fit_f(xi: &[Vec3], y: &[Vec3], omega: &[f64], vol: &[f64], k_inv: &Mat3) -> Mat3 {
        let mut n = [[0.0; 3]; 3];
        for (((x, yj), &w), &v) in xi.iter().zip(y.iter()).zip(omega.iter()).zip(vol.iter()) {
            let wv = w * v;
            for r in 0..3 {
                for c in 0..3 {
                    n[r][c] += wv * yj[r] * x[c];
                }
            }
        }
        mul(&n, k_inv)
    }

    fn vec_norm(v: &Vec3) -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    fn vec_cross(a: &Vec3, b: &Vec3) -> Vec3 {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    #[test]
    fn affine_deformation_gives_zero_stabilisation_forces() {
        let (xi, omega, vol) = cubic_family();
        let k = shape_tensor(&xi, &omega, &vol);
        let k_inv = inverse(&k).expect("cubic family shape tensor must be invertible");

        let f_exact: Mat3 = [
            [1.12, 0.08, -0.05],
            [-0.04, 0.95, 0.11],
            [0.06, -0.07, 1.07],
        ];
        let y: Vec<Vec3> = xi.iter().map(|x| mat_vec_mul(&f_exact, x)).collect();
        let f_fit = best_fit_f(&xi, &y, &omega, &vol, &k_inv);

        let c_bond = micromodulus_3d(10.0, 3.0);
        let ts = stabilisation_force_states(&f_fit, &xi, &y, &omega, c_bond, 0.25);
        assert_eq!(ts.len(), xi.len());
        for t in &ts {
            assert!(
                vec_norm(t) < 1e-12,
                "expected zero stabilisation force for affine deformation, got {:?}",
                t
            );
        }
    }

    #[test]
    fn non_affine_zigzag_perturbation_stabilisation_and_zero_gain() {
        let (xi, omega, vol) = cubic_family();
        let k = shape_tensor(&xi, &omega, &vol);
        let k_inv = inverse(&k).expect("cubic family shape tensor must be invertible");

        let f_base: Mat3 = [
            [1.05, -0.03, 0.02],
            [0.04, 0.98, -0.05],
            [-0.02, 0.06, 1.03],
        ];

        // Even-parity zig-zag perturbation: dy(-xi) = +dy(xi), so sum_j dy_j (x) xi_j = 0.
        let mut y = Vec::with_capacity(xi.len());
        let mut dy_list = Vec::with_capacity(xi.len());
        for x in &xi {
            let ix = x[0].round() as i32;
            let iy = x[1].round() as i32;
            let iz = x[2].round() as i32;
            let s0 = if (ix + iy + iz).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let s1 = if (ix + iy).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let s2 = if (iy + iz).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let dy = [0.05 * s0, -0.03 * s1, 0.02 * s2];
            let f_xi = mat_vec_mul(&f_base, x);
            y.push([f_xi[0] + dy[0], f_xi[1] + dy[1], f_xi[2] + dy[2]]);
            dy_list.push(dy);
        }

        let f_fit = best_fit_f(&xi, &y, &omega, &vol, &k_inv);
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (f_fit[r][c] - f_base[r][c]).abs() < 1e-12,
                    "best-fit F should be unchanged by even zig-zag mode: fit={}, base={}",
                    f_fit[r][c],
                    f_base[r][c]
                );
            }
        }

        let c_bond = micromodulus_3d(10.0, 3.0);
        let g = 0.25;
        let ts = stabilisation_force_states(&f_fit, &xi, &y, &omega, c_bond, g);
        for (j, t) in ts.iter().enumerate() {
            let expected_mag = g * c_bond * omega[j] * vec_norm(&dy_list[j]);
            assert!(expected_mag > 1e-3);
            assert!(
                (vec_norm(t) - expected_mag).abs() < 1e-12,
                "bond {} stabilisation magnitude mismatch: got {}, expected {}",
                j,
                vec_norm(t),
                expected_mag
            );
        }

        let ts_zero = stabilisation_force_states(&f_fit, &xi, &y, &omega, c_bond, 0.0);
        for t in &ts_zero {
            assert!(
                vec_norm(t) < 1e-15,
                "expected zero stabilisation force when g=0, got {:?}",
                t
            );
        }
    }

    #[test]
    fn correspondence_angular_momentum_balance_for_symmetric_cauchy() {
        let (xi, omega, vol) = cubic_family();
        let k = shape_tensor(&xi, &omega, &vol);
        let k_inv = inverse(&k).expect("cubic family shape tensor must be invertible");

        let f: Mat3 = [
            [1.15, 0.12, -0.06],
            [-0.08, 0.92, 0.14],
            [0.05, -0.09, 1.08],
        ];
        let y: Vec<Vec3> = xi.iter().map(|x| mat_vec_mul(&f, x)).collect();

        // Symmetric Cauchy stress tensor.
        let sigma: Mat3 = [
            [120.0, -35.0, 22.0],
            [-35.0, 85.0, 40.0],
            [22.0, 40.0, 150.0],
        ];
        let j_det = det(&f);
        assert!(j_det > 0.0);
        let f_inv = inverse(&f).expect("F must be invertible");
        let f_inv_t = transpose(&f_inv);
        let sigma_finvt = mul(&sigma, &f_inv_t);
        let mut pk1 = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                pk1[r][c] = j_det * sigma_finvt[r][c];
            }
        }

        let t_states = correspondence_force_states(&pk1, &k_inv, &xi, &omega);

        let mut moment = [0.0; 3];
        let mut ref_scale = 0.0;
        for ((yj, tj), &v) in y.iter().zip(t_states.iter()).zip(vol.iter()) {
            let c = vec_cross(yj, tj);
            moment[0] += c[0] * v;
            moment[1] += c[1] * v;
            moment[2] += c[2] * v;
            ref_scale += vec_norm(yj) * vec_norm(tj) * v;
        }

        assert!(ref_scale > 0.0);
        let rel_err = vec_norm(&moment) / ref_scale;
        assert!(
            rel_err < 1e-10,
            "angular momentum balance violated: rel_err = {} (moment = {:?})",
            rel_err,
            moment
        );
    }

    #[test]
    fn correspondence_force_states_are_linear_in_pk1() {
        let (xi, omega, vol) = cubic_family();
        let k = shape_tensor(&xi, &omega, &vol);
        let k_inv = inverse(&k).expect("cubic family shape tensor must be invertible");

        let p1: Mat3 = [
            [10.0, -3.5, 2.2],
            [1.4, 8.0, -4.1],
            [-2.7, 5.3, 12.5],
        ];
        let p2: Mat3 = [
            [-4.2, 7.1, 0.8],
            [6.3, -2.9, 3.4],
            [1.9, -8.6, 5.0],
        ];
        let alpha = 2.3;
        let beta = -1.7;

        let mut p_comb = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                p_comb[r][c] = alpha * p1[r][c] + beta * p2[r][c];
            }
        }

        let t1 = correspondence_force_states(&p1, &k_inv, &xi, &omega);
        let t2 = correspondence_force_states(&p2, &k_inv, &xi, &omega);
        let t_comb = correspondence_force_states(&p_comb, &k_inv, &xi, &omega);

        for j in 0..xi.len() {
            let expected = [
                alpha * t1[j][0] + beta * t2[j][0],
                alpha * t1[j][1] + beta * t2[j][1],
                alpha * t1[j][2] + beta * t2[j][2],
            ];
            let diff = [
                t_comb[j][0] - expected[0],
                t_comb[j][1] - expected[1],
                t_comb[j][2] - expected[2],
            ];
            assert!(
                vec_norm(&diff) < 1e-12,
                "linearity mismatch at bond {}: got {:?}, expected {:?}",
                j,
                t_comb[j],
                expected
            );
        }
    }

    #[test]
    fn micromodulus_and_net_force_density_values() {
        let bulk = 12.0;
        let delta = 2.0;
        let expected_c = 18.0 * bulk / (PI * 16.0);
        assert!((micromodulus_3d(bulk, delta) - expected_c).abs() < 1e-12);

        let t_ij = [[1.0, 2.0, -3.0], [4.0, -1.0, 0.5]];
        let t_ji = [[-0.5, 1.0, 1.0], [2.0, 3.0, -1.5]];
        let vol = [2.0, 0.5];
        let l = net_force_density(&t_ij, &t_ji, &vol);
        // Bond 0: [1.5, 1.0, -4.0] * 2.0 = [3.0, 2.0, -8.0]
        // Bond 1: [2.0, -4.0, 2.0] * 0.5 = [1.0, -2.0, 1.0]
        // Sum:    [4.0, 0.0, -7.0]
        let expected_l = [4.0, 0.0, -7.0];
        let diff = [
            l[0] - expected_l[0],
            l[1] - expected_l[1],
            l[2] - expected_l[2],
        ];
        assert!(vec_norm(&diff) < 1e-12);

        // Uniform stress on a symmetric cubic family yields zero net force density.
        let (xi, omega, vol_c) = cubic_family();
        let k = shape_tensor(&xi, &omega, &vol_c);
        let k_inv = inverse(&k).expect("cubic family shape tensor must be invertible");
        let pk1: Mat3 = [
            [15.0, -2.0, 4.0],
            [3.0, 11.0, -5.0],
            [-1.0, 6.0, 9.0],
        ];
        let t_pos = correspondence_force_states(&pk1, &k_inv, &xi, &omega);
        let t_neg: Vec<Vec3> = t_pos.iter().map(|t| [-t[0], -t[1], -t[2]]).collect();
        let l_eq = net_force_density(&t_pos, &t_neg, &vol_c);
        assert!(vec_norm(&l_eq) < 1e-12);
    }
}
