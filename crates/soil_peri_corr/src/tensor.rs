//! Fixed-size 3-vector and 3x3 second-order tensor arithmetic in `f64`.
//!
//! Matrices are stored in row-major order so that `a[i][j]` denotes entry
//! `A_{ij}` (row `i`, column `j`).

/// Three-component Cartesian vector `v = (v_0, v_1, v_2)`.
pub type Vec3 = [f64; 3];

/// Row-major 3x3 second-order tensor `A` with entries `A_{ij} = a[i][j]`.
pub type Mat3 = [[f64; 3]; 3];

/// Determinant magnitude threshold below which a matrix is treated as singular.
const SINGULAR_DET_THRESHOLD: f64 = 1e-300;

/// Returns the 3x3 identity tensor `I`, where `I_{ij} = delta_{ij}`.
pub fn identity() -> Mat3 {
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
}

/// Returns the 3x3 zero tensor `0`, where `0_{ij} = 0`.
pub fn zero() -> Mat3 {
    [[0.0; 3]; 3]
}

/// Returns the elementwise sum `C = A + B`, with `C_{ij} = A_{ij} + B_{ij}`.
pub fn add(a: &Mat3, b: &Mat3) -> Mat3 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1], a[0][2] + b[0][2]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1], a[1][2] + b[1][2]],
        [a[2][0] + b[2][0], a[2][1] + b[2][1], a[2][2] + b[2][2]],
    ]
}

/// Returns the elementwise difference `C = A - B`, with `C_{ij} = A_{ij} - B_{ij}`.
pub fn sub(a: &Mat3, b: &Mat3) -> Mat3 {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1], a[0][2] - b[0][2]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1], a[1][2] - b[1][2]],
        [a[2][0] - b[2][0], a[2][1] - b[2][1], a[2][2] - b[2][2]],
    ]
}

/// Returns the scalar multiple `C = s A`, with `C_{ij} = s * A_{ij}`.
pub fn scale(a: &Mat3, s: f64) -> Mat3 {
    [
        [a[0][0] * s, a[0][1] * s, a[0][2] * s],
        [a[1][0] * s, a[1][1] * s, a[1][2] * s],
        [a[2][0] * s, a[2][1] * s, a[2][2] * s],
    ]
}

/// Returns the matrix product `C = A B`, with `C_{ij} = sum_{k=0}^{2} A_{ik} B_{kj}`.
pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Returns the matrix-vector product `y = A v`, with `y_i = sum_{j=0}^{2} A_{ij} v_j`.
pub fn mul_vec(a: &Mat3, v: &Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Returns the transpose `A^T`, with `(A^T)_{ij} = A_{ji}`.
pub fn transpose(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Returns the trace `tr(A) = A_{00} + A_{11} + A_{22}`.
pub fn trace(a: &Mat3) -> f64 {
    a[0][0] + a[1][1] + a[2][2]
}

/// Returns the determinant `det(A)` via cofactor expansion along the first row:
///
/// `det(A) = A_{00}(A_{11}A_{22} - A_{12}A_{21}) - A_{01}(A_{10}A_{22} - A_{12}A_{20}) + A_{02}(A_{10}A_{21} - A_{11}A_{20})`.
pub fn det(a: &Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Returns the matrix inverse `A^{-1} = adj(A) / det(A)` using the adjugate
/// (transpose of the cofactor matrix).
///
/// Returns `None` if `|det(A)| <= 1e-300` or if `det(A)` is not finite.
pub fn inverse(a: &Mat3) -> Option<Mat3> {
    let d = det(a);
    if !d.is_finite() || d.abs() <= SINGULAR_DET_THRESHOLD {
        return None;
    }
    Some([
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d,
        ],
    ])
}

/// Returns the dyadic (outer) product `a (x) b`, with `(a (x) b)_{ij} = a_i * b_j`.
pub fn outer(a: &Vec3, b: &Vec3) -> Mat3 {
    [
        [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
        [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
        [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
    ]
}

/// Returns the Euclidean dot product `a . b = a_0 b_0 + a_1 b_1 + a_2 b_2`.
pub fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Returns the Euclidean norm `||a||_2 = sqrt(a . a)`.
pub fn norm(a: &Vec3) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}

/// Returns the Frobenius norm `||A||_F = sqrt(sum_{i=0}^{2} sum_{j=0}^{2} A_{ij}^2)`.
pub fn frob(a: &Mat3) -> f64 {
    let mut sum_sq = 0.0;
    for row in a {
        for &val in row {
            sum_sq += val * val;
        }
    }
    sum_sq.sqrt()
}

/// Returns the proper orthogonal rotation matrix `R` for a right-handed rotation
/// by `angle` radians about `axis`, using Rodrigues' rotation formula
/// (Rodrigues, O., 1840, "Des lois géométriques qui régissent les déplacements
/// d'un système solide dans l'espace...", *J. Math. Pures Appl.* (1re sér.) 5,
/// 380-440):
///
/// `R = cos(angle) I + sin(angle) [k]_x + (1 - cos(angle)) (k (x) k)`
///
/// where `k = axis / ||axis||_2` and `[k]_x` is the skew-symmetric cross-product
/// matrix of `k`. Returns the identity matrix if `||axis||_2 == 0` or is not finite.
pub fn rotation(axis: &Vec3, angle: f64) -> Mat3 {
    let n = norm(axis);
    if !n.is_finite() || n == 0.0 {
        return identity();
    }
    let k = [axis[0] / n, axis[1] / n, axis[2] / n];
    let c = angle.cos();
    let s = angle.sin();
    let t = 1.0 - c;

    [
        [
            c + k[0] * k[0] * t,
            k[0] * k[1] * t - k[2] * s,
            k[0] * k[2] * t + k[1] * s,
        ],
        [
            k[1] * k[0] * t + k[2] * s,
            c + k[1] * k[1] * t,
            k[1] * k[2] * t - k[0] * s,
        ],
        [
            k[2] * k[0] * t - k[1] * s,
            k[2] * k[1] * t + k[0] * s,
            c + k[2] * k[2] * t,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic linear congruential generator for reproducible tests.
    struct Lcg {
        state: u64,
    }

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        /// Returns a pseudo-random value in `[-1.0, 1.0]`.
        fn next_signed(&mut self) -> f64 {
            self.state = self
                .state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (self.state >> 11) as f64 / ((1u64 << 53) as f64);
            2.0 * bits - 1.0
        }

        /// Generates a diagonally dominant (well-conditioned) 3x3 matrix.
        fn well_conditioned_mat(&mut self) -> Mat3 {
            let mut m = [[0.0; 3]; 3];
            for (i, row) in m.iter_mut().enumerate() {
                for elem in row.iter_mut() {
                    *elem = self.next_signed();
                }
                row[i] += if row[i] >= 0.0 { 3.5 } else { -3.5 };
            }
            m
        }
    }

    #[test]
    fn inverse_times_matrix_is_identity() {
        let tol = 1e-12;
        let id = identity();
        let mut rng = Lcg::new(0x5EED_1234_5678_9ABC);

        for case in 0..25 {
            let a = rng.well_conditioned_mat();
            let inv = inverse(&a).expect("well-conditioned matrix must be invertible");
            let left = mul(&inv, &a);
            let right = mul(&a, &inv);

            let err_left = frob(&sub(&left, &id));
            let err_right = frob(&sub(&right, &id));
            assert!(
                err_left < tol,
                "case {case}: ||A^-1 A - I||_F = {err_left} >= {tol}"
            );
            assert!(
                err_right < tol,
                "case {case}: ||A A^-1 - I||_F = {err_right} >= {tol}"
            );
        }
    }

    #[test]
    fn inverse_returns_none_for_singular_and_non_finite() {
        let singular = [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [0.0, 1.0, -1.0],
        ];
        assert!(inverse(&singular).is_none());

        let tiny = scale(&identity(), 1e-101);
        assert!(inverse(&tiny).is_none());

        let mut non_finite = identity();
        non_finite[0][0] = f64::NAN;
        assert!(inverse(&non_finite).is_none());
    }

    #[test]
    fn rotation_has_unit_determinant_and_is_orthogonal() {
        let tol = 1e-12;
        let id = identity();
        let axes: [Vec3; 5] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, -2.0, 3.0],
            [-0.4, 0.7, -0.2],
        ];
        let angles = [0.0, 0.35, -1.23, std::f64::consts::FRAC_PI_2, std::f64::consts::PI];

        for axis in &axes {
            for &angle in &angles {
                let r = rotation(axis, angle);
                let d = det(&r);
                assert!(
                    (d - 1.0).abs() < tol,
                    "det(R) = {d}, expected 1.0 within {tol}"
                );
                let rtr = mul(&transpose(&r), &r);
                let ortho_err = frob(&sub(&rtr, &id));
                assert!(
                    ortho_err < tol,
                    "||R^T R - I||_F = {ortho_err} >= {tol}"
                );
            }
        }
    }

    #[test]
    fn determinant_is_multiplicative() {
        let tol = 1e-12;
        let mut rng = Lcg::new(0xCAFE_BABE_0000_0042);

        for case in 0..25 {
            let a = rng.well_conditioned_mat();
            let b = rng.well_conditioned_mat();
            let ab = mul(&a, &b);
            let lhs = det(&ab);
            let rhs = det(&a) * det(&b);
            let scale_ref = rhs.abs().max(1.0);
            let rel_err = (lhs - rhs).abs() / scale_ref;
            assert!(
                rel_err < tol,
                "case {case}: |det(AB) - det(A)det(B)| / max(|det(A)det(B)|, 1) = {rel_err} >= {tol}"
            );
        }
    }

    #[test]
    fn basic_vector_and_matrix_identities() {
        let tol = 1e-14;
        let u = [1.0, -2.0, 3.0];
        let v = [4.0, 5.0, -6.0];

        assert!((dot(&u, &v) - (-24.0)).abs() < tol);
        assert!((norm(&u) - 14.0_f64.sqrt()).abs() < tol);

        let op = outer(&u, &v);
        assert!((trace(&op) - dot(&u, &v)).abs() < tol);

        let w = mul_vec(&op, &v);
        let expected_scale = dot(&v, &v);
        for i in 0..3 {
            assert!((w[i] - u[i] * expected_scale).abs() < tol);
        }

        let z = zero();
        assert!(frob(&z) == 0.0);
        assert!((frob(&add(&op, &z)) - frob(&op)).abs() < tol);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::{norm, rotation};
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn finite_z_axes_preserve_quarter_turn_at_extreme_scales() {
        for z in [1e200, 1e-200] {
            let axis = [0.0, 0.0, z];
            // A right-handed quarter turn sends +x to +y.
            assert_eq!(rotation(&axis, FRAC_PI_2)[1][0], 1.0, "z={z:e}");
            assert_eq!(norm(&axis), z);
        }
    }

    #[test]
    fn ordinary_and_zero_axis_control() {
        assert_eq!(norm(&[3.0, 4.0, 0.0]), 5.0);
        assert_eq!(rotation(&[0.0, 0.0, 1.0], FRAC_PI_2)[1][0], 1.0);
        assert_eq!(rotation(&[0.0; 3], FRAC_PI_2), super::identity());
    }
}
