//! Shape tensor and nonlocal kinematic gradients for correspondence peridynamics.
//!
//! Implements the nonlocal shape tensor, deformation gradient, and material time
//! derivative of the deformation gradient for state-based correspondence
//! peridynamics.
//!
//! Primary reference: S. A. Silling, M. Epton, O. Weckner, J. Xu, and E. Askari,
//! "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*,
//! 88(2):151-184, 2007, doi:10.1007/s10659-007-9125-1.

use crate::tensor::{inverse, mul, outer, zero, Mat3, Vec3};

/// Computes the nonlocal shape tensor `K` for a bond family.
///
/// # Formula
///
/// ```text
/// K = sum_j omega_j * (xi_j (x) xi_j) * V_j
/// ```
///
/// where `xi_j` is the reference bond vector, `omega_j` is the influence
/// function value, `V_j` is the neighbor volume, and `(x)` denotes the outer
/// product.
///
/// # Reference
///
/// S. A. Silling, M. Epton, O. Weckner, J. Xu, and E. Askari (2007),
/// "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*
/// 88(2):151-184, doi:10.1007/s10659-007-9125-1.
///
/// # Panics
///
/// Panics if `xi`, `omega`, and `vol` do not all have the same length.
pub fn shape_tensor(xi: &[Vec3], omega: &[f64], vol: &[f64]) -> Mat3 {
    assert_eq!(
        xi.len(),
        omega.len(),
        "xi and omega must have the same length"
    );
    assert_eq!(xi.len(), vol.len(), "xi and vol must have the same length");

    let mut k = zero();
    for ((x, &w), &v) in xi.iter().zip(omega.iter()).zip(vol.iter()) {
        let wv = w * v;
        let xx = outer(x, x);
        for i in 0..3 {
            for j in 0..3 {
                k[i][j] += wv * xx[i][j];
            }
        }
    }
    k
}

/// Computes the nonlocal deformation gradient `F` for a bond family.
///
/// # Formula
///
/// ```text
/// F = ( sum_j omega_j * (y_j (x) xi_j) * V_j ) * K^{-1}
/// ```
///
/// where `xi_j` is the reference bond vector, `y_j` is the deformed bond
/// vector, `omega_j` is the influence function value, `V_j` is the neighbor
/// volume, and `K` is the shape tensor from [`shape_tensor`].
///
/// Returns `None` if the shape tensor `K` is singular.
///
/// # Reference
///
/// S. A. Silling, M. Epton, O. Weckner, J. Xu, and E. Askari (2007),
/// "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*
/// 88(2):151-184, doi:10.1007/s10659-007-9125-1.
///
/// # Panics
///
/// Panics if `xi`, `y`, `omega`, and `vol` do not all have the same length.
pub fn deformation_gradient(
    xi: &[Vec3],
    y: &[Vec3],
    omega: &[f64],
    vol: &[f64],
) -> Option<Mat3> {
    assert_eq!(xi.len(), y.len(), "xi and y must have the same length");
    assert_eq!(
        xi.len(),
        omega.len(),
        "xi and omega must have the same length"
    );
    assert_eq!(xi.len(), vol.len(), "xi and vol must have the same length");

    let k = shape_tensor(xi, omega, vol);
    let k_inv = inverse(&k)?;

    let mut num = zero();
    for (((x, y_j), &w), &v) in xi
        .iter()
        .zip(y.iter())
        .zip(omega.iter())
        .zip(vol.iter())
    {
        let wv = w * v;
        let yx = outer(y_j, x);
        for i in 0..3 {
            for j in 0..3 {
                num[i][j] += wv * yx[i][j];
            }
        }
    }
    Some(mul(&num, &k_inv))
}

/// Computes the material time derivative of the nonlocal deformation gradient `Fdot`.
///
/// # Formula
///
/// ```text
/// Fdot = ( sum_j omega_j * (ydot_j (x) xi_j) * V_j ) * K^{-1}
/// ```
///
/// where `xi_j` is the reference bond vector, `ydot_j` is the deformed bond
/// velocity vector, `omega_j` is the influence function value, `V_j` is the
/// neighbor volume, and `K` is the shape tensor from [`shape_tensor`].
///
/// Returns `None` if the shape tensor `K` is singular.
///
/// # Reference
///
/// S. A. Silling, M. Epton, O. Weckner, J. Xu, and E. Askari (2007),
/// "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*
/// 88(2):151-184, doi:10.1007/s10659-007-9125-1.
///
/// # Panics
///
/// Panics if `xi`, `ydot`, `omega`, and `vol` do not all have the same length.
pub fn velocity_gradient(
    xi: &[Vec3],
    ydot: &[Vec3],
    omega: &[f64],
    vol: &[f64],
) -> Option<Mat3> {
    deformation_gradient(xi, ydot, omega, vol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{det, frob, mul_vec, norm, rotation, sub};

    const TOL: f64 = 1e-12;

    /// Builds a complete cubic-lattice family with spacing dx = 1, horizon delta = 3,
    /// influence function omega = 1 / |xi|, and nodal volume vol = 1.
    fn cubic_lattice_family() -> (Vec<Vec3>, Vec<f64>, Vec<f64>) {
        let mut xi = Vec::new();
        let mut omega = Vec::new();
        let mut vol = Vec::new();

        for ix in -3_i32..=3_i32 {
            for iy in -3_i32..=3_i32 {
                for iz in -3_i32..=3_i32 {
                    let r2 = ix * ix + iy * iy + iz * iz;
                    if r2 == 0 || r2 > 9 {
                        continue;
                    }
                    let v: Vec3 = [ix as f64, iy as f64, iz as f64];
                    let r = norm(&v);
                    xi.push(v);
                    omega.push(1.0 / r);
                    vol.push(1.0);
                }
            }
        }
        (xi, omega, vol)
    }

    fn arbitrary_affine_f() -> Mat3 {
        [
            [1.2, 0.3, -0.15],
            [-0.25, 0.95, 0.4],
            [0.1, -0.2, 1.1],
        ]
    }

    #[test]
    fn recovers_arbitrary_non_symmetric_affine_f() {
        let (xi, omega, vol) = cubic_lattice_family();
        let f_true = arbitrary_affine_f();
        assert!(det(&f_true) > 0.0);

        let y: Vec<Vec3> = xi.iter().map(|x| mul_vec(&f_true, x)).collect();
        let f_rec = deformation_gradient(&xi, &y, &omega, &vol)
            .expect("complete cubic lattice shape tensor must be invertible");

        let err = frob(&sub(&f_rec, &f_true));
        assert!(err < TOL, "expected F recovery error < {TOL}, got {err}");
    }

    #[test]
    fn recovers_pure_rotation() {
        let (xi, omega, vol) = cubic_lattice_family();
        let raw_axis: Vec3 = [1.0, 2.0, -1.5];
        let n = norm(&raw_axis);
        let axis: Vec3 = [raw_axis[0] / n, raw_axis[1] / n, raw_axis[2] / n];
        let r_true = rotation(&axis, 0.73);

        let y: Vec<Vec3> = xi.iter().map(|x| mul_vec(&r_true, x)).collect();
        let r_rec = deformation_gradient(&xi, &y, &omega, &vol)
            .expect("complete cubic lattice shape tensor must be invertible");

        let err = frob(&sub(&r_rec, &r_true));
        assert!(err < TOL, "expected rotation recovery error < {TOL}, got {err}");
    }

    #[test]
    fn collinear_family_returns_none() {
        let dir: Vec3 = [1.0, 2.0, -1.0];
        let mut xi = Vec::new();
        let mut omega = Vec::new();
        let mut vol = Vec::new();

        for k in [-3_i32, -2, -1, 1, 2, 3] {
            let s = k as f64;
            let v: Vec3 = [s * dir[0], s * dir[1], s * dir[2]];
            xi.push(v);
            omega.push(1.0 / norm(&v));
            vol.push(1.0);
        }

        let f_true = arbitrary_affine_f();
        let y: Vec<Vec3> = xi.iter().map(|x| mul_vec(&f_true, x)).collect();

        assert!(deformation_gradient(&xi, &y, &omega, &vol).is_none());
        assert!(velocity_gradient(&xi, &y, &omega, &vol).is_none());
    }

    #[test]
    fn half_space_truncated_family_recovers_affine_f() {
        let (xi_full, omega_full, vol_full) = cubic_lattice_family();
        let mut xi = Vec::new();
        let mut omega = Vec::new();
        let mut vol = Vec::new();

        for ((x, w), v) in xi_full.into_iter().zip(omega_full).zip(vol_full) {
            if x[2] >= 0.0 {
                xi.push(x);
                omega.push(w);
                vol.push(v);
            }
        }

        let f_true = arbitrary_affine_f();
        let y: Vec<Vec3> = xi.iter().map(|x| mul_vec(&f_true, x)).collect();
        let f_rec = deformation_gradient(&xi, &y, &omega, &vol)
            .expect("half-space cubic lattice shape tensor must be invertible");

        let err = frob(&sub(&f_rec, &f_true));
        assert!(
            err < TOL,
            "expected half-space F recovery error < {TOL}, got {err}"
        );
    }

    #[test]
    fn recovers_velocity_gradient() {
        let (xi, omega, vol) = cubic_lattice_family();
        let fdot_true: Mat3 = [
            [0.2, -0.4, 0.1],
            [0.3, -0.1, 0.5],
            [-0.2, 0.25, 0.05],
        ];

        let ydot: Vec<Vec3> = xi.iter().map(|x| mul_vec(&fdot_true, x)).collect();
        let fdot_rec = velocity_gradient(&xi, &ydot, &omega, &vol)
            .expect("complete cubic lattice shape tensor must be invertible");

        let err = frob(&sub(&fdot_rec, &fdot_true));
        assert!(
            err < TOL,
            "expected Fdot recovery error < {TOL}, got {err}"
        );
    }
}
