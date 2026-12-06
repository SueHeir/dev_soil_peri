//! Generic classical continuum constitutive law interface for correspondence
//! peridynamics.
//!
//! Any hyperelastic or finite-strain continuum constitutive model that maps a
//! deformation gradient `F` to a first Piola–Kirchhoff stress tensor `P(F)` can
//! implement [`ConstitutiveLaw`] and be used with the correspondence kinematics
//! and force-state machinery in [`crate::plugin::compute_kinematics_and_stress_with`].
//!
//! Primary source: Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E.
//! (2007), "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*,
//! 88(2), 151-184, doi:10.1007/s10659-007-9125-1.

use crate::tensor::{det, mul, transpose, Mat3};

/// Classical continuum constitutive law mapping a deformation gradient `F` to
/// strain energy density `W(F)`, first Piola–Kirchhoff stress `P(F)`, and
/// Cauchy stress `sigma(F)`.
///
/// Implementations should return `None` when `F` is outside the model's valid
/// domain (for example, `det(F) <= 0` or non-finite entries).
pub trait ConstitutiveLaw: Send + Sync {
    /// Evaluates the strain energy density `W(F)` per unit reference volume.
    fn energy(&self, f: &Mat3) -> Option<f64>;

    /// Evaluates the first Piola–Kirchhoff stress tensor `P(F) = dW/dF`.
    fn pk1(&self, f: &Mat3) -> Option<Mat3>;

    /// Evaluates the Cauchy stress tensor `sigma(F) = (1 / det(F)) * P(F) * F^T`.
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        let j = det(f);
        if !(j > 0.0) || !j.is_finite() {
            return None;
        }
        let p = self.pk1(f)?;
        let p_ft = mul(&p, &transpose(f));
        let inv_j = 1.0 / j;
        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                sigma[i][k] = p_ft[i][k] * inv_j;
            }
        }
        Some(sigma)
    }
}

impl<T: ConstitutiveLaw + ?Sized> ConstitutiveLaw for &T {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        (**self).energy(f)
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        (**self).pk1(f)
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        (**self).cauchy(f)
    }
}

impl<T: ConstitutiveLaw + ?Sized> ConstitutiveLaw for Box<T> {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        (**self).energy(f)
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        (**self).pk1(f)
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        (**self).cauchy(f)
    }
}

impl<T: ConstitutiveLaw + ?Sized> ConstitutiveLaw for std::sync::Arc<T> {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        (**self).energy(f)
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        (**self).pk1(f)
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        (**self).cauchy(f)
    }
}

#[cfg(test)]
mod tests {
    use super::ConstitutiveLaw;
    use crate::neo_hookean::NeoHookean;
    use crate::tensor::{add, frob, identity, mul, sub, trace, transpose, Mat3};

    /// Minimal Saint Venant–Kirchhoff constitutive law used to verify that
    /// non-neo-Hookean laws plug into [`ConstitutiveLaw`] cleanly.
    struct SaintVenantKirchhoff {
        lambda: f64,
        mu: f64,
    }

    impl ConstitutiveLaw for SaintVenantKirchhoff {
        fn energy(&self, f: &Mat3) -> Option<f64> {
            let c = mul(&transpose(f), f);
            let id = identity();
            let mut e = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    e[i][j] = 0.5 * (c[i][j] - id[i][j]);
                }
            }
            let tr_e = trace(&e);
            let e_frob_sq = frob(&e).powi(2);
            Some(0.5 * self.lambda * tr_e * tr_e + self.mu * e_frob_sq)
        }

        fn pk1(&self, f: &Mat3) -> Option<Mat3> {
            let c = mul(&transpose(f), f);
            let id = identity();
            let mut e = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    e[i][j] = 0.5 * (c[i][j] - id[i][j]);
                }
            }
            let tr_e = trace(&e);
            let mut s = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    s[i][j] = self.lambda * tr_e * id[i][j] + 2.0 * self.mu * e[i][j];
                }
            }
            Some(mul(f, &s))
        }
    }

    #[test]
    fn trait_object_and_custom_law_evaluate_consistently() {
        let nh = NeoHookean::from_youngs(1.0e9, 0.3);
        let svk = SaintVenantKirchhoff {
            lambda: nh.lambda,
            mu: nh.mu,
        };
        let laws: [&dyn ConstitutiveLaw; 2] = [&nh, &svk];

        // Small strain: both laws must agree with each other to O(eps).
        let eps = 1.0e-6;
        let f = add(
            &identity(),
            &[[eps, 0.5 * eps, 0.0], [0.5 * eps, -0.3 * eps, 0.0], [0.0, 0.0, 0.0]],
        );
        let p_nh = laws[0].pk1(&f).expect("nh pk1");
        let p_svk = laws[1].pk1(&f).expect("svk pk1");
        let rel = frob(&sub(&p_nh, &p_svk)) / frob(&p_nh);
        assert!(rel < 1.0e-4, "small-strain NH vs SVK rel diff = {rel}");

        let sig_svk = laws[1].cauchy(&f).expect("default cauchy");
        let asym = frob(&sub(&sig_svk, &transpose(&sig_svk)));
        assert!(asym < 1.0e-12, "default cauchy should be symmetric: {asym}");
    }
}
