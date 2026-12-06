//! Compressible neo-Hookean hyperelastic constitutive model.
//!
//! Implements the Bonet & Wood compressible neo-Hookean strain energy density
//! and its associated first Piola-Kirchhoff and Cauchy stress tensors.
//!
//! Reference: Bonet, J., & Wood, R. D. (2008). *Nonlinear Continuum Mechanics
//! for Finite Element Analysis* (2nd ed.), Cambridge University Press, Ch. 6,
//! ISBN 978-0521838702, doi:10.1017/CBO9780511755446.

use crate::constitutive::ConstitutiveLaw;
use crate::tensor::{det, inverse, mul, trace, transpose, Mat3};

/// Compressible neo-Hookean hyperelastic material parameterized by the Lamé
/// constants `lambda` ($\lambda$) and `mu` ($\mu$).
///
/// Strain energy density (Bonet & Wood form):
/// `W(F) = (mu / 2) * (tr(F^T F) - 3) - mu * ln(J) + (lambda / 2) * (ln(J))^2`,
/// where `J = det(F) > 0`.
///
/// Reference: Bonet, J., & Wood, R. D. (2008). *Nonlinear Continuum Mechanics
/// for Finite Element Analysis* (2nd ed.), Cambridge University Press, Ch. 6,
/// ISBN 978-0521838702, doi:10.1017/CBO9780511755446.
#[derive(Clone, Copy, Debug)]
pub struct NeoHookean {
    /// First Lamé parameter ($\lambda$).
    pub lambda: f64,
    /// Second Lamé parameter / shear modulus ($\mu$).
    pub mu: f64,
}

impl NeoHookean {
    /// Constructs a [`NeoHookean`] material from Young's modulus `youngs` ($E$)
    /// and Poisson's ratio `nu` ($\nu$).
    ///
    /// Formulas:
    /// - `lambda = E * nu / ((1 + nu) * (1 - 2 * nu))`
    /// - `mu = E / (2 * (1 + nu))`
    ///
    /// Reference: Bonet, J., & Wood, R. D. (2008). *Nonlinear Continuum
    /// Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University
    /// Press, Ch. 6, ISBN 978-0521838702, doi:10.1017/CBO9780511755446.
    pub fn from_youngs(youngs: f64, nu: f64) -> Self {
        let lambda = youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = youngs / (2.0 * (1.0 + nu));
        Self { lambda, mu }
    }

    /// Evaluates the compressible neo-Hookean strain energy density `W(F)`.
    ///
    /// Formula:
    /// `W(F) = (mu / 2) * (tr(F^T F) - 3) - mu * ln(J) + (lambda / 2) * (ln(J))^2`,
    /// where `J = det(F)`.
    ///
    /// Returns `None` when `J <= 0` (or non-finite).
    ///
    /// Reference: Bonet, J., & Wood, R. D. (2008). *Nonlinear Continuum
    /// Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University
    /// Press, Ch. 6, ISBN 978-0521838702, doi:10.1017/CBO9780511755446.
    pub fn energy(&self, f: &Mat3) -> Option<f64> {
        let j = det(f);
        if !(j > 0.0) {
            return None;
        }
        let c = mul(&transpose(f), f);
        let i1 = trace(&c);
        let ln_j = j.ln();
        Some(0.5 * self.mu * (i1 - 3.0) - self.mu * ln_j + 0.5 * self.lambda * ln_j * ln_j)
    }

    /// Evaluates the first Piola-Kirchhoff stress tensor `P(F) = dW/dF`.
    ///
    /// Formula:
    /// `P(F) = mu * (F - F^-T) + lambda * ln(J) * F^-T`,
    /// where `J = det(F)`.
    ///
    /// Returns `None` when `J <= 0` (or `F` is not invertible).
    ///
    /// Reference: Bonet, J., & Wood, R. D. (2008). *Nonlinear Continuum
    /// Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University
    /// Press, Ch. 6, ISBN 978-0521838702, doi:10.1017/CBO9780511755446.
    pub fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        let j = det(f);
        if !(j > 0.0) {
            return None;
        }
        let f_inv = inverse(f)?;
        let f_inv_t = transpose(&f_inv);
        let coeff = self.lambda * j.ln() - self.mu;
        let mut p = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                p[i][k] = self.mu * f[i][k] + coeff * f_inv_t[i][k];
            }
        }
        Some(p)
    }

    /// Evaluates the Cauchy stress tensor `sigma(F)`.
    ///
    /// Formula:
    /// `sigma(F) = (1 / J) * P(F) * F^T`,
    /// where `J = det(F)` and `P(F)` is the first Piola-Kirchhoff stress.
    ///
    /// Returns `None` when `J <= 0` (or `F` is not invertible).
    ///
    /// Reference: Bonet, J., & Wood, R. D. (2008). *Nonlinear Continuum
    /// Mechanics for Finite Element Analysis* (2nd ed.), Cambridge University
    /// Press, Ch. 6, ISBN 978-0521838702, doi:10.1017/CBO9780511755446.
    pub fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        let j = det(f);
        if !(j > 0.0) {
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

impl ConstitutiveLaw for NeoHookean {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        NeoHookean::energy(self, f)
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        NeoHookean::pk1(self, f)
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        NeoHookean::cauchy(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::NeoHookean;
    use crate::tensor::{add, det, frob, identity, mul, sub, trace, transpose, zero, Mat3};

    fn sample_material() -> NeoHookean {
        NeoHookean::from_youngs(100.0, 0.3)
    }

    fn sample_finite_f() -> Mat3 {
        [
            [1.25, 0.20, -0.15],
            [0.10, 0.85, 0.25],
            [-0.12, 0.18, 1.15],
        ]
    }

    fn rodrigues_rotation(axis: [f64; 3], angle: f64) -> Mat3 {
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let [ux, uy, uz] = [axis[0] / len, axis[1] / len, axis[2] / len];
        let c = angle.cos();
        let s = angle.sin();
        let t = 1.0 - c;
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * uy * ux + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * uz * ux - s * uy, t * uz * uy + s * ux, t * uz * uz + c],
        ]
    }

    #[test]
    fn zero_stress_and_energy_at_identity() {
        let mat = sample_material();
        let id = identity();

        let w = mat.energy(&id).expect("energy at F = I");
        let p = mat.pk1(&id).expect("pk1 at F = I");
        let sigma = mat.cauchy(&id).expect("cauchy at F = I");

        assert!(w.abs() < 1e-15, "expected zero energy at F = I, got {w}");
        assert!(frob(&p) < 1e-15, "expected zero PK1 at F = I, got {}", frob(&p));
        assert!(
            frob(&sigma) < 1e-15,
            "expected zero Cauchy stress at F = I, got {}",
            frob(&sigma)
        );
    }

    #[test]
    fn small_strain_matches_linear_elasticity() {
        let mat = sample_material();
        let eps = 1e-7;
        let h: Mat3 = [
            [1.2, -0.4, 0.7],
            [-0.4, -0.5, 0.3],
            [0.7, 0.3, 0.8],
        ];
        let mut e = zero();
        for i in 0..3 {
            for j in 0..3 {
                e[i][j] = eps * h[i][j];
            }
        }
        let id = identity();
        let f = add(&id, &e);
        let sigma = mat.cauchy(&f).expect("cauchy at small strain");

        let tr_e = trace(&e);
        let mut expected = zero();
        for i in 0..3 {
            for j in 0..3 {
                expected[i][j] = mat.lambda * tr_e * id[i][j] + 2.0 * mat.mu * e[i][j];
            }
        }

        let rel_err = frob(&sub(&sigma, &expected)) / frob(&expected);
        assert!(
            rel_err < 1e-5,
            "small-strain Cauchy stress relative error {rel_err} exceeded 1e-5"
        );
    }

    #[test]
    fn pk1_matches_central_finite_difference_of_energy() {
        let mat = sample_material();
        let f = sample_finite_f();
        let p = mat.pk1(&f).expect("pk1 at finite strain");
        let step = 1e-6;

        let mut fd = zero();
        for i in 0..3 {
            for j in 0..3 {
                let mut f_plus = f;
                let mut f_minus = f;
                f_plus[i][j] += step;
                f_minus[i][j] -= step;
                let w_plus = mat.energy(&f_plus).expect("energy(F + h E_ij)");
                let w_minus = mat.energy(&f_minus).expect("energy(F - h E_ij)");
                fd[i][j] = (w_plus - w_minus) / (2.0 * step);

                let rel_err = (p[i][j] - fd[i][j]).abs() / p[i][j].abs();
                assert!(
                    rel_err < 1e-6,
                    "component ({i},{j}) relative error {rel_err} exceeded 1e-6 (analytic={}, fd={})",
                    p[i][j],
                    fd[i][j]
                );
            }
        }

        let total_rel_err = frob(&sub(&p, &fd)) / frob(&p);
        assert!(
            total_rel_err < 1e-6,
            "overall PK1 relative error {total_rel_err} exceeded 1e-6"
        );
    }

    #[test]
    fn pk1_is_objective_under_superposed_rotation() {
        let mat = sample_material();
        let f = sample_finite_f();
        let q = rodrigues_rotation([1.0, 2.0, -1.5], 1.1);

        assert!(frob(&sub(&mul(&transpose(&q), &q), &identity())) < 1e-14);
        assert!((det(&q) - 1.0).abs() < 1e-14);

        let qf = mul(&q, &f);
        let p_qf = mat.pk1(&qf).expect("pk1(Q F)");
        let q_pf = mul(&q, &mat.pk1(&f).expect("pk1(F)"));

        let err = frob(&sub(&p_qf, &q_pf));
        assert!(
            err < 1e-12,
            "objectivity error ||P(Q F) - Q P(F)||_F = {err} exceeded 1e-12"
        );
    }

    #[test]
    fn cauchy_stress_is_symmetric() {
        let mat = sample_material();
        let f = sample_finite_f();
        let sigma = mat.cauchy(&f).expect("cauchy at finite strain");
        let asym = frob(&sub(&sigma, &transpose(&sigma)));
        assert!(
            asym < 1e-12,
            "Cauchy stress asymmetry ||sigma - sigma^T||_F = {asym} exceeded 1e-12"
        );
    }

    #[test]
    fn non_positive_jacobian_returns_none() {
        let mat = sample_material();

        let singular = zero();
        assert!(mat.energy(&singular).is_none());
        assert!(mat.pk1(&singular).is_none());
        assert!(mat.cauchy(&singular).is_none());

        let inverted: Mat3 = [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        assert!(mat.energy(&inverted).is_none());
        assert!(mat.pk1(&inverted).is_none());
        assert!(mat.cauchy(&inverted).is_none());
    }
}
