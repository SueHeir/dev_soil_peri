//! Transversely isotropic Saint-Venant–Kirchhoff hyperelastic constitutive
//! model for non-ordinary state-based (correspondence) peridynamics.
//!
//! Uses a coordinate-free structural-tensor representation `M = d (x) d` for
//! an arbitrary per-point unit symmetry axis `d`, parameterized by the five
//! independent engineering constants `(E_axial, E_transverse, nu_axial,
//! nu_transverse, G_axial)`:
//!
//! ```text
//! E = 1/2 (F^T F - I)                          (Green-Lagrange strain)
//! S = lambda_t tr(E) I + 2 mu_t E
//!   + alpha (e_dd I + tr(E) M)
//!   + 2 (mu_a - mu_t) (M E + E M)
//!   + beta e_dd M                              (2nd Piola-Kirchhoff stress)
//! P = F S                                      (1st Piola-Kirchhoff stress)
//! W = 1/2 E : S                                (strain energy density)
//! ```
//!
//! where `e_dd = d . E . d`. Unlike central-force bond-based peridynamics,
//! correspondence peridynamics with this constitutive law imposes **no Cauchy
//! relations**, so all five transversely isotropic elastic constants are
//! independently selectable subject only to thermodynamic positive definiteness.
//!
//! Primary sources:
//! - Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E. (2007),
//!   "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*,
//!   88(2), 151-184, doi:10.1007/s10659-007-9125-1.
//! - Spencer, A. J. M. (1984), "Constitutive Theory for Strongly Anisotropic
//!   Solids", in *Continuum Theory of the Mechanics of Fibre-Reinforced
//!   Composites*, Springer, CISM Courses and Lectures 282, 1-32,
//!   doi:10.1007/978-3-7091-4336-0_1.
//! - Holzapfel, G. A. (2000), *Nonlinear Solid Mechanics: A Continuum Approach
//!   for Engineering*, John Wiley & Sons, Ch. 6, ISBN 978-0471823193.
//! - Ting, T. C. T. (1996), *Anisotropic Elasticity: Theory and Applications*,
//!   Oxford University Press, ISBN 978-0195074475,
//!   doi:10.1093/oso/9780195074475.001.0001.

use crate::constitutive::ConstitutiveLaw;
use crate::tensor::{det, mul, trace, transpose, Mat3, Vec3};

/// Normalises a 3-D direction vector to unit length, returning `None` if zero
/// or non-finite.
#[inline]
pub fn normalise_direction(d: Vec3) -> Option<Vec3> {
    let n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if !n2.is_finite() || n2 == 0.0 {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    Some([d[0] * inv, d[1] * inv, d[2] * inv])
}

/// Analytic elastic plane-wave speeds (in m/s) for a transversely isotropic
/// medium with density `rho`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransverselyIsotropicWaveSpeeds {
    /// Longitudinal (P) wave speed along the symmetry axis `d`: `sqrt(C_33 / rho)`.
    pub c_l_axial: f64,
    /// Longitudinal (P) wave speed perpendicular to `d`: `sqrt(C_11 / rho)`.
    pub c_l_transverse: f64,
    /// Shear (S) wave speed along `d` (or polarized along `d` propagating across `d`): `sqrt(C_44 / rho)`.
    pub c_t_axial: f64,
    /// In-plane shear (SH) wave speed propagating and polarized in the isotropy plane: `sqrt(C_66 / rho)`.
    pub c_t_transverse: f64,
}

/// 5-constant transversely isotropic Saint-Venant–Kirchhoff hyperelastic
/// material usable through [`crate::plugin::PeriCorrPlugin`].
///
/// The principal symmetry axis `d` is supplied per evaluation (from each
/// point's `PeriCorrAtom::direction[i]`), so the orientation field can vary
/// arbitrarily through a body.
#[derive(Clone, Copy, Debug)]
pub struct TransverselyIsotropic {
    /// Young's modulus along the symmetry axis `d` (`E_a` or `E_1`).
    pub e_axial: f64,
    /// Young's modulus in the plane of isotropy perpendicular to `d` (`E_t` or `E_2`).
    pub e_transverse: f64,
    /// Axial-to-transverse Poisson's ratio (`nu_a` or `nu_12`): transverse
    /// contraction per unit axial extension under uniaxial stress along `d`.
    pub nu_axial: f64,
    /// Transverse in-plane Poisson's ratio (`nu_t` or `nu_23`).
    pub nu_transverse: f64,
    /// Axial shear modulus (`G_a` or `G_12`).
    pub g_axial: f64,

    // Canonical stiffness components in the d = e_3 frame (Voigt xx,yy,zz,yz,xz,xy):
    /// `C_11 = C_22`
    pub c11: f64,
    /// `C_12`
    pub c12: f64,
    /// `C_13 = C_23`
    pub c13: f64,
    /// `C_33`
    pub c33: f64,
    /// `C_44 = C_55 = G_axial`
    pub c44: f64,
    /// `C_66 = (C_11 - C_12) / 2 = E_transverse / (2 (1 + nu_transverse))`
    pub c66: f64,

    // Structural-tensor invariants:
    lambda_t: f64,
    mu_t: f64,
    mu_a: f64,
    alpha: f64,
    beta: f64,
}

impl TransverselyIsotropic {
    /// Constructs a [`TransverselyIsotropic`] constitutive model from the five
    /// independent engineering constants, verifying thermodynamic positive
    /// definiteness of the 6×6 elasticity tensor.
    ///
    /// Positive definiteness requires:
    /// - `e_axial > 0`, `e_transverse > 0`, `g_axial > 0`,
    /// - `-1 < nu_transverse < 1`,
    /// - `1 - nu_transverse - 2 * (e_transverse / e_axial) * nu_axial^2 > 0`.
    pub fn from_engineering(
        e_axial: f64,
        e_transverse: f64,
        nu_axial: f64,
        nu_transverse: f64,
        g_axial: f64,
    ) -> Result<Self, String> {
        if !(e_axial.is_finite() && e_axial > 0.0) {
            return Err(format!("e_axial must be finite and > 0, got {e_axial}"));
        }
        if !(e_transverse.is_finite() && e_transverse > 0.0) {
            return Err(format!(
                "e_transverse must be finite and > 0, got {e_transverse}"
            ));
        }
        if !(g_axial.is_finite() && g_axial > 0.0) {
            return Err(format!("g_axial must be finite and > 0, got {g_axial}"));
        }
        if !nu_axial.is_finite() || !nu_transverse.is_finite() {
            return Err(format!(
                "Poisson ratios must be finite, got nu_axial={nu_axial}, nu_transverse={nu_transverse}"
            ));
        }
        if nu_transverse <= -1.0 || nu_transverse >= 1.0 {
            return Err(format!(
                "nu_transverse must lie in (-1, 1), got {nu_transverse}"
            ));
        }

        let ratio = e_transverse / e_axial;
        let pd_factor = 1.0 - nu_transverse - 2.0 * ratio * nu_axial * nu_axial;
        if pd_factor <= 0.0 {
            return Err(format!(
                "transversely isotropic tensor is not positive definite: 1 - nu_t - 2*(E_t/E_a)*nu_a^2 = {pd_factor} <= 0"
            ));
        }

        let delta = (1.0 + nu_transverse) * pd_factor;
        let c11 = e_transverse * (1.0 - ratio * nu_axial * nu_axial) / delta;
        let c12 = e_transverse * (nu_transverse + ratio * nu_axial * nu_axial) / delta;
        let c13 = e_transverse * nu_axial * (1.0 + nu_transverse) / delta;
        let c33 = e_axial * (1.0 - nu_transverse * nu_transverse) / delta;
        let c44 = g_axial;
        let c66 = 0.5 * (c11 - c12);

        let lambda_t = c12;
        let mu_t = c66;
        let mu_a = c44;
        let alpha = c13 - c12;
        let beta = c33 + c11 - 2.0 * c13 - 4.0 * c44;

        Ok(Self {
            e_axial,
            e_transverse,
            nu_axial,
            nu_transverse,
            g_axial,
            c11,
            c12,
            c13,
            c33,
            c44,
            c66,
            lambda_t,
            mu_t,
            mu_a,
            alpha,
            beta,
        })
    }

    /// Voigt-average bulk modulus `(2 C_11 + C_33 + 2 C_12 + 4 C_13) / 9`,
    /// useful as a scalar stiffness scale for zero-energy-mode stabilisation.
    #[inline]
    pub fn voigt_bulk_modulus(&self) -> f64 {
        (2.0 * self.c11 + self.c33 + 2.0 * self.c12 + 4.0 * self.c13) / 9.0
    }

    /// Evaluates the Green–Lagrange strain `E = 0.5 * (F^T F - I)`.
    #[inline]
    pub fn green_lagrange_strain(f: &Mat3) -> Mat3 {
        let c = mul(&transpose(f), f);
        [
            [0.5 * (c[0][0] - 1.0), 0.5 * c[0][1], 0.5 * c[0][2]],
            [0.5 * c[1][0], 0.5 * (c[1][1] - 1.0), 0.5 * c[1][2]],
            [0.5 * c[2][0], 0.5 * c[2][1], 0.5 * (c[2][2] - 1.0)],
        ]
    }

    /// Evaluates the second Piola–Kirchhoff stress `S = C(d) : E` for a
    /// symmetric strain tensor `e` and unit symmetry axis `d`.
    pub fn pk2_from_strain(&self, e: &Mat3, d: Vec3) -> Mat3 {
        let tr_e = trace(e);
        let ed = [
            e[0][0] * d[0] + e[0][1] * d[1] + e[0][2] * d[2],
            e[1][0] * d[0] + e[1][1] * d[1] + e[1][2] * d[2],
            e[2][0] * d[0] + e[2][1] * d[1] + e[2][2] * d[2],
        ];
        let e_dd = d[0] * ed[0] + d[1] * ed[1] + d[2] * ed[2];

        let iso_diag = self.lambda_t * tr_e + self.alpha * e_dd;
        let m_coeff = self.alpha * tr_e + self.beta * e_dd;
        let shear_diff = 2.0 * (self.mu_a - self.mu_t);

        let mut s = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let delta_ij = if i == j { 1.0 } else { 0.0 };
                let m_ij = d[i] * d[j];
                let me_em_ij = d[i] * ed[j] + ed[i] * d[j];
                s[i][j] = iso_diag * delta_ij
                    + 2.0 * self.mu_t * e[i][j]
                    + m_coeff * m_ij
                    + shear_diff * me_em_ij;
            }
        }
        s
    }

    /// Evaluates the strain energy density `W(F, d) = 0.5 * E : S`.
    ///
    /// Returns `None` if `det(F) <= 0` or `d` is zero/non-finite.
    pub fn energy(&self, f: &Mat3, d: Vec3) -> Option<f64> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let d_hat = normalise_direction(d)?;
        let e = Self::green_lagrange_strain(f);
        let s = self.pk2_from_strain(&e, d_hat);
        let mut double_dot = 0.0;
        for i in 0..3 {
            for k in 0..3 {
                double_dot += e[i][k] * s[i][k];
            }
        }
        Some(0.5 * double_dot)
    }

    /// Evaluates the first Piola–Kirchhoff stress tensor `P(F, d) = F * S(E, d)`.
    ///
    /// Returns `None` if `det(F) <= 0` or `d` is zero/non-finite.
    pub fn pk1(&self, f: &Mat3, d: Vec3) -> Option<Mat3> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let d_hat = normalise_direction(d)?;
        let e = Self::green_lagrange_strain(f);
        let s = self.pk2_from_strain(&e, d_hat);
        Some(mul(f, &s))
    }

    /// Evaluates the Cauchy stress tensor `sigma(F, d) = (1 / J) * P * F^T`.
    ///
    /// Returns `None` if `det(F) <= 0` or `d` is zero/non-finite.
    pub fn cauchy(&self, f: &Mat3, d: Vec3) -> Option<Mat3> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let p = self.pk1(f, d)?;
        let p_ft = mul(&p, &transpose(f));
        let inv_j = 1.0 / j;
        let mut sigma = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                sigma[i][k] = p_ft[i][k] * inv_j;
            }
        }
        Some(sigma)
    }

    /// Evaluates the small-strain 6×6 Voigt stiffness matrix `C(d)` in global
    /// coordinates for an arbitrary unit direction `d`, using engineering Voigt
    /// ordering `(xx, yy, zz, yz, xz, xy)`.
    pub fn stiffness_voigt(&self, d: Vec3) -> Option<[[f64; 6]; 6]> {
        let d_hat = normalise_direction(d)?;
        // Engineering strain modes: (eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy)
        let unit_strains: [Mat3; 6] = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]],
            [[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ];
        let mut c = [[0.0_f64; 6]; 6];
        for (col, e) in unit_strains.iter().enumerate() {
            let s = self.pk2_from_strain(e, d_hat);
            c[0][col] = s[0][0];
            c[1][col] = s[1][1];
            c[2][col] = s[2][2];
            c[3][col] = s[1][2];
            c[4][col] = s[0][2];
            c[5][col] = s[0][1];
        }
        Some(c)
    }

    /// Analytic principal elastic plane-wave speeds along and across the
    /// symmetry axis for mass density `rho` [kg/m³].
    ///
    /// # Panics
    /// Panics if `rho <= 0.0` or non-finite.
    pub fn wave_speeds(&self, rho: f64) -> TransverselyIsotropicWaveSpeeds {
        assert!(rho.is_finite() && rho > 0.0, "density rho must be > 0");
        TransverselyIsotropicWaveSpeeds {
            c_l_axial: (self.c33 / rho).sqrt(),
            c_l_transverse: (self.c11 / rho).sqrt(),
            c_t_axial: (self.c44 / rho).sqrt(),
            c_t_transverse: (self.c66 / rho).sqrt(),
        }
    }

    /// Analytic Christoffel quasi-longitudinal, quasi-transverse, and pure-SH
    /// wave speeds `(c_qL, c_qT, c_SH)` for propagation at angle `theta`
    /// between wavevector `k_hat` and symmetry axis `d`.
    ///
    /// Primary sources: Auld, B. A. (1973), *Acoustic Fields and Waves in
    /// Solids*, Vol. I, Wiley-Interscience, Ch. 7, ISBN 978-0471037002;
    /// Ting, T. C. T. (1996), *Anisotropic Elasticity: Theory and Applications*,
    /// Oxford University Press, ISBN 978-0195074475,
    /// doi:10.1093/oso/9780195074475.001.0001.
    pub fn christoffel_wave_speeds(&self, theta: f64, rho: f64) -> (f64, f64, f64) {
        assert!(rho.is_finite() && rho > 0.0, "density rho must be > 0");
        let (s, c) = theta.sin_cos();
        let s2 = s * s;
        let c2 = c * c;
        let g11 = self.c11 * s2 + self.c44 * c2;
        let g33 = self.c44 * s2 + self.c33 * c2;
        let g13 = (self.c13 + self.c44) * s * c;
        let trace_g = g11 + g33;
        let disc = ((g11 - g33) * (g11 - g33) + 4.0 * g13 * g13).sqrt();
        let lam_ql = 0.5 * (trace_g + disc);
        let lam_qt = 0.5 * (trace_g - disc);
        let lam_sh = self.c66 * s2 + self.c44 * c2;
        ((lam_ql / rho).sqrt(), (lam_qt / rho).sqrt(), (lam_sh / rho).sqrt())
    }

    /// Binds this transversely isotropic model to a fixed material direction `d`
    /// so it implements [`ConstitutiveLaw`].
    #[inline]
    pub fn with_direction(&self, direction: Vec3) -> OrientedTransverselyIsotropic {
        OrientedTransverselyIsotropic {
            model: *self,
            direction,
        }
    }
}

/// [`TransverselyIsotropic`] bound to a specific material symmetry direction `d`,
/// implementing [`ConstitutiveLaw`] for use with
/// [`crate::plugin::compute_kinematics_and_stress_with`] and
/// [`crate::plugin::compute_kinematics_and_stress_by_point`].
#[derive(Clone, Copy, Debug)]
pub struct OrientedTransverselyIsotropic {
    /// Underlying 5-constant transversely isotropic constitutive model.
    pub model: TransverselyIsotropic,
    /// Principal symmetry direction `d` (normalised on evaluation).
    pub direction: Vec3,
}

impl ConstitutiveLaw for OrientedTransverselyIsotropic {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        self.model.energy(f, self.direction)
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        self.model.pk1(f, self.direction)
    }

    #[inline]
    fn cauchy(&self, f: &Mat3) -> Option<Mat3> {
        self.model.cauchy(f, self.direction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{add, frob, identity, sub, zero};

    fn sample_ti() -> TransverselyIsotropic {
        // High-anisotropy non-Cauchy carbon-epoxy-like composite
        TransverselyIsotropic::from_engineering(140.0e9, 10.0e9, 0.30, 0.40, 5.0e9)
            .expect("valid TI parameters")
    }

    fn sample_finite_f() -> Mat3 {
        [
            [1.15, 0.08, -0.06],
            [0.04, 0.92, 0.09],
            [-0.05, 0.07, 1.12],
        ]
    }

    fn rodrigues_rotation(axis: Vec3, angle: f64) -> Mat3 {
        let [ux, uy, uz] = normalise_direction(axis).unwrap();
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * uy * ux + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * uz * ux - s * uy, t * uz * uy + s * ux, t * uz * uz + c],
        ]
    }

    fn mat_vec(m: &Mat3, v: Vec3) -> Vec3 {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    #[test]
    fn zero_energy_and_stress_at_identity() {
        let mat = sample_ti();
        let id = identity();
        let d = normalise_direction([1.0, -2.0, 3.0]).unwrap();
        assert!(mat.energy(&id, d).unwrap().abs() < 1e-15);
        assert!(frob(&mat.pk1(&id, d).unwrap()) < 1e-15);
        assert!(frob(&mat.cauchy(&id, d).unwrap()) < 1e-15);
    }

    #[test]
    fn pk1_matches_finite_difference_of_energy_at_oblique_axis() {
        let mat = sample_ti();
        let f = sample_finite_f();
        let d = normalise_direction([1.0, 2.0, -1.5]).unwrap();
        let p = mat.pk1(&f, d).unwrap();
        let h = 1e-6;
        let mut fd = zero();
        for i in 0..3 {
            for j in 0..3 {
                let mut fp = f;
                let mut fm = f;
                fp[i][j] += h;
                fm[i][j] -= h;
                let wp = mat.energy(&fp, d).unwrap();
                let wm = mat.energy(&fm, d).unwrap();
                fd[i][j] = (wp - wm) / (2.0 * h);
            }
        }
        let rel_err = frob(&sub(&p, &fd)) / frob(&p);
        assert!(rel_err < 1e-6, "PK1 vs FD relative error {rel_err}");
    }

    #[test]
    fn pk1_is_objective_and_equivariant_under_rotation() {
        let mat = sample_ti();
        let f = sample_finite_f();
        let d = normalise_direction([0.3, -0.7, 1.2]).unwrap();
        let q = rodrigues_rotation([1.0, -2.0, 0.5], 0.9);
        let qt = transpose(&q);

        // Objectivity: P(Q F, d) == Q P(F, d)
        let p_qf = mat.pk1(&mul(&q, &f), d).unwrap();
        let q_pf = mul(&q, &mat.pk1(&f, d).unwrap());
        let obj_err = frob(&sub(&p_qf, &q_pf)) / frob(&q_pf);
        assert!(obj_err < 1e-12, "objectivity error {obj_err}");

        // Material axis rotation equivariance: P(Q F Q^T, Q d) == Q P(F, d) Q^T
        let f_rot = mul(&mul(&q, &f), &qt);
        let d_rot = mat_vec(&q, d);
        let p_rot = mat.pk1(&f_rot, d_rot).unwrap();
        let q_p_qt = mul(&mul(&q, &mat.pk1(&f, d).unwrap()), &qt);
        let eq_err = frob(&sub(&p_rot, &q_p_qt)) / frob(&q_p_qt);
        assert!(eq_err < 1e-12, "material equivariance error {eq_err}");
    }

    #[test]
    fn cauchy_stress_is_symmetric() {
        let mat = sample_ti();
        let f = sample_finite_f();
        let d = normalise_direction([2.0, 1.0, -3.0]).unwrap();
        let sigma = mat.cauchy(&f, d).unwrap();
        let asym = frob(&sub(&sigma, &transpose(&sigma))) / frob(&sigma);
        assert!(asym < 1e-13, "Cauchy asymmetry {asym}");
    }

    #[test]
    fn voigt_stiffness_recovers_all_five_engineering_constants() {
        let mat = sample_ti();
        let c = mat.stiffness_voigt([0.0, 0.0, 1.0]).unwrap();

        assert!((c[0][0] - mat.c11).abs() / mat.c11 < 1e-14);
        assert!((c[1][1] - mat.c11).abs() / mat.c11 < 1e-14);
        assert!((c[0][1] - mat.c12).abs() / mat.c12 < 1e-14);
        assert!((c[0][2] - mat.c13).abs() / mat.c13 < 1e-14);
        assert!((c[2][2] - mat.c33).abs() / mat.c33 < 1e-14);
        assert!((c[3][3] - mat.c44).abs() / mat.c44 < 1e-14);
        assert!((c[4][4] - mat.c44).abs() / mat.c44 < 1e-14);
        assert!((c[5][5] - mat.c66).abs() / mat.c66 < 1e-14);

        // Verify non-Cauchy: C12 != C66 (28% diff) and C13 != C44 (2.1% diff)
        assert!((c[0][1] - c[5][5]).abs() / c[0][1] > 0.1);
        assert!((c[0][2] - c[3][3]).abs() / c[0][2] > 0.01);

        // Verify uniaxial stress along z yields E_axial and nu_axial
        // sigma = diag(0, 0, sig33) => eps_zz = sig33 / E_a, eps_xx = -nu_a * eps_zz
        let eps_zz = 1e-7;
        let eps_xx = -mat.nu_axial * eps_zz;
        let f_uni = add(
            &identity(),
            &[
                [eps_xx, 0.0, 0.0],
                [0.0, eps_xx, 0.0],
                [0.0, 0.0, eps_zz],
            ],
        );
        let sig = mat.cauchy(&f_uni, [0.0, 0.0, 1.0]).unwrap();
        let e_a_meas = sig[2][2] / eps_zz;
        assert!((e_a_meas - mat.e_axial).abs() / mat.e_axial < 1e-5);
        assert!(sig[0][0].abs() / sig[2][2].abs() < 1e-5);
        assert!(sig[1][1].abs() / sig[2][2].abs() < 1e-5);
    }

    #[test]
    fn isotropic_limit_matches_lame_constants() {
        let e = 70.0e9;
        let nu = 0.33;
        let g = e / (2.0 * (1.0 + nu));
        let mat = TransverselyIsotropic::from_engineering(e, e, nu, nu, g).unwrap();
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        assert!((mat.c11 - (lam + 2.0 * g)).abs() / mat.c11 < 1e-14);
        assert!((mat.c33 - (lam + 2.0 * g)).abs() / mat.c33 < 1e-14);
        assert!((mat.c12 - lam).abs() / mat.c12 < 1e-14);
        assert!((mat.c13 - lam).abs() / mat.c13 < 1e-14);
        assert!((mat.c44 - g).abs() / mat.c44 < 1e-14);
        assert!((mat.c66 - g).abs() / mat.c66 < 1e-14);
    }

    #[test]
    fn rejects_non_positive_definite_parameters() {
        assert!(TransverselyIsotropic::from_engineering(10.0, 10.0, 0.8, 0.4, 3.0).is_err());
        assert!(TransverselyIsotropic::from_engineering(-1.0, 10.0, 0.3, 0.3, 3.0).is_err());
        assert!(TransverselyIsotropic::from_engineering(10.0, 10.0, 0.3, 1.0, 3.0).is_err());
    }

    #[test]
    fn christoffel_limits_match_principal_wave_speeds() {
        let mat = sample_ti();
        let rho = 1600.0;
        let ws = mat.wave_speeds(rho);
        let (ql0, qt0, sh0) = mat.christoffel_wave_speeds(0.0, rho);
        let (ql90, qt90, sh90) = mat.christoffel_wave_speeds(std::f64::consts::FRAC_PI_2, rho);
        assert!((ql0 - ws.c_l_axial).abs() < 1e-9);
        assert!((qt0 - ws.c_t_axial).abs() < 1e-9);
        assert!((sh0 - ws.c_t_axial).abs() < 1e-9);
        assert!((ql90 - ws.c_l_transverse).abs() < 1e-9);
        assert!((qt90 - ws.c_t_axial).abs() < 1e-9);
        assert!((sh90 - ws.c_t_transverse).abs() < 1e-9);
    }

    #[test]
    fn oriented_adapter_implements_constitutive_law() {
        let mat = sample_ti();
        let d = [1.0, 2.0, -0.5];
        let oriented = mat.with_direction(d);
        let law: &dyn ConstitutiveLaw = &oriented;
        let f: Mat3 = [[1.02, 0.01, -0.005], [0.0, 0.99, 0.008], [0.004, -0.002, 1.01]];
        assert_eq!(law.energy(&f), mat.energy(&f, d));
        assert_eq!(law.pk1(&f), mat.pk1(&f, d));
        assert_eq!(law.cauchy(&f), mat.cauchy(&f, d));
    }
}
