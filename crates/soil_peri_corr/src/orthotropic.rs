//! General 9-constant orthotropic Saint-Venant–Kirchhoff hyperelastic
//! constitutive model for non-ordinary state-based (correspondence)
//! peridynamics.
//!
//! Uses a per-point right-handed orthonormal material frame `(e1, e2, e3)`
//! constructed via Gram–Schmidt orthonormalisation from `(d1, d2)` with
//! `e3 = e1 x e2` (columns of the proper orthogonal matrix `Q = [e1, e2, e3]`),
//! parameterised by the nine independent engineering constants
//! `(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23)`:
//!
//! ```text
//! E         = 1/2 (F^T F - I)                  (Green–Lagrange strain)
//! E_local   = Q^T E Q                          (strain in material frame)
//! S_local   = C_local : E_local                (2nd Piola–Kirchhoff in material frame)
//! S         = Q S_local Q^T                    (2nd Piola–Kirchhoff in global frame)
//! P         = F S                              (1st Piola–Kirchhoff stress)
//! W         = 1/2 E_local : S_local            (strain energy density)
//! ```
//!
//! Unlike central-force bond-based peridynamics (`soil_peri_aniso`), correspondence
//! peridynamics with this constitutive law imposes **no Cauchy relations**
//! (`C_12 != C_66`, `C_13 != C_55`, `C_23 != C_44` independently), so all nine
//! orthotropic elastic constants are freely selectable subject only to
//! thermodynamic positive definiteness of the 6×6 elasticity tensor.
//!
//! Primary sources:
//! - Silling, S. A., Epton, M., Weckner, O., Xu, J., & Askari, E. (2007),
//!   "Peridynamic States and Constitutive Modeling", *Journal of Elasticity*,
//!   88(2), 151-184, doi:10.1007/s10659-007-9125-1.
//! - Jones, R. M. (1999), *Mechanics of Composite Materials* (2nd ed.),
//!   Taylor & Francis, Ch. 2, ISBN 978-1560327127.
//! - Lempriere, B. M. (1968), "Poisson's ratio in orthotropic materials",
//!   *AIAA Journal*, 6(11), 2226-2227, doi:10.2514/3.4974.
//! - Ting, T. C. T. (1996), *Anisotropic Elasticity: Theory and Applications*,
//!   Oxford University Press, ISBN 978-0195074475,
//!   doi:10.1093/oso/9780195074475.001.0001.
//! - Holzapfel, G. A. (2000), *Nonlinear Solid Mechanics: A Continuum Approach
//!   for Engineering*, John Wiley & Sons, Ch. 6, ISBN 978-0471823193.

use crate::constitutive::ConstitutiveLaw;
use crate::tensor::{det, dot, mul, transpose, Mat3, Vec3};
use crate::transversely_isotropic::normalise_direction;

/// Collinearity threshold for Gram–Schmidt orthonormalisation of `(d1, d2)`.
const ORTHONORMAL_COLLINEAR_TOL: f64 = 1e-12;

/// Constructs a right-handed orthonormal basis `[e1, e2, e3]` from `(d1, d2)`
/// via Gram–Schmidt orthogonalisation (`e3 = e1 x e2`).
///
/// Returns `None` if either vector is zero/non-finite or if `d1` and `d2` are
/// collinear within `1e-12`.
#[inline]
pub fn frame_axes(d1: Vec3, d2: Vec3) -> Option<[Vec3; 3]> {
    let e1 = normalise_direction(d1)?;
    let n2_sq = dot(&d2, &d2);
    if !n2_sq.is_finite() || n2_sq == 0.0 {
        return None;
    }
    let proj = dot(&d2, &e1);
    let u2 = [
        d2[0] - proj * e1[0],
        d2[1] - proj * e1[1],
        d2[2] - proj * e1[2],
    ];
    // Reproject before normalization amplifies roundoff for nearly parallel axes.
    let residual = dot(&u2, &e1);
    let u2 = [
        u2[0] - residual * e1[0],
        u2[1] - residual * e1[1],
        u2[2] - residual * e1[2],
    ];
    let u2_sq = dot(&u2, &u2);
    if !u2_sq.is_finite() || u2_sq <= (ORTHONORMAL_COLLINEAR_TOL * ORTHONORMAL_COLLINEAR_TOL) * n2_sq
    {
        return None;
    }
    let inv_u2 = 1.0 / u2_sq.sqrt();
    let e2 = [u2[0] * inv_u2, u2[1] * inv_u2, u2[2] * inv_u2];
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    Some([e1, e2, e3])
}

/// Constructs the proper orthogonal rotation matrix `Q = [e1, e2, e3]` whose
/// columns are the right-handed orthonormal material axes built from `(d1, d2)`.
///
/// A vector `v_local` in material coordinates maps to `v_global = Q v_local`,
/// and `v_local = Q^T v_global`.
#[inline]
pub fn orthonormalize_frame(d1: Vec3, d2: Vec3) -> Option<Mat3> {
    let [e1, e2, e3] = frame_axes(d1, d2)?;
    Some([
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ])
}

/// General 9-constant orthotropic Saint-Venant–Kirchhoff hyperelastic
/// constitutive model usable through [`crate::plugin::PeriCorrPlugin`].
///
/// The material orientation is supplied per evaluation as a right-handed
/// orthonormal frame `(d1, d2)` (with `d3 = d1 x d2`, read from
/// `PeriCorrAtom::direction[i]` and `PeriCorrAtom::direction2[i]`), so the
/// principal axes may vary arbitrarily through a body.
#[derive(Clone, Copy, Debug)]
pub struct Orthotropic {
    /// Young's modulus along material axis 1 (`d1`).
    pub e1: f64,
    /// Young's modulus along material axis 2 (`d2`).
    pub e2: f64,
    /// Young's modulus along material axis 3 (`d3 = d1 x d2`).
    pub e3: f64,
    /// Major Poisson's ratio `nu12 = -eps_2 / eps_1` under uniaxial stress along axis 1.
    pub nu12: f64,
    /// Major Poisson's ratio `nu13 = -eps_3 / eps_1` under uniaxial stress along axis 1.
    pub nu13: f64,
    /// Major Poisson's ratio `nu23 = -eps_3 / eps_2` under uniaxial stress along axis 2.
    pub nu23: f64,
    /// Reciprocal Poisson's ratio `nu21 = nu12 * E2 / E1`.
    pub nu21: f64,
    /// Reciprocal Poisson's ratio `nu31 = nu13 * E3 / E1`.
    pub nu31: f64,
    /// Reciprocal Poisson's ratio `nu32 = nu23 * E3 / E2`.
    pub nu32: f64,
    /// In-plane shear modulus `G12` (1-2 plane).
    pub g12: f64,
    /// Shear modulus `G13` (1-3 plane).
    pub g13: f64,
    /// Shear modulus `G23` (2-3 plane).
    pub g23: f64,

    // Canonical stiffness components in the local material frame (Voigt 11,22,33,23,13,12):
    /// `C_11`
    pub c11: f64,
    /// `C_22`
    pub c22: f64,
    /// `C_33`
    pub c33: f64,
    /// `C_12`
    pub c12: f64,
    /// `C_13`
    pub c13: f64,
    /// `C_23`
    pub c23: f64,
    /// `C_44 = G_23`
    pub c44: f64,
    /// `C_55 = G_13`
    pub c55: f64,
    /// `C_66 = G_12`
    pub c66: f64,
}

impl Orthotropic {
    /// Constructs an [`Orthotropic`] constitutive model from the nine
    /// independent engineering constants, verifying thermodynamic positive
    /// definiteness of the 6×6 elasticity tensor (Lempriere 1968; Jones 1999).
    ///
    /// Positive definiteness requires:
    /// - `e1, e2, e3, g12, g13, g23 > 0` (all finite),
    /// - `1 - nu12 * nu21 > 0`, `1 - nu13 * nu31 > 0`, `1 - nu23 * nu32 > 0`,
    /// - `1 - nu12*nu21 - nu13*nu31 - nu23*nu32 - 2*nu12*nu23*nu31 > 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_engineering(
        e1: f64,
        e2: f64,
        e3: f64,
        nu12: f64,
        nu13: f64,
        nu23: f64,
        g12: f64,
        g13: f64,
        g23: f64,
    ) -> Result<Self, String> {
        for (name, val) in [
            ("e1", e1),
            ("e2", e2),
            ("e3", e3),
            ("g12", g12),
            ("g13", g13),
            ("g23", g23),
        ] {
            if !(val.is_finite() && val > 0.0) {
                return Err(format!("{name} must be finite and > 0, got {val}"));
            }
        }
        for (name, val) in [("nu12", nu12), ("nu13", nu13), ("nu23", nu23)] {
            if !val.is_finite() {
                return Err(format!("{name} must be finite, got {val}"));
            }
        }

        let nu21 = nu12 * (e2 / e1);
        let nu31 = nu13 * (e3 / e1);
        let nu32 = nu23 * (e3 / e2);

        let m12 = 1.0 - nu12 * nu21;
        let m13 = 1.0 - nu13 * nu31;
        let m23 = 1.0 - nu23 * nu32;
        if m12 <= 0.0 {
            return Err(format!(
                "orthotropic tensor is not positive definite: 1 - nu12*nu21 = {m12} <= 0"
            ));
        }
        if m13 <= 0.0 {
            return Err(format!(
                "orthotropic tensor is not positive definite: 1 - nu13*nu31 = {m13} <= 0"
            ));
        }
        if m23 <= 0.0 {
            return Err(format!(
                "orthotropic tensor is not positive definite: 1 - nu23*nu32 = {m23} <= 0"
            ));
        }

        let delta = 1.0 - nu12 * nu21 - nu13 * nu31 - nu23 * nu32 - 2.0 * nu12 * nu23 * nu31;
        if !(delta.is_finite() && delta > 0.0) {
            return Err(format!(
                "orthotropic tensor is not positive definite: Delta = {delta} <= 0"
            ));
        }

        let c11 = e1 * m23 / delta;
        let c22 = e2 * m13 / delta;
        let c33 = e3 * m12 / delta;
        let c12 = e1 * (nu21 + nu31 * nu23) / delta;
        let c13 = e1 * (nu31 + nu21 * nu32) / delta;
        let c23 = e2 * (nu32 + nu12 * nu31) / delta;
        let c44 = g23;
        let c55 = g13;
        let c66 = g12;

        Ok(Self {
            e1,
            e2,
            e3,
            nu12,
            nu13,
            nu23,
            nu21,
            nu31,
            nu32,
            g12,
            g13,
            g23,
            c11,
            c22,
            c33,
            c12,
            c13,
            c23,
            c44,
            c55,
            c66,
        })
    }

    /// Voigt-average bulk modulus `(C_11 + C_22 + C_33 + 2*(C_12 + C_13 + C_23)) / 9`,
    /// used as a scalar stiffness scale for zero-energy-mode stabilisation.
    #[inline]
    pub fn voigt_bulk_modulus(&self) -> f64 {
        (self.c11 + self.c22 + self.c33 + 2.0 * (self.c12 + self.c13 + self.c23)) / 9.0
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

    /// Evaluates the local-frame 2nd Piola–Kirchhoff stress `S_local = C_local : E_local`.
    #[inline]
    fn pk2_local(&self, e_loc: &Mat3) -> Mat3 {
        let e11 = e_loc[0][0];
        let e22 = e_loc[1][1];
        let e33 = e_loc[2][2];
        let s11 = self.c11 * e11 + self.c12 * e22 + self.c13 * e33;
        let s22 = self.c12 * e11 + self.c22 * e22 + self.c23 * e33;
        let s33 = self.c13 * e11 + self.c23 * e22 + self.c33 * e33;
        let s23 = 2.0 * self.c44 * e_loc[1][2];
        let s13 = 2.0 * self.c55 * e_loc[0][2];
        let s12 = 2.0 * self.c66 * e_loc[0][1];
        [[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]]
    }

    /// Evaluates the global-frame 2nd Piola–Kirchhoff stress `S = Q (C_local : (Q^T E Q)) Q^T`
    /// given a precomputed proper orthogonal frame matrix `q = [e1, e2, e3]`.
    #[inline]
    pub fn pk2_from_strain_with_frame(&self, e: &Mat3, q: &Mat3) -> Mat3 {
        let qt = transpose(q);
        let e_loc = mul(&mul(&qt, e), q);
        let s_loc = self.pk2_local(&e_loc);
        mul(&mul(q, &s_loc), &qt)
    }

    /// Evaluates the global-frame 2nd Piola–Kirchhoff stress `S = C(d1, d2) : E`
    /// for a symmetric strain tensor `e` and material frame axes `(d1, d2)`.
    ///
    /// Returns `None` if `(d1, d2)` cannot be orthonormalised.
    #[inline]
    pub fn pk2_from_strain(&self, e: &Mat3, d1: Vec3, d2: Vec3) -> Option<Mat3> {
        let q = orthonormalize_frame(d1, d2)?;
        Some(self.pk2_from_strain_with_frame(e, &q))
    }

    /// Evaluates the strain energy density `W(F, Q) = 0.5 * E_local : S_local`
    /// using a precomputed proper orthogonal frame matrix `q = [e1, e2, e3]`.
    #[inline]
    pub fn energy_with_frame(&self, f: &Mat3, q: &Mat3) -> Option<f64> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let e = Self::green_lagrange_strain(f);
        let e_loc = mul(&mul(&transpose(q), &e), q);
        let s_loc = self.pk2_local(&e_loc);
        let mut double_dot = 0.0;
        for i in 0..3 {
            for k in 0..3 {
                double_dot += e_loc[i][k] * s_loc[i][k];
            }
        }
        Some(0.5 * double_dot)
    }

    /// Evaluates the strain energy density `W(F, d1, d2) = 0.5 * E : S`.
    ///
    /// Returns `None` if `det(F) <= 0` or `(d1, d2)` is degenerate/non-finite.
    #[inline]
    pub fn energy(&self, f: &Mat3, d1: Vec3, d2: Vec3) -> Option<f64> {
        let q = orthonormalize_frame(d1, d2)?;
        self.energy_with_frame(f, &q)
    }

    /// Evaluates the first Piola–Kirchhoff stress tensor `P(F, Q) = F * S(E, Q)`
    /// using a precomputed proper orthogonal frame matrix `q = [e1, e2, e3]`.
    #[inline]
    pub fn pk1_with_frame(&self, f: &Mat3, q: &Mat3) -> Option<Mat3> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let e = Self::green_lagrange_strain(f);
        let s = self.pk2_from_strain_with_frame(&e, q);
        Some(mul(f, &s))
    }

    /// Evaluates the first Piola–Kirchhoff stress tensor `P(F, d1, d2) = F * S`.
    ///
    /// Returns `None` if `det(F) <= 0` or `(d1, d2)` is degenerate/non-finite.
    #[inline]
    pub fn pk1(&self, f: &Mat3, d1: Vec3, d2: Vec3) -> Option<Mat3> {
        let q = orthonormalize_frame(d1, d2)?;
        self.pk1_with_frame(f, &q)
    }

    /// Evaluates the Cauchy stress tensor `sigma(F, d1, d2) = (1 / J) * P * F^T`.
    ///
    /// Returns `None` if `det(F) <= 0` or `(d1, d2)` is degenerate/non-finite.
    #[inline]
    pub fn cauchy(&self, f: &Mat3, d1: Vec3, d2: Vec3) -> Option<Mat3> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let p = self.pk1(f, d1, d2)?;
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

    /// Evaluates the small-strain 6×6 Voigt stiffness matrix `C(d1, d2)` in global
    /// coordinates using engineering Voigt ordering `(xx, yy, zz, yz, xz, xy)`.
    pub fn stiffness_voigt(&self, d1: Vec3, d2: Vec3) -> Option<[[f64; 6]; 6]> {
        let q = orthonormalize_frame(d1, d2)?;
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
            let s = self.pk2_from_strain_with_frame(e, &q);
            c[0][col] = s[0][0];
            c[1][col] = s[1][1];
            c[2][col] = s[2][2];
            c[3][col] = s[1][2];
            c[4][col] = s[0][2];
            c[5][col] = s[0][1];
        }
        Some(c)
    }

    /// Binds this orthotropic model to a fixed orthonormal material frame
    /// `(d1, d2)` so it implements [`ConstitutiveLaw`].
    pub fn with_frame(&self, d1: Vec3, d2: Vec3) -> Result<OrientedOrthotropic, String> {
        let [e1, e2, e3] = frame_axes(d1, d2)
            .ok_or_else(|| format!("degenerate or non-finite frame axes d1={d1:?}, d2={d2:?}"))?;
        let frame = [
            [e1[0], e2[0], e3[0]],
            [e1[1], e2[1], e3[1]],
            [e1[2], e2[2], e3[2]],
        ];
        Ok(OrientedOrthotropic {
            model: *self,
            d1: e1,
            d2: e2,
            frame,
        })
    }
}

/// [`Orthotropic`] bound to a specific orthonormal material frame `(d1, d2)`,
/// implementing [`ConstitutiveLaw`] for use with
/// [`crate::plugin::compute_kinematics_and_stress_with`] and
/// [`crate::plugin::ConstitutiveLawRegistry`].
#[derive(Clone, Copy, Debug)]
pub struct OrientedOrthotropic {
    /// Underlying 9-constant orthotropic constitutive model.
    pub model: Orthotropic,
    /// Orthonormalised material axis 1 (`e1`).
    pub d1: Vec3,
    /// Orthonormalised material axis 2 (`e2`, orthogonal to `e1`).
    pub d2: Vec3,
    /// Cached proper orthogonal frame `Q = [e1, e2, e3]`.
    frame: Mat3,
}

impl OrientedOrthotropic {
    /// Returns the proper orthogonal rotation matrix `Q = [e1, e2, e3]`.
    #[inline]
    pub fn frame_matrix(&self) -> Mat3 {
        self.frame
    }
}

impl ConstitutiveLaw for OrientedOrthotropic {
    #[inline]
    fn energy(&self, f: &Mat3) -> Option<f64> {
        self.model.energy_with_frame(f, &self.frame)
    }

    #[inline]
    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        self.model.pk1_with_frame(f, &self.frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{add, frob, identity, mul_vec, rotation, sub, zero};
    use crate::transversely_isotropic::TransverselyIsotropic;

    fn sample_ortho() -> Orthotropic {
        // Strongly orthotropic non-Cauchy 9-constant material (E1 != E2 != E3).
        Orthotropic::from_engineering(
            120.0e9, 24.0e9, 10.0e9, 0.28, 0.32, 0.40, 7.5e9, 5.0e9, 3.0e9,
        )
        .expect("valid 9-constant orthotropic parameters")
    }

    fn sample_finite_f() -> Mat3 {
        [
            [1.14, 0.07, -0.05],
            [0.03, 0.93, 0.08],
            [-0.04, 0.06, 1.11],
        ]
    }

    #[test]
    fn zero_energy_and_stress_at_identity() {
        let mat = sample_ortho();
        let id = identity();
        let d1 = [1.0, -2.0, 3.0];
        let d2 = [0.5, 1.0, 0.5];
        assert!(mat.energy(&id, d1, d2).unwrap().abs() < 1e-15);
        assert!(frob(&mat.pk1(&id, d1, d2).unwrap()) < 1e-15);
        assert!(frob(&mat.cauchy(&id, d1, d2).unwrap()) < 1e-15);
    }

    #[test]
    fn pk1_matches_finite_difference_of_energy_at_oblique_frame() {
        let mat = sample_ortho();
        let f = sample_finite_f();
        let d1 = [1.0, 2.0, -1.5];
        let d2 = [-0.8, 1.1, 0.4];
        let p = mat.pk1(&f, d1, d2).unwrap();
        let h = 1e-6;
        let mut fd = zero();
        for i in 0..3 {
            for j in 0..3 {
                let mut fp = f;
                let mut fm = f;
                fp[i][j] += h;
                fm[i][j] -= h;
                let wp = mat.energy(&fp, d1, d2).unwrap();
                let wm = mat.energy(&fm, d1, d2).unwrap();
                fd[i][j] = (wp - wm) / (2.0 * h);
            }
        }
        let rel_err = frob(&sub(&p, &fd)) / frob(&p);
        assert!(rel_err < 1e-6, "PK1 vs FD relative error {rel_err}");
    }

    #[test]
    fn pk1_is_objective_and_equivariant_under_rotation() {
        let mat = sample_ortho();
        let f = sample_finite_f();
        let d1 = [0.3, -0.7, 1.2];
        let d2 = [1.1, 0.4, -0.2];
        let q = rotation(&[1.0, -2.0, 0.5], 0.9);
        let qt = transpose(&q);

        // Objectivity: P(Q F, d1, d2) == Q P(F, d1, d2)
        let p_qf = mat.pk1(&mul(&q, &f), d1, d2).unwrap();
        let q_pf = mul(&q, &mat.pk1(&f, d1, d2).unwrap());
        let obj_err = frob(&sub(&p_qf, &q_pf)) / frob(&q_pf);
        assert!(obj_err < 1e-12, "objectivity error {obj_err}");

        // Material frame equivariance: P(Q F Q^T, Q d1, Q d2) == Q P(F, d1, d2) Q^T
        let f_rot = mul(&mul(&q, &f), &qt);
        let d1_rot = mul_vec(&q, &d1);
        let d2_rot = mul_vec(&q, &d2);
        let p_rot = mat.pk1(&f_rot, d1_rot, d2_rot).unwrap();
        let q_p_qt = mul(&mul(&q, &mat.pk1(&f, d1, d2).unwrap()), &qt);
        let eq_err = frob(&sub(&p_rot, &q_p_qt)) / frob(&q_p_qt);
        assert!(eq_err < 1e-12, "material equivariance error {eq_err}");
    }

    #[test]
    fn cauchy_stress_is_symmetric() {
        let mat = sample_ortho();
        let f = sample_finite_f();
        let d1 = [2.0, 1.0, -3.0];
        let d2 = [-1.0, 2.5, 0.3];
        let sigma = mat.cauchy(&f, d1, d2).unwrap();
        let asym = frob(&sub(&sigma, &transpose(&sigma))) / frob(&sigma);
        assert!(asym < 1e-13, "Cauchy asymmetry {asym}");
    }

    #[test]
    fn voigt_stiffness_recovers_all_nine_constants_and_violates_cauchy() {
        let mat = sample_ortho();
        let c = mat
            .stiffness_voigt([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();

        assert!((c[0][0] - mat.c11).abs() / mat.c11 < 1e-14);
        assert!((c[1][1] - mat.c22).abs() / mat.c22 < 1e-14);
        assert!((c[2][2] - mat.c33).abs() / mat.c33 < 1e-14);
        assert!((c[0][1] - mat.c12).abs() / mat.c12 < 1e-14);
        assert!((c[0][2] - mat.c13).abs() / mat.c13 < 1e-14);
        assert!((c[1][2] - mat.c23).abs() / mat.c23 < 1e-14);
        assert!((c[3][3] - mat.c44).abs() / mat.c44 < 1e-14);
        assert!((c[4][4] - mat.c55).abs() / mat.c55 < 1e-14);
        assert!((c[5][5] - mat.c66).abs() / mat.c66 < 1e-14);

        // Verify all three Cauchy relations are lifted (C12 != C66, C13 != C55, C23 != C44).
        assert!((c[0][1] - c[5][5]).abs() / c[0][1] > 0.10);
        assert!((c[0][2] - c[4][4]).abs() / c[4][4] > 0.03);
        assert!((c[1][2] - c[3][3]).abs() / c[1][2] > 0.25);

        // Verify uniaxial stress along each of the 3 axes recovers (E1, nu12, nu13),
        // (E2, nu21, nu23), and (E3, nu31, nu32).
        let eps = 1e-7;
        // Axis 1 uniaxial stress
        let f1 = add(
            &identity(),
            &[
                [eps, 0.0, 0.0],
                [0.0, -mat.nu12 * eps, 0.0],
                [0.0, 0.0, -mat.nu13 * eps],
            ],
        );
        let s1 = mat.cauchy(&f1, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((s1[0][0] / eps - mat.e1).abs() / mat.e1 < 1e-5);
        assert!(s1[1][1].abs() / s1[0][0].abs() < 1e-5);
        assert!(s1[2][2].abs() / s1[0][0].abs() < 1e-5);

        // Axis 2 uniaxial stress
        let f2 = add(
            &identity(),
            &[
                [-mat.nu21 * eps, 0.0, 0.0],
                [0.0, eps, 0.0],
                [0.0, 0.0, -mat.nu23 * eps],
            ],
        );
        let s2 = mat.cauchy(&f2, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((s2[1][1] / eps - mat.e2).abs() / mat.e2 < 1e-5);
        assert!(s2[0][0].abs() / s2[1][1].abs() < 1e-5);
        assert!(s2[2][2].abs() / s2[1][1].abs() < 1e-5);

        // Axis 3 uniaxial stress
        let f3 = add(
            &identity(),
            &[
                [-mat.nu31 * eps, 0.0, 0.0],
                [0.0, -mat.nu32 * eps, 0.0],
                [0.0, 0.0, eps],
            ],
        );
        let s3 = mat.cauchy(&f3, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((s3[2][2] / eps - mat.e3).abs() / mat.e3 < 1e-5);
        assert!(s3[0][0].abs() / s3[2][2].abs() < 1e-5);
        assert!(s3[1][1].abs() / s3[2][2].abs() < 1e-5);
    }

    #[test]
    fn isotropic_limit_matches_lame_constants() {
        let e = 70.0e9;
        let nu = 0.33;
        let g = e / (2.0 * (1.0 + nu));
        let mat = Orthotropic::from_engineering(e, e, e, nu, nu, nu, g, g, g).unwrap();
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        assert!((mat.c11 - (lam + 2.0 * g)).abs() / mat.c11 < 1e-14);
        assert!((mat.c22 - (lam + 2.0 * g)).abs() / mat.c22 < 1e-14);
        assert!((mat.c33 - (lam + 2.0 * g)).abs() / mat.c33 < 1e-14);
        assert!((mat.c12 - lam).abs() / mat.c12 < 1e-14);
        assert!((mat.c13 - lam).abs() / mat.c13 < 1e-14);
        assert!((mat.c23 - lam).abs() / mat.c23 < 1e-14);
        assert!((mat.c44 - g).abs() / mat.c44 < 1e-14);
        assert!((mat.c55 - g).abs() / mat.c55 < 1e-14);
        assert!((mat.c66 - g).abs() / mat.c66 < 1e-14);
        let k_exact = e / (3.0 * (1.0 - 2.0 * nu));
        assert!((mat.voigt_bulk_modulus() - k_exact).abs() / k_exact < 1e-14);
    }

    #[test]
    fn transversely_isotropic_limit_matches_ti_model() {
        // TI with symmetry axis along e3 (d3 = d1 x d2).
        let e_a = 140.0e9;
        let e_t = 10.0e9;
        let nu_a = 0.30; // -eps_t / eps_a under axial stress along axis 3 -> nu31 = nu32 = nu_a
        let nu_t = 0.40; // nu12 = nu_t
        let g_a = 5.0e9; // G13 = G23 = g_a
        let g_t = e_t / (2.0 * (1.0 + nu_t)); // G12 = g_t
        let nu13 = nu_a * (e_t / e_a);
        let nu23 = nu13;

        let ti = TransverselyIsotropic::from_engineering(e_a, e_t, nu_a, nu_t, g_a).unwrap();
        let ortho =
            Orthotropic::from_engineering(e_t, e_t, e_a, nu_t, nu13, nu23, g_t, g_a, g_a).unwrap();

        assert!(
            (ortho.voigt_bulk_modulus() - ti.voigt_bulk_modulus()).abs() / ti.voigt_bulk_modulus()
                < 1e-14
        );

        let q = rotation(&[1.0, -1.5, 2.0], 1.1);
        let d1 = [q[0][0], q[1][0], q[2][0]];
        let d2 = [q[0][1], q[1][1], q[2][1]];
        let d3 = [q[0][2], q[1][2], q[2][2]];
        let f = sample_finite_f();

        let p_ortho = ortho.pk1(&f, d1, d2).unwrap();
        let p_ti = ti.pk1(&f, d3).unwrap();
        let rel = frob(&sub(&p_ortho, &p_ti)) / frob(&p_ti);
        assert!(rel < 1e-13, "TI vs Orthotropic PK1 rel diff = {rel}");

        let w_ortho = ortho.energy(&f, d1, d2).unwrap();
        let w_ti = ti.energy(&f, d3).unwrap();
        assert!((w_ortho - w_ti).abs() / w_ti < 1e-13);
    }

    #[test]
    fn rejects_non_positive_definite_parameters() {
        // Negative modulus
        assert!(Orthotropic::from_engineering(
            -10.0, 10.0, 10.0, 0.2, 0.2, 0.2, 3.0, 3.0, 3.0
        )
        .is_err());
        // Violated 2x2 minor (1 - nu12 * nu21 <= 0)
        assert!(Orthotropic::from_engineering(
            10.0, 10.0, 10.0, 1.0, 0.2, 0.2, 3.0, 3.0, 3.0
        )
        .is_err());
        // Violated 3x3 determinant (all 2x2 minors > 0, but Delta <= 0)
        assert!(Orthotropic::from_engineering(
            10.0, 10.0, 10.0, 0.6, 0.6, 0.6, 3.0, 3.0, 3.0
        )
        .is_err());
        // Non-finite shear modulus
        assert!(Orthotropic::from_engineering(
            10.0,
            10.0,
            10.0,
            0.2,
            0.2,
            0.2,
            f64::NAN,
            3.0,
            3.0
        )
        .is_err());
    }

    #[test]
    fn orthonormalize_frame_handles_oblique_and_rejects_collinear() {
        let q = orthonormalize_frame([2.0, 0.0, 0.0], [1.0, 3.0, 0.0]).unwrap();
        let qtq = mul(&transpose(&q), &q);
        assert!(frob(&sub(&qtq, &identity())) < 1e-14);
        assert!((det(&q) - 1.0).abs() < 1e-14);

        // Collinear vectors rejected
        assert!(orthonormalize_frame([1.0, 2.0, 3.0], [-2.0, -4.0, -6.0]).is_none());
        // Zero vector rejected
        assert!(orthonormalize_frame([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).is_none());
        assert!(orthonormalize_frame([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn oriented_adapter_implements_constitutive_law() {
        let mat = sample_ortho();
        let d1 = [1.0, 2.0, -0.5];
        let d2 = [-0.5, 1.0, 0.25];
        let oriented = mat.with_frame(d1, d2).expect("valid frame");
        let law: &dyn ConstitutiveLaw = &oriented;
        let f: Mat3 = [
            [1.02, 0.01, -0.005],
            [0.0, 0.99, 0.008],
            [0.004, -0.002, 1.01],
        ];
        assert!((law.energy(&f).unwrap() - mat.energy(&f, d1, d2).unwrap()).abs() < 1e-14);
        assert!(frob(&sub(&law.pk1(&f).unwrap(), &mat.pk1(&f, d1, d2).unwrap())) < 1e-14);
        assert!(frob(&sub(&law.cauchy(&f).unwrap(), &mat.cauchy(&f, d1, d2).unwrap())) < 1e-14);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::frame_axes;

    #[test]
    fn near_parallel_axes_remove_the_entire_in_plane_component() -> Result<(), &'static str> {
        // d2 = d1 + 1e-9 Z, so its perpendicular component points along +Z.
        let [_, e2, _] = frame_axes([1.0, 1.0, 0.0], [1.0, 1.0, 1e-9])
            .ok_or("valid frame rejected")?;
        let error = e2[0].hypot(e2[1]).hypot(e2[2] - 1.0);
        assert!(error < 1e-14, "expected +Z, got {e2:?}, error={error:e}");
        Ok(())
    }

    #[test]
    fn well_separated_oblique_axes_give_right_handed_frame() {
        assert_eq!(
            frame_axes([2.0, 0.0, 0.0], [2.0, 0.0, 1.0]),
            Some([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        );
    }

    #[test]
    fn below_threshold_axes_are_rejected() {
        assert!(frame_axes([1.0, 1.0, 0.0], [1.0, 1.0, 1e-13]).is_none());
    }
}
