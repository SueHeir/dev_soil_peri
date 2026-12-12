//! Orientation-dependent bond micromodulus laws relative to a unit material direction `d`.
//!
//! Bonds in bond-based peridynamics are unsigned, so all directional micromodulus
//! laws depend on the bond vector `xi` only through the absolute cosine `|cos(theta)|`
//! between `xi` and the material direction `d`.

// Return a vector, its norm, and the scale removed from both. Keep ordinary
// arithmetic unchanged, especially at the fiber alignment threshold.
fn scaled_norm(v: [f64; 3]) -> ([f64; 3], f64, f64) {
    let squared = |[x, y, z]: [f64; 3]| x * x + y * y + z * z;
    let sum = squared(v);
    if sum.is_normal() {
        return (v, sum.sqrt(), 1.0);
    }
    let scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if scale == 0.0 || !scale.is_finite() {
        return (v, sum.sqrt(), 1.0);
    }
    let scaled = v.map(|x| x / scale);
    (scaled, squared(scaled).sqrt(), scale)
}

// For finite inputs near MAX, rounding the scaled norm before rescaling
// can hide overflow. Compare the sum of squares with MAX² exactly.
fn exceeds_max_norm(d: [f64; 3]) -> bool {
    let mut bits = d.map(|x| x.abs().to_bits());
    bits.sort_unstable();
    let implicit = 1_u128 << 52;
    let mut remaining = (2 * implicit - 1).pow(2);
    let mut exponent = f64::MAX.to_bits() >> 52;
    for component in bits.into_iter().rev() {
        if component == 0 {
            break;
        }
        if remaining == 0 {
            return true;
        }
        // Align the residual to this component's squared significand.
        // If it needs more than 128 bits, even three 106-bit squares fit.
        let next = component >> 52;
        let shift = 2 * (exponent - next);
        if shift > u64::from(remaining.leading_zeros()) {
            return false;
        }
        let significand = implicit | (u128::from(component) & (implicit - 1));
        let Some(rest) = (remaining << shift).checked_sub(significand.pow(2)) else {
            return true;
        };
        remaining = rest;
        exponent = next;
    }
    false
}

/// Normalises a 3D direction vector `d` to unit Euclidean length.
///
/// Formula:
/// `d_hat = d / ||d||_2`, where `||d||_2 = sqrt(d_0^2 + d_1^2 + d_2^2)`.
///
/// Returns `None` if `d` is the zero vector or has a non-finite norm.
pub fn normalise(d: [f64; 3]) -> Option<[f64; 3]> {
    let (scaled, norm, scale) = scaled_norm(d);
    if !norm.is_finite() || norm == 0.0 || (scale > f64::MAX / 2.0 && exceeds_max_norm(d)) {
        return None;
    }
    Some(scaled.map(|x| x / norm))
}

/// Computes the absolute cosine of the angle between bond vector `xi` and
/// material direction `d`.
///
/// Formula:
/// `|cos(theta)| = |xi . d| / (||xi||_2 ||d||_2)`, clamped to `[0, 1]`.
///
/// Bonds are unsigned, so `cos_to_direction(xi, d) == cos_to_direction(-xi, d)`.
/// Returns `0.0` if either `xi` or `d` has zero norm.
pub fn cos_to_direction(xi: [f64; 3], d: [f64; 3]) -> f64 {
    let (xi, norm_xi, _) = scaled_norm(xi);
    let (d, norm_d, _) = scaled_norm(d);
    let dot = xi[0] * d[0] + xi[1] * d[1] + xi[2] * d[2];
    let denom = norm_xi * norm_d;
    if denom == 0.0 {
        return 0.0;
    }
    (dot.abs() / denom).clamp(0.0, 1.0)
}

/// Orientation-dependent bond micromodulus law relative to a material direction `d`.
#[derive(Clone, Copy, Debug)]
pub enum DirectionalLaw {
    /// Constant isotropic bond micromodulus independent of orientation:
    /// `c(xi, d) = c`.
    ///
    /// Primary sources: Silling, S. A. (2000), *J. Mech. Phys. Solids* 48(1),
    /// 175-209, doi:10.1016/S0022-5096(99)00029-0; Silling, S. A. & Askari, E.
    /// (2005), *Comput. Struct.* 83(17-18), 1526-1535,
    /// doi:10.1016/j.compstruc.2004.11.026.
    Isotropic {
        /// Constant bond micromodulus `c`.
        c: f64,
    },
    /// Discrete fiber/matrix bond-family micromodulus in the spirit of
    /// peridynamic composite-lamina models (Xu, J., Askari, A., Weckner, O. &
    /// Silling, S., 2008, *J. Aerospace Eng.* 21(3), 187-194,
    /// doi:10.1061/(ASCE)0893-1321(2008)21:3(187); Oterkus, E. & Madenci, E.,
    /// 2012, *J. Mech. Mater. Struct.* 7(1), 45-84,
    /// doi:10.2140/jomms.2012.7.45):
    /// `c(xi, d) = c_matrix + c_fiber` if `|cos(theta)| >= cos_tol`, else `c_matrix`.
    ///
    /// Primary sources: Oterkus, E. & Madenci, E. (2012), "Peridynamic analysis
    /// of fiber-reinforced composite materials", *J. Mech. Mater. Struct.*
    /// 7(1), 45-84, doi:10.2140/jomms.2012.7.45; Hu, W., Ha, Y. D. & Bobaru, F.
    /// (2012), "Peridynamic model for dynamic fracture in unidirectional
    /// fiber-reinforced composites", *Comput. Methods Appl. Mech. Eng.*
    /// 217-220, 247-261, doi:10.1016/j.cma.2012.01.016.
    FiberMatrix {
        /// Additional micromodulus `c_fiber` added to bonds aligned within `cos_tol` of `d`.
        c_fiber: f64,
        /// Baseline micromodulus `c_matrix` applied to all bonds.
        c_matrix: f64,
        /// Alignment threshold `cos_tol` on `|cos(theta)|`.
        cos_tol: f64,
    },
    /// Smooth transversely isotropic directional micromodulus:
    /// `c(xi, d) = c_par * cos^2(theta) + c_perp * sin^2(theta)`,
    /// where `sin^2(theta) = 1 - cos^2(theta)`.
    ///
    /// This is a smooth angular interpolation between axial (`c_par`) and
    /// transverse (`c_perp`) bond stiffnesses; in 3-D central-force bond-based
    /// peridynamics its continuum stiffness obeys the Cauchy relations
    /// `C_12 = C_66`, `C_13 = C_55 = C_23 = C_44`, `C_11 = 3 C_12`, and has
    /// `E_axial / E_transverse <= 4.5` for `c_par, c_perp > 0`.
    ///
    /// Primary source: lowest-order transversely isotropic case of the
    /// continuous spherical-harmonic directional micromodulus family in
    /// Ghajari, M., Iannucci, L. & Curtis, P. (2014), "A peridynamic material
    /// model for the analysis of dynamic crack propagation in orthotropic
    /// media", *Comput. Methods Appl. Mech. Eng.* 276, 431-452,
    /// doi:10.1016/j.cma.2014.04.002.
    Smooth {
        /// Micromodulus `c_par` for bonds parallel to `d` (`|cos(theta)| = 1`).
        c_par: f64,
        /// Micromodulus `c_perp` for bonds normal to `d` (`|cos(theta)| = 0`).
        c_perp: f64,
    },
}

impl DirectionalLaw {
    /// Evaluates the bond micromodulus `c(xi, d)` for bond vector `xi` relative
    /// to unit material direction `d`.
    ///
    /// Formulas:
    /// - `Isotropic`: `c`
    /// - `FiberMatrix`: `c_matrix + c_fiber` when `|cos(theta)| >= cos_tol`, otherwise `c_matrix`
    /// - `Smooth`: `c_par * cos^2(theta) + c_perp * (1 - cos^2(theta))`
    pub fn micromodulus(&self, xi: [f64; 3], d: [f64; 3]) -> f64 {
        match *self {
            DirectionalLaw::Isotropic { c } => c,
            DirectionalLaw::FiberMatrix {
                c_fiber,
                c_matrix,
                cos_tol,
            } => {
                let cos_theta = cos_to_direction(xi, d);
                if cos_theta >= cos_tol {
                    c_matrix + c_fiber
                } else {
                    c_matrix
                }
            }
            DirectionalLaw::Smooth { c_par, c_perp } => {
                let cos_theta = cos_to_direction(xi, d);
                let cos2 = cos_theta * cos_theta;
                let sin2 = 1.0 - cos2;
                c_par * cos2 + c_perp * sin2
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotate_about_unit_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
        let (s, c) = angle.sin_cos();
        let dot = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
        let cross = [
            k[1] * v[2] - k[2] * v[1],
            k[2] * v[0] - k[0] * v[2],
            k[0] * v[1] - k[1] * v[0],
        ];
        [
            v[0] * c + cross[0] * s + k[0] * dot * (1.0 - c),
            v[1] * c + cross[1] * s + k[1] * dot * (1.0 - c),
            v[2] * c + cross[2] * s + k[2] * dot * (1.0 - c),
        ]
    }

    #[test]
    fn normalise_rejects_zero_and_normalises_nonzero() {
        assert!(normalise([0.0, 0.0, 0.0]).is_none());
        assert!(normalise([-0.0, 0.0, -0.0]).is_none());

        let u = normalise([3.0, -4.0, 12.0]).expect("non-zero vector must normalise");
        let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        assert!((norm - 1.0).abs() < 1e-15);
        assert!((u[0] - 3.0 / 13.0).abs() < 1e-15);
        assert!((u[1] + 4.0 / 13.0).abs() < 1e-15);
        assert!((u[2] - 12.0 / 13.0).abs() < 1e-15);
    }

    #[test]
    fn bond_sign_symmetry() {
        let d = normalise([1.0, -2.0, 2.0]).unwrap();
        let bonds = [[0.5, 1.2, -0.8], [1.0, -2.0, 2.0], [2.0, 1.0, 0.0]];
        let laws = [
            DirectionalLaw::Isotropic { c: 15.0 },
            DirectionalLaw::FiberMatrix {
                c_fiber: 40.0,
                c_matrix: 10.0,
                cos_tol: 0.7,
            },
            DirectionalLaw::Smooth {
                c_par: 80.0,
                c_perp: 25.0,
            },
        ];

        for xi in bonds {
            let neg_xi = [-xi[0], -xi[1], -xi[2]];
            assert!((cos_to_direction(xi, d) - cos_to_direction(neg_xi, d)).abs() < 1e-15);
            for law in laws {
                let c_pos = law.micromodulus(xi, d);
                let c_neg = law.micromodulus(neg_xi, d);
                assert!((c_pos - c_neg).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn invariance_under_rotation_about_d() {
        let d = normalise([1.0, -2.0, 3.0]).unwrap();
        let bonds = [[0.7, 1.3, -0.5], [1.2, -1.9, 2.8]];
        let angles = [0.3, 1.1, 2.5, 4.7];
        let laws = [
            DirectionalLaw::Isotropic { c: 33.0 },
            DirectionalLaw::FiberMatrix {
                c_fiber: 50.0,
                c_matrix: 12.0,
                cos_tol: 0.85,
            },
            DirectionalLaw::Smooth {
                c_par: 100.0,
                c_perp: 30.0,
            },
        ];

        for xi in bonds {
            let base_cos = cos_to_direction(xi, d);
            for angle in angles {
                let xi_rot = rotate_about_unit_axis(xi, d, angle);
                assert!((cos_to_direction(xi_rot, d) - base_cos).abs() < 1e-14);
                for law in laws {
                    let c_base = law.micromodulus(xi, d);
                    let c_rot = law.micromodulus(xi_rot, d);
                    assert!((c_rot - c_base).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn smooth_parallel_and_perpendicular_limits() {
        let d = normalise([1.0, 2.0, -2.0]).unwrap();
        let law = DirectionalLaw::Smooth {
            c_par: 120.0,
            c_perp: 45.0,
        };

        let xi_par = [2.5 * d[0], 2.5 * d[1], 2.5 * d[2]];
        assert!((law.micromodulus(xi_par, d) - 120.0).abs() < 1e-12);

        let u_perp = normalise([2.0, -1.0, 0.0]).unwrap();
        let xi_perp = [3.0 * u_perp[0], 3.0 * u_perp[1], 3.0 * u_perp[2]];
        assert!((law.micromodulus(xi_perp, d) - 45.0).abs() < 1e-12);

        let xi_45 = [d[0] + u_perp[0], d[1] + u_perp[1], d[2] + u_perp[2]];
        let expected_45 = 0.5 * (120.0 + 45.0);
        assert!((law.micromodulus(xi_45, d) - expected_45).abs() < 1e-12);
    }

    #[test]
    fn isotropic_ignores_direction() {
        let law = DirectionalLaw::Isotropic { c: 73.5 };
        let xi = [1.0, -3.0, 2.0];
        let directions = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [10.0, -5.0, 3.0],
            [0.0, 0.0, 0.0],
        ];

        for d in directions {
            assert!((law.micromodulus(xi, d) - 73.5).abs() < 1e-15);
        }
    }

    #[test]
    fn fiber_matrix_threshold_behaviour() {
        let law = DirectionalLaw::FiberMatrix {
            c_fiber: 50.0,
            c_matrix: 20.0,
            cos_tol: 0.6,
        };
        let d = [1.0, 0.0, 0.0];

        // Exactly at threshold: 3 / 5 == 0.6
        let xi_exact = [3.0, 4.0, 0.0];
        assert!((law.micromodulus(xi_exact, d) - 70.0).abs() < 1e-12);

        // Above threshold: 4 / 5 == 0.8
        let xi_above = [4.0, 3.0, 0.0];
        assert!((law.micromodulus(xi_above, d) - 70.0).abs() < 1e-12);

        // Opposite sign above threshold: |-4| / 5 == 0.8
        let xi_neg_above = [-4.0, 3.0, 0.0];
        assert!((law.micromodulus(xi_neg_above, d) - 70.0).abs() < 1e-12);

        // Slightly below threshold: 3 / sqrt(9 + 4.001^2) < 0.6
        let xi_below = [3.0, 4.001, 0.0];
        assert!((law.micromodulus(xi_below, d) - 20.0).abs() < 1e-12);

        // Perpendicular: |cos| == 0.0
        let xi_perp = [0.0, 1.0, 0.0];
        assert!((law.micromodulus(xi_perp, d) - 20.0).abs() < 1e-12);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::{cos_to_direction, normalise};

    #[test]
    fn direction_survives_extreme_power_of_two_scaling() {
        // A 3-4-5 triangle keeps the same projections at either scale.
        for scale in [2.0_f64.powi(600), 2.0_f64.powi(-600)] {
            let v = [-3.0 * scale, 4.0 * scale, 0.0];
            assert_eq!(cos_to_direction(v, [1.0, 0.0, 0.0]), 0.6, "scale={scale:e}");
            assert_eq!(normalise(v), Some([-0.6, 0.8, 0.0]));
            assert_eq!(cos_to_direction(v, v), 1.0);
        }
    }

    #[test]
    fn ordinary_direction_and_zero_control() {
        let v = [-3.0, 4.0, 0.0];
        assert_eq!(normalise(v), Some([-0.6, 0.8, 0.0]));
        assert_eq!(cos_to_direction(v, [1.0, 0.0, 0.0]), 0.6);
        assert_eq!(cos_to_direction(v, [4.0, 3.0, 0.0]), 0.0);
        assert_eq!(cos_to_direction(v, [0.0; 3]), 0.0);
        assert_eq!(normalise([0.0; 3]), None);
        assert_eq!(normalise([f64::MAX, f64::MAX, 0.0]), None);
    }

    #[test]
    fn normalise_checks_upper_norm_boundary() {
        // MAX alone fits. Adding 2^998 contributes 2^1996 to the
        // squared norm, more than the gap to the overflow midpoint squared.
        assert_eq!(normalise([f64::MAX, 0.0, 0.0]), Some([1.0, 0.0, 0.0]));
        assert_eq!(normalise([f64::MAX, 2.0_f64.powi(998), 0.0]), None);

        // One ulp below MAX leaves room for two 2^997 components.
        let below = f64::from_bits(f64::MAX.to_bits() - 1);
        let small = 2.0_f64.powi(997);
        assert!(normalise([small, -below, small]).is_some());
        assert_eq!(normalise([small, -below, 2.0 * small]), None);
    }
}
