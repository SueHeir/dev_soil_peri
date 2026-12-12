//! Strain-dependent permeability laws for per-point porous continuum models.
//!
//! Provides porosity evolution under volumetric strain (assuming incompressible
//! solid grains) and common permeability-strain relationships (constant,
//! Kozeny-Carman, and exponential).

use serde::Deserialize;

/// Strict upper bound for clamped porosity in `[0, 1)`.
const MAX_POROSITY: f64 = 1.0 - f64::EPSILON;

/// Computes deformed porosity from initial porosity and volumetric strain,
/// assuming incompressible solid grains.
///
/// # Formula
///
/// `phi = 1 - (1 - phi0) / (1 + eps_v)`
///
/// The result is clamped to `[0, 1)`. A `debug_assert!` enforces `1 + eps_v > 0`.
/// In release builds, non-positive `1 + eps_v` or non-finite inputs return `0.0`.
///
/// Standard continuum poromechanics mass balance for incompressible solid grains.
/// Primary source: Coussy, O. (2004), *Poromechanics*, John Wiley & Sons,
/// Ch. 1-2, ISBN 978-0470849200, doi:10.1002/0470092718.
pub fn porosity_from_volumetric_strain(phi0: f64, eps_v: f64) -> f64 {
    let j = 1.0 + eps_v;
    debug_assert!(j > 0.0, "1 + eps_v must be strictly positive, got {j}");
    if !j.is_finite() || j <= 0.0 || !phi0.is_finite() {
        return 0.0;
    }
    // Compute remaining pore volume directly to avoid cancellation near closure.
    let phi = (phi0 + eps_v) / j;
    if !phi.is_finite() || phi <= 0.0 {
        0.0
    } else if phi >= MAX_POROSITY {
        MAX_POROSITY
    } else {
        phi
    }
}

/// Evaluates the Kozeny-Carman permeability relation.
///
/// # Formula
///
/// `k = k0 * (phi / phi0)^3 * ((1 - phi0) / (1 - phi))^2`
///
/// Returns `0.0` for fully closed porosity (`phi <= 0.0`), non-positive `k0`,
/// invalid `phi0` outside `(0, 1)`, or non-finite inputs. Never returns a
/// negative value or `NaN`.
///
/// Primary source: Carman, P. C. (1937), "Fluid flow through granular beds",
/// *Transactions of the Institution of Chemical Engineers*, 15, 150-166
/// (reprinted in *Chem. Eng. Res. Des.* 75(Suppl. 1), S32-S48, 1997,
/// doi:10.1016/S0263-8762(97)80003-2).
pub fn kozeny_carman(k0: f64, phi0: f64, phi: f64) -> f64 {
    if !k0.is_finite()
        || k0 <= 0.0
        || !phi0.is_finite()
        || phi0 <= 0.0
        || phi0 >= 1.0
        || !phi.is_finite()
        || phi <= 0.0
    {
        return 0.0;
    }
    let phi_clamped = phi.min(MAX_POROSITY);
    let r_phi = phi_clamped / phi0;
    let r_solid = (1.0 - phi0) / (1.0 - phi_clamped);
    let k = k0 * (r_phi * r_phi * r_phi) * (r_solid * r_solid);
    if k.is_nan() || k < 0.0 {
        0.0
    } else {
        k
    }
}

/// Evaluates an exponential strain-dependent permeability relation.
///
/// # Formula
///
/// `k = k0 * exp(beta * eps_v)`
///
/// Returns `0.0` for non-positive `k0` or non-finite inputs. Never returns a
/// negative value or `NaN`.
///
/// Primary source: empirical compaction/strain permeability relation, e.g.
/// David, C., Wong, T.-F., Zhu, W. & Zhang, J. (1994), "Laboratory measurement
/// of compaction-induced permeability change in porous rocks: Implications for
/// the generation and maintenance of pore pressure excess in the crust",
/// *Pure and Applied Geophysics* 143(1-3), 425-456, doi:10.1007/BF00874337
/// (linearized volumetric-strain form of exponential permeability-compaction
/// scaling).
pub fn exponential(k0: f64, beta: f64, eps_v: f64) -> f64 {
    if !k0.is_finite() || k0 <= 0.0 || !beta.is_finite() || !eps_v.is_finite() {
        return 0.0;
    }
    let k = k0 * (beta * eps_v).exp();
    if k.is_nan() || k < 0.0 {
        0.0
    } else {
        k
    }
}

/// Strain-dependent per-point permeability law.
///
/// All variants map volumetric strain `eps_v` to a non-negative permeability `k`:
/// - `Constant`: `k(eps_v) = k0`
/// - `KozenyCarman`: `k(eps_v) = k0 * (phi / phi0)^3 * ((1 - phi0) / (1 - phi))^2`,
///   with `phi = 1 - (1 - phi0) / (1 + eps_v)` clamped to `[0, 1)`
/// - `Exponential`: `k(eps_v) = k0 * exp(beta * eps_v)`
///
/// See individual functions for primary source citations.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(tag = "law", rename_all = "snake_case")]
pub enum PermeabilityLaw {
    /// Constant strain-independent permeability: `k(eps_v) = k0`.
    Constant {
        /// Reference permeability `k0`.
        k0: f64,
    },
    /// Kozeny-Carman permeability coupled to incompressible-grain porosity:
    /// `k(eps_v) = k0 * (phi / phi0)^3 * ((1 - phi0) / (1 - phi))^2`.
    KozenyCarman {
        /// Reference permeability `k0` at `eps_v = 0`.
        k0: f64,
        /// Reference initial porosity `phi0` in `(0, 1)`.
        phi0: f64,
    },
    /// Exponential strain-dependent permeability: `k(eps_v) = k0 * exp(beta * eps_v)`.
    Exponential {
        /// Reference permeability `k0` at `eps_v = 0`.
        k0: f64,
        /// Dimensionless volumetric strain sensitivity `beta`.
        beta: f64,
    },
}

impl Default for PermeabilityLaw {
    fn default() -> Self {
        PermeabilityLaw::Constant { k0: 1.0e-12 }
    }
}

impl PermeabilityLaw {
    /// Evaluates the permeability law at volumetric strain `eps_v`.
    ///
    /// # Formulas
    ///
    /// - `Constant`: `k = k0`
    /// - `KozenyCarman`: `k = kozeny_carman(k0, phi0, porosity_from_volumetric_strain(phi0, eps_v))`
    /// - `Exponential`: `k = exponential(k0, beta, eps_v)`
    ///
    /// # Floor Behaviour
    ///
    /// Enforces [`Self::k_min_floor`]: never returns a negative value or `NaN`,
    /// and returns `0.0` when porosity is fully closed (`phi == 0.0`).
    pub fn eval(&self, eps_v: f64) -> f64 {
        match *self {
            PermeabilityLaw::Constant { k0 } => {
                if !k0.is_finite() || k0 <= 0.0 || eps_v.is_nan() {
                    0.0
                } else {
                    k0
                }
            }
            PermeabilityLaw::KozenyCarman { k0, phi0 } => {
                let phi = porosity_from_volumetric_strain(phi0, eps_v);
                kozeny_carman(k0, phi0, phi)
            }
            PermeabilityLaw::Exponential { k0, beta } => exponential(k0, beta, eps_v),
        }
    }

    /// Returns the minimum permeability floor enforced by [`Self::eval`].
    ///
    /// # Formula & Behaviour
    ///
    /// `k_min = 0.0`. Every evaluation satisfies `self.eval(eps_v) >= self.k_min_floor()`:
    /// [`Self::eval`] never returns a negative value or `NaN`, and returns `0.0`
    /// for fully closed porosity (e.g. `eps_v <= -phi0` under `KozenyCarman`).
    pub fn k_min_floor(&self) -> f64 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_law_returns_k0_at_zero_strain() {
        let k0 = 1.25e-12;
        let laws = [
            PermeabilityLaw::Constant { k0 },
            PermeabilityLaw::KozenyCarman { k0, phi0: 0.3 },
            PermeabilityLaw::Exponential { k0, beta: 4.5 },
        ];
        for law in laws {
            let k = law.eval(0.0);
            let rel_err = ((k - k0) / k0).abs();
            assert!(
                rel_err <= 1e-14,
                "law {law:?} at eps_v=0 gave {k}, rel_err={rel_err}"
            );
        }
    }

    #[test]
    fn monotonically_non_decreasing_on_strain_interval() {
        let k0 = 2.5e-11;
        let laws = [
            PermeabilityLaw::Constant { k0 },
            PermeabilityLaw::KozenyCarman { k0, phi0: 0.3 },
            PermeabilityLaw::Exponential { k0, beta: 3.0 },
        ];
        let n = 700;
        let eps_min = -0.2;
        let eps_max = 0.5;
        for law in laws {
            let mut prev = law.eval(eps_min);
            assert!(!prev.is_nan() && prev >= law.k_min_floor());
            for i in 1..=n {
                let eps_v = eps_min + (eps_max - eps_min) * (i as f64) / (n as f64);
                let curr = law.eval(eps_v);
                assert!(
                    !curr.is_nan() && curr >= law.k_min_floor(),
                    "law {law:?} at eps_v={eps_v} gave invalid {curr}"
                );
                assert!(
                    curr >= prev,
                    "law {law:?} decreased at eps_v={eps_v}: {curr} < {prev}"
                );
                prev = curr;
            }
        }
    }

    #[test]
    fn known_values_kozeny_carman_and_exponential() {
        // Independent derivation for Kozeny-Carman with phi0 = 0.3, eps_v = 0.1:
        // 1 - phi0 = 7/10, 1 + eps_v = 11/10 => 1 - phi = 7/11, phi = 4/11.
        // (phi / phi0)^3 = (40 / 33)^3 = 64000 / 35937.
        // ((1 - phi0) / (1 - phi))^2 = (11 / 10)^2 = 121 / 100.
        // k / k0 = (64000 / 35937) * (121 / 100) = 640 / 297.
        let k0 = 3.7e-13;
        let phi0 = 0.3;
        let eps_v = 0.1;
        let expected_phi = 4.0 / 11.0;
        let expected_k = k0 * (640.0 / 297.0);

        let phi = porosity_from_volumetric_strain(phi0, eps_v);
        assert!(
            (phi - expected_phi).abs() <= 1e-15,
            "phi={phi}, expected={expected_phi}"
        );

        let law = PermeabilityLaw::KozenyCarman { k0, phi0 };
        let k = law.eval(eps_v);
        let rel_err = ((k - expected_k) / expected_k).abs();
        assert!(
            rel_err <= 1e-14,
            "KC k={k}, expected={expected_k}, rel_err={rel_err}"
        );

        let beta = 2.5;
        let exp_law = PermeabilityLaw::Exponential { k0, beta };
        let k_exp = exp_law.eval(0.2);
        let expected_exp = k0 * (0.5_f64).exp();
        let rel_err_exp = ((k_exp - expected_exp) / expected_exp).abs();
        assert!(
            rel_err_exp <= 1e-14,
            "Exponential k={k_exp}, expected={expected_exp}, rel_err={rel_err_exp}"
        );
    }

    #[test]
    fn porosity_identity_at_zero_strain() {
        for phi0 in [0.05, 0.2, 0.3, 0.5, 0.8, 0.95] {
            let phi = porosity_from_volumetric_strain(phi0, 0.0);
            assert!(
                (phi - phi0).abs() <= 1e-15,
                "phi0={phi0}, got phi={phi}"
            );
        }
    }

    #[test]
    fn no_nan_down_to_full_closure() {
        let k0 = 1.0e-12;
        for phi0 in [0.15, 0.3, 0.5] {
            let laws = [
                PermeabilityLaw::Constant { k0 },
                PermeabilityLaw::KozenyCarman { k0, phi0 },
                PermeabilityLaw::Exponential { k0, beta: 5.0 },
            ];
            let steps = 100;
            for i in 0..=steps {
                let eps_v = -phi0 * (i as f64) / (steps as f64);
                let phi = porosity_from_volumetric_strain(phi0, eps_v);
                assert!(!phi.is_nan() && (0.0..1.0).contains(&phi));
                for law in laws {
                    let k = law.eval(eps_v);
                    assert!(
                        !k.is_nan() && k >= law.k_min_floor(),
                        "law {law:?} at eps_v={eps_v} gave {k}"
                    );
                }
            }

            // Exact full closure: eps_v = -phi0
            let phi_closed = porosity_from_volumetric_strain(phi0, -phi0);
            assert_eq!(phi_closed, 0.0);
            let kc = PermeabilityLaw::KozenyCarman { k0, phi0 };
            assert_eq!(kc.eval(-phi0), 0.0);

            // Beyond closure while keeping 1 + eps_v > 0
            let eps_beyond = -phi0 - 0.05;
            assert!(1.0 + eps_beyond > 0.0);
            assert_eq!(porosity_from_volumetric_strain(phi0, eps_beyond), 0.0);
            assert_eq!(kc.eval(eps_beyond), 0.0);
        }
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::{porosity_from_volumetric_strain, PermeabilityLaw};

    #[test]
    fn one_strain_step_above_closure_keeps_pores_open() {
        let eps_v = -0.25 + 2.0_f64.powi(-55);
        // In units of 2^-55 of the initial volume, one pore unit remains
        // alongside 3 * 2^53 solid units.
        let expected = 1.0 / 27_021_597_764_222_977.0;
        assert_eq!(porosity_from_volumetric_strain(0.25, eps_v), expected);
        let law = PermeabilityLaw::KozenyCarman { k0: 1e-12, phi0: 0.25 };
        assert!(law.eval(eps_v) > 0.0);
    }

    #[test]
    fn exact_closure_has_zero_porosity_and_permeability() {
        let law = PermeabilityLaw::KozenyCarman { k0: 1e-12, phi0: 0.25 };
        assert_eq!(porosity_from_volumetric_strain(0.25, -0.25), 0.0);
        assert_eq!(law.eval(-0.25), 0.0);
    }

    #[test]
    fn one_strain_step_beyond_closure_stays_at_floor() {
        // On the more compressed side of -1/4 the spacing is 2^-54.
        let eps_v = -0.25 - 2.0_f64.powi(-54);
        let law = PermeabilityLaw::KozenyCarman {
            k0: 1e-12,
            phi0: 0.25,
        };
        assert_eq!(porosity_from_volumetric_strain(0.25, eps_v), 0.0);
        assert_eq!(law.eval(eps_v), law.k_min_floor());
    }
}
