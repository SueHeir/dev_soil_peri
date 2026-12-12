//! Bond-based peridynamic heat conduction kernel (constant micro-conductivity).
//!
//! Implements the constant micro-conductivity `1 / |xi|` formulation of
//! bond-based peridynamic heat conduction (Oterkus, Madenci & Agwai, 2014,
//! building on Bobaru & Duangpanya, 2010, 2012) in one, two (plate per unit
//! thickness), and three spatial dimensions.

use std::f64::consts::PI;

use serde::Deserialize;

/// Per-point temperature-dependent thermal conductivity law `k(T)` [W/(m*K)].
///
/// Evaluated at each point's local temperature before pairwise harmonic
/// averaging in [`harmonic_conductivity`], preserving exact pairwise flux
/// antisymmetry and discrete thermal energy conservation.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "law", rename_all = "snake_case")]
pub enum ConductivityLaw {
    /// Constant thermal conductivity `k(T) = k0`.
    Constant {
        /// Thermal conductivity `k0 >= 0` [W/(m*K)].
        k0: f64,
    },
    /// Linear temperature-dependent conductivity `k(T) = k0 * (1 + b * (T - t_ref))`.
    ///
    /// Clamped below at `0.0` if `1 + b * (T - t_ref) < 0`.
    Linear {
        /// Reference conductivity `k0 >= 0` at `t_ref` [W/(m*K)].
        k0: f64,
        /// Linear temperature coefficient `b` [1/K].
        b: f64,
        /// Reference temperature `t_ref` \[K\].
        t_ref: f64,
    },
    /// Piecewise-linear tabulated conductivity `k(T)` clamped at table endpoints.
    ///
    /// `temperatures` must be strictly increasing and have the same length as
    /// `conductivities` (at least 2 entries).
    Tabulated {
        /// Strictly increasing temperature breakpoints \[K\].
        temperatures: Vec<f64>,
        /// Non-negative thermal conductivities at each breakpoint [W/(m*K)].
        conductivities: Vec<f64>,
    },
}

impl ConductivityLaw {
    /// Evaluates thermal conductivity `k(temp)` [W/(m*K)] at temperature `temp` \[K\].
    ///
    /// # Panics
    ///
    /// Panics if `temp` is not finite, if `k0 < 0` or not finite, or if a
    /// [`ConductivityLaw::Tabulated`] table has fewer than 2 entries, mismatched
    /// lengths, non-increasing temperatures, or negative/non-finite conductivities.
    pub fn eval(&self, temp: f64) -> f64 {
        assert!(temp.is_finite(), "temperature must be finite, got {temp}");
        match self {
            ConductivityLaw::Constant { k0 } => {
                assert!(
                    *k0 >= 0.0 && k0.is_finite(),
                    "constant conductivity k0 must be non-negative and finite, got {k0}"
                );
                *k0
            }
            ConductivityLaw::Linear { k0, b, t_ref } => {
                assert!(
                    *k0 >= 0.0 && k0.is_finite(),
                    "reference conductivity k0 must be non-negative and finite, got {k0}"
                );
                assert!(b.is_finite() && t_ref.is_finite(), "linear law parameters must be finite");
                (*k0 * (1.0 + *b * (temp - *t_ref))).max(0.0)
            }
            ConductivityLaw::Tabulated {
                temperatures,
                conductivities,
            } => {
                assert!(
                    temperatures.len() >= 2 && temperatures.len() == conductivities.len(),
                    "tabulated conductivity requires >= 2 matching (T, k) pairs"
                );
                for &k in conductivities {
                    assert!(
                        k >= 0.0 && k.is_finite(),
                        "tabulated conductivity must be non-negative and finite, got {k}"
                    );
                }
                for w in temperatures.windows(2) {
                    assert!(
                        w[0].is_finite() && w[1].is_finite() && w[1] > w[0],
                        "tabulated temperatures must be finite and strictly increasing"
                    );
                }
                if temp <= temperatures[0] {
                    return conductivities[0];
                }
                let last = temperatures.len() - 1;
                if temp >= temperatures[last] {
                    return conductivities[last];
                }
                let hi = temperatures.partition_point(|&t| t < temp);
                let lo = hi - 1;
                let frac = (temp - temperatures[lo]) / (temperatures[hi] - temperatures[lo]);
                conductivities[lo] + frac * (conductivities[hi] - conductivities[lo])
            }
        }
    }
}

/// Spatial dimension for peridynamic heat conduction.
///
/// Determines the geometric scaling of the continuous horizon integral and the
/// corresponding constant micro-conductivity `kappa`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dim {
    /// One-dimensional domain (unit cross-sectional area).
    One,
    /// Two-dimensional domain (plate per unit thickness).
    Two,
    /// Three-dimensional domain.
    Three,
}

impl Dim {
    /// Returns the integer spatial dimension `d` (`1`, `2`, or `3`).
    ///
    /// Formula: `d = 1` for [`Dim::One`], `2` for [`Dim::Two`], and `3` for
    /// [`Dim::Three`].
    pub fn n(self) -> usize {
        match self {
            Dim::One => 1,
            Dim::Two => 2,
            Dim::Three => 3,
        }
    }
}

/// Computes the constant peridynamic micro-conductivity `kappa` such that the
/// continuous horizon integral of `kappa * (T_j - T_i) / |xi|` reproduces the
/// classical Fourier heat rate `k * Laplacian(T)`.
///
/// Expanding `T(x + xi) - T(x)` in a Taylor series about `x` and integrating
/// over the complete spherical horizon `H_delta = { xi : |xi| <= delta }` yields
/// `kappa = 2 * d * k / integral_{H_delta} |xi| dV'`, giving:
///
/// - 1D ([`Dim::One`], unit cross-section): `kappa = 2 * k / delta^2`
/// - 2D ([`Dim::Two`], plate per unit thickness): `kappa = 6 * k / (pi * delta^3)`
/// - 3D ([`Dim::Three`]): `kappa = 6 * k / (pi * delta^4)`
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71-96,
/// doi:10.1016/j.jcp.2014.01.027 (constant micro-conductivity `1/|xi|` kernel,
/// with unit cross-section in 1D and unit thickness in 2D). See also Bobaru, F.
/// & Duangpanya, M. (2010), "The peridynamic formulation for transient heat
/// conduction", *Int. J. Heat Mass Transf.* 53(19-20), 4047-4059,
/// doi:10.1016/j.ijheatmasstransfer.2010.05.024, and Bobaru, F. & Duangpanya, M.
/// (2012), "A peridynamic formulation for transient heat conduction in bodies
/// with evolving discontinuities", *J. Comput. Phys.* 231(7), 2764-2785,
/// doi:10.1016/j.jcp.2011.12.017 (which formulate the `1/|xi|^2` kernel).
///
/// # Panics
///
/// Panics if `delta <= 0.0`, `!delta.is_finite()`, `k < 0.0`, or `!k.is_finite()`.
pub fn micro_conductivity(k: f64, delta: f64, dim: Dim) -> f64 {
    assert!(
        delta > 0.0 && delta.is_finite(),
        "horizon delta must be positive and finite"
    );
    assert!(
        k >= 0.0 && k.is_finite(),
        "thermal conductivity k must be non-negative and finite"
    );
    match dim {
        Dim::One => 2.0 * k / (delta * delta),
        Dim::Two => 6.0 * k / (PI * delta * delta * delta),
        Dim::Three => 6.0 * k / (PI * delta * delta * delta * delta),
    }
}

/// Computes the pairwise peridynamic heat flow density between points `i` and `j`.
///
/// Formula:
/// `f_h(i, j) = kappa * (t_j - t_i) / xi_len`
///
/// where `kappa` is the bond micro-conductivity, `t_i` and `t_j` are the point
/// temperatures, and `xi_len = |x_j - x_i| > 0` is the bond length. The result
/// is antisymmetric under exchange of `i` and `j`: `f_h(i, j) = -f_h(j, i)`.
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71-96,
/// doi:10.1016/j.jcp.2014.01.027 (building on Bobaru, F. & Duangpanya, M.,
/// 2010, *Int. J. Heat Mass Transf.* 53(19-20), 4047-4059,
/// doi:10.1016/j.ijheatmasstransfer.2010.05.024).
///
/// # Panics
///
/// Panics if `xi_len <= 0.0` or `!xi_len.is_finite()`.
pub fn pair_rate(kappa: f64, t_i: f64, t_j: f64, xi_len: f64) -> f64 {
    assert!(
        xi_len > 0.0 && xi_len.is_finite(),
        "bond length xi_len must be positive and finite"
    );
    kappa * (t_j - t_i) / xi_len
}

/// Computes the effective bond micro-conductivity for temperature-dependent
/// per-point conductivities using the harmonic mean.
///
/// Formula:
/// `kappa_ij = 2 * k_i * k_j / (k_i + k_j)` for `k_i + k_j > 0`, and `0.0` if
/// `k_i == 0.0` or `k_j == 0.0`.
///
/// The harmonic mean is symmetric (`kappa_ij = kappa_ji`), preserving pairwise
/// antisymmetry of bond heat exchange, and produces zero flux whenever either
/// endpoint has zero conductivity.
///
/// Primary source: Patankar, S. V. (1980), *Numerical Heat Transfer and Fluid
/// Flow*, Hemisphere/McGraw-Hill, Section 4.2-3, ISBN 0-07-048740-5,
/// doi:10.1201/9781482234213 (interface harmonic mean); adopted in heterogeneous
/// peridynamic heat conduction in Bobaru, F. & Duangpanya, M. (2010),
/// *Int. J. Heat Mass Transf.* 53(19-20), 4047-4059,
/// doi:10.1016/j.ijheatmasstransfer.2010.05.024, and Bobaru, F. & Duangpanya, M.
/// (2012), *J. Comput. Phys.* 231(7), 2764-2785, doi:10.1016/j.jcp.2011.12.017.
///
/// # Panics
///
/// Panics if `k_i < 0.0`, `k_j < 0.0`, or either value is not finite.
pub fn harmonic_conductivity(k_i: f64, k_j: f64) -> f64 {
    assert!(
        k_i >= 0.0 && k_i.is_finite() && k_j >= 0.0 && k_j.is_finite(),
        "point conductivities must be non-negative and finite"
    );
    let sum = k_i + k_j;
    if sum == 0.0 {
        0.0
    } else {
        2.0 * k_i * k_j / sum
    }
}

/// Computes the volumetric heat rate density `[W/m^3]` at point `i` by summing
/// pairwise bond heat exchanges over its family.
///
/// Each entry in `family` is `(kappa_ij, t_j, xi_len, vol_j)`, where `kappa_ij`
/// is the bond micro-conductivity, `t_j` is the neighbour temperature, `xi_len`
/// is the bond length `|x_j - x_i|`, and `vol_j` is the neighbour volume.
///
/// Formula:
/// `q_dot_i = sum_j kappa_ij * (t_j - t_i) / xi_len * vol_j`
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71-96,
/// doi:10.1016/j.jcp.2014.01.027 (building on Bobaru, F. & Duangpanya, M.,
/// 2010, *Int. J. Heat Mass Transf.* 53(19-20), 4047-4059,
/// doi:10.1016/j.ijheatmasstransfer.2010.05.024).
pub fn heat_rate_density(t_i: f64, family: &[(f64, f64, f64, f64)]) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for &(kappa_ij, t_j, xi_len, vol_j) in family {
        let term = pair_rate(kappa_ij, t_i, t_j, xi_len) * vol_j;
        let next = sum + term;
        // Neumaier compensation retains small exchanges when larger ones cancel.
        if next.is_finite() {
            correction += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
        }
        sum = next;
    }
    sum + correction
}

/// Computes the explicit forward-Euler stable time-step bound at a point.
///
/// Each entry in `family` is `(kappa_ij, xi_len, vol_j)`, where `kappa_ij` is
/// the bond micro-conductivity, `xi_len` is the bond length `|x_j - x_i|`, and
/// `vol_j` is the neighbour volume.
///
/// Formula:
/// `dt_max = rho_c / sum_j (kappa_ij * vol_j / xi_len)`
///
/// where `rho_c` is the volumetric heat capacity `[J/(m^3*K)]`. Returns
/// `f64::INFINITY` if the denominator is zero.
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71-96,
/// doi:10.1016/j.jcp.2014.01.027.
///
/// # Panics
///
/// Panics if `rho_c <= 0.0` or `!rho_c.is_finite()`, or if any `xi_len <= 0.0`,
/// `kappa_ij < 0.0`, `vol_j < 0.0`, or any entry is not finite.
pub fn stable_dt(rho_c: f64, family: &[(f64, f64, f64)]) -> f64 {
    assert!(
        rho_c > 0.0 && rho_c.is_finite(),
        "volumetric heat capacity rho_c must be positive and finite"
    );
    let mut denom = 0.0;
    for &(kappa_ij, xi_len, vol_j) in family {
        assert!(
            xi_len > 0.0 && xi_len.is_finite(),
            "bond length xi_len must be positive and finite"
        );
        assert!(
            kappa_ij >= 0.0 && kappa_ij.is_finite(),
            "bond micro-conductivity must be non-negative and finite"
        );
        assert!(
            vol_j >= 0.0 && vol_j.is_finite(),
            "neighbour volume must be non-negative and finite"
        );
        denom += kappa_ij * vol_j / xi_len;
    }
    if denom == 0.0 {
        f64::INFINITY
    } else {
        rho_c / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattice_family<F>(
        dim: Dim,
        dx: f64,
        m: i32,
        kappa: f64,
        x0: [f64; 3],
        field: F,
    ) -> Vec<(f64, f64, f64, f64)>
    where
        F: Fn(f64, f64, f64) -> f64,
    {
        let delta = (m as f64) * dx;
        let vol = dx.powi(dim.n() as i32);
        let ry = if dim.n() >= 2 { m } else { 0 };
        let rz = if dim.n() >= 3 { m } else { 0 };
        let mut family = Vec::new();
        for ix in -m..=m {
            for iy in -ry..=ry {
                for iz in -rz..=rz {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi_x = (ix as f64) * dx;
                    let xi_y = (iy as f64) * dx;
                    let xi_z = (iz as f64) * dx;
                    let xi_len = (xi_x * xi_x + xi_y * xi_y + xi_z * xi_z).sqrt();
                    if xi_len <= delta + 1e-12 * dx {
                        let t_j = field(x0[0] + xi_x, x0[1] + xi_y, x0[2] + xi_z);
                        family.push((kappa, t_j, xi_len, vol));
                    }
                }
            }
        }
        family
    }

    #[test]
    fn dim_n_values() {
        assert_eq!(Dim::One.n(), 1);
        assert_eq!(Dim::Two.n(), 2);
        assert_eq!(Dim::Three.n(), 3);
    }

    #[test]
    fn uniform_field_gives_zero_rate() {
        let k = 1.8;
        let dx = 0.1;
        let m = 4;
        let delta = (m as f64) * dx;
        let t_const = 295.5;
        for dim in [Dim::One, Dim::Two, Dim::Three] {
            let kappa = micro_conductivity(k, delta, dim);
            let family = lattice_family(dim, dx, m, kappa, [0.0, 0.0, 0.0], |_, _, _| t_const);
            let rate = heat_rate_density(t_const, &family);
            assert!(
                rate.abs() <= 1e-15,
                "uniform field in {:?} gave non-zero rate {}",
                dim,
                rate
            );
        }
    }

    #[test]
    fn linear_field_gives_zero_rate() {
        let k = 2.4;
        let dx = 0.05;
        let m = 4;
        let delta = (m as f64) * dx;
        let x0 = [1.3, -0.7, 0.4];
        let field = |x: f64, y: f64, z: f64| 290.0 + 5.0 * x - 3.0 * y + 2.0 * z;
        let t_i = field(x0[0], x0[1], x0[2]);
        for dim in [Dim::One, Dim::Two, Dim::Three] {
            let kappa = micro_conductivity(k, delta, dim);
            let family = lattice_family(dim, dx, m, kappa, x0, field);
            let rate = heat_rate_density(t_i, &family);
            let scale: f64 = family
                .iter()
                .map(|&(kap, t_j, xi_len, vol_j)| (pair_rate(kap, t_i, t_j, xi_len) * vol_j).abs())
                .sum();
            assert!(scale > 0.0);
            let rel = rate.abs() / scale;
            assert!(
                rel < 1e-10,
                "linear field in {:?} gave relative rate {} >= 1e-10",
                dim,
                rel
            );
        }
    }

    #[test]
    fn quadratic_field_matches_classical_laplacian() {
        // With unadjusted full cell volumes dx^d on a cubic lattice, the discrete
        // Riemann-sum error relative to the continuous ball integral decays with
        // horizon ratio m = delta / dx (for example, in 1D the exact ratio is
        // (m + 1) / m, so m = 4 gives +25% without horizon-boundary volume
        // correction). Using sufficiently resolved m verifies that the continuous
        // micro-conductivity constants reproduce 2 * k within 3% in 1D, 2D, and 3D.
        let k = 2.5;
        let dx = 0.05;
        let x0 = [0.3, -0.2, 0.1];
        let field = |x: f64, _y: f64, _z: f64| x * x;
        let t_i = field(x0[0], x0[1], x0[2]);
        let expected = 2.0 * k;

        for (dim, m) in [(Dim::One, 100), (Dim::Two, 40), (Dim::Three, 20)] {
            let delta = (m as f64) * dx;
            let kappa = micro_conductivity(k, delta, dim);
            let family = lattice_family(dim, dx, m, kappa, x0, field);
            let rate = heat_rate_density(t_i, &family);
            let rel_err = (rate - expected).abs() / expected;
            assert!(
                rel_err < 0.03,
                "quadratic field in {:?} (m={}): rate={}, expected={}, rel_err={}",
                dim,
                m,
                rate,
                expected,
                rel_err
            );
        }
    }

    #[test]
    fn pairwise_antisymmetry_conserves_total_heat_rate() {
        let delta = 1.5;
        let coords = [
            [0.0, 0.0, 0.0],
            [0.4, 0.2, -0.1],
            [-0.3, 0.5, 0.2],
            [0.6, -0.4, 0.3],
            [-0.5, -0.3, -0.4],
            [0.1, 0.1, 0.8],
            [0.9, 0.5, 0.4],
        ];
        let vols = [0.12, 0.08, 0.15, 0.10, 0.20, 0.09, 0.14];
        let temps = [300.0, 312.5, 285.0, 340.0, 270.0, 305.0, 325.0];
        let k_points = [1.2, 2.5, 0.8, 3.1, 1.7, 2.0, 0.5];
        let kappas: Vec<f64> = k_points
            .iter()
            .map(|&k| micro_conductivity(k, delta, Dim::Three))
            .collect();

        let n = coords.len();
        let mut total_power = 0.0;
        let mut power_scale = 0.0;
        for i in 0..n {
            let mut family = Vec::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx: f64 = coords[j][0] - coords[i][0];
                let dy: f64 = coords[j][1] - coords[i][1];
                let dz: f64 = coords[j][2] - coords[i][2];
                let xi_len = (dx * dx + dy * dy + dz * dz).sqrt();
                if xi_len <= delta {
                    let kappa_ij = harmonic_conductivity(kappas[i], kappas[j]);
                    family.push((kappa_ij, temps[j], xi_len, vols[j]));
                }
            }
            let rate_i = heat_rate_density(temps[i], &family);
            let power_i = rate_i * vols[i];
            total_power += power_i;
            power_scale += power_i.abs();
        }
        assert!(power_scale > 0.0);
        let rel = total_power.abs() / power_scale;
        assert!(
            rel < 1e-12,
            "total heat power not conserved: total={}, scale={}, rel={}",
            total_power,
            power_scale,
            rel
        );
    }

    #[test]
    fn harmonic_conductivity_properties() {
        assert!((harmonic_conductivity(2.0, 6.0) - 3.0).abs() < 1e-14);
        assert!((harmonic_conductivity(4.5, 4.5) - 4.5).abs() < 1e-14);
        assert_eq!(
            harmonic_conductivity(1.7, 3.9),
            harmonic_conductivity(3.9, 1.7)
        );
        assert_eq!(harmonic_conductivity(0.0, 5.0), 0.0);
        assert_eq!(harmonic_conductivity(5.0, 0.0), 0.0);
        assert_eq!(harmonic_conductivity(0.0, 0.0), 0.0);
    }

    #[test]
    fn stable_dt_matches_formula() {
        let rho_c = 2.0e6;
        let family = [(100.0, 0.1, 0.001), (200.0, 0.2, 0.002), (150.0, 0.15, 0.003)];
        let denom = 100.0 * 0.001 / 0.1 + 200.0 * 0.002 / 0.2 + 150.0 * 0.003 / 0.15;
        let expected = rho_c / denom;
        let dt = stable_dt(rho_c, &family);
        assert!((dt - expected).abs() / expected < 1e-14);
        assert!(stable_dt(rho_c, &[]).is_infinite());
    }

    #[test]
    fn conductivity_laws_evaluate_correctly() {
        let c = ConductivityLaw::Constant { k0: 12.5 };
        assert!((c.eval(300.0) - 12.5).abs() < 1e-14);

        let lin = ConductivityLaw::Linear {
            k0: 2.0,
            b: 0.01,
            t_ref: 300.0,
        };
        assert!((lin.eval(300.0) - 2.0).abs() < 1e-14);
        assert!((lin.eval(400.0) - 4.0).abs() < 1e-14);
        assert_eq!(lin.eval(100.0), 0.0); // clamped at 0

        let tab = ConductivityLaw::Tabulated {
            temperatures: vec![200.0, 300.0, 500.0],
            conductivities: vec![1.0, 3.0, 7.0],
        };
        assert!((tab.eval(150.0) - 1.0).abs() < 1e-14);
        assert!((tab.eval(250.0) - 2.0).abs() < 1e-14);
        assert!((tab.eval(400.0) - 5.0).abs() < 1e-14);
        assert!((tab.eval(600.0) - 7.0).abs() < 1e-14);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::heat_rate_density;

    // At 300 K the outer bonds contribute exactly +2^54 and -2^54 W/m^3.
    const HOT: (f64, f64, f64, f64) = (18_014_398_509_481_984.0, 301.0, 1.0, 1.0);
    const COLD: (f64, f64, f64, f64) = (HOT.0, 299.0, 1.0, 1.0);
    const WEAK: (f64, f64, f64, f64) = (2.0, 301.0, 1.0, 0.5);

    #[test]
    fn weak_bond_survives_cancellation() {
        assert_eq!(heat_rate_density(300.0, &[HOT, WEAK, COLD]), 1.0);
    }

    #[test]
    fn opposing_bonds_cancel_before_weak_bond() {
        assert_eq!(heat_rate_density(300.0, &[HOT, COLD, WEAK]), 1.0);
    }

    #[test]
    fn uniform_conductivity_preserves_half_ulp_before_large_bonds() {
        // 1D lattice, dx = 1/4, horizon = 1. Only three neighbours differ
        // from the centre: x = -1, -1/4 and +1/4, in lattice traversal order.
        let kappa = super::micro_conductivity(1.0, 1.0, super::Dim::One);
        let warmer = f64::from_bits(300.0_f64.to_bits() + 1);
        let family = [
            (kappa, warmer, 1.0, 0.25),
            (kappa, 428.0, 0.25, 0.25),
            (kappa, 172.0, 0.25, 0.25),
        ];
        // The inner pair cancels (+256, -256). One step above 300 K
        // contributes 2 * 2^-44 / 4 = 2^-45, half an upward ulp at 256.
        assert_eq!(heat_rate_density(300.0, &family), 2.0_f64.powi(-45));
    }
}
