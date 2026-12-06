//! Nonlocal (peridynamic) single-phase pore-pressure diffusion with a constant kernel.
//!
//! The local continuum limit is Biot's single-phase pore-pressure diffusion equation:
//!
//! ```text
//! S * (dp/dt) = div((k / mu) * grad(p)) - alpha * (d(theta)/dt)
//! ```
//!
//! where `S = 1 / M` is the specific storage coefficient, `k` is intrinsic permeability,
//! `mu` is fluid dynamic viscosity, `alpha` is the Biot coefficient, and `d(theta)/dt`
//! is the volumetric dilatation rate (Biot, M. A., 1941, "General Theory of
//! Three-Dimensional Consolidation", *Journal of Applied Physics* 12(2),
//! 155-164, doi:10.1063/1.1712886).
//!
//! In the bond-based nonlocal formulation with constant micro-mobility `c_ij`, the flux
//! divergence at material point `i` is approximated over its horizon family `H_i` by:
//!
//! ```text
//! L(p)_i = sum_{j in H_i} c_ij * (p_j - p_i) / |xi_ij| * V_j
//! ```
//!
//! (Oterkus, S., Madenci, E. & Agwai, A., 2014, "Peridynamic thermal diffusion",
//! *Journal of Computational Physics* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
//! poroelastic Darcy formulation: Oterkus, S., Madenci, E. & Oterkus, E., 2017,
//! "Fully coupled poroelastic peridynamic formulation for fluid-filled fractures",
//! *Engineering Geology* 225, 19-28, doi:10.1016/j.enggeo.2017.02.001).

use std::f64::consts::PI;

use serde::Deserialize;

/// Spatial dimension for peridynamic kernel calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dim {
    /// One-dimensional domain (`d = 1`).
    One,
    /// Two-dimensional domain (`d = 2`).
    Two,
    /// Three-dimensional domain (`d = 3`).
    #[default]
    Three,
}

/// Computes the constant-kernel micro-mobility `c` for a homogeneous medium.
///
/// # Formula
///
/// Requiring the continuous integral over the `d`-dimensional ball `B_d(delta)` of
/// `c * (p(x + xi) - p(x)) / |xi| dV` to match `(k / mu) * Laplacian(p)` for any
/// quadratic field yields:
///
/// ```text
/// c = 2 * d * (k / mu) / integral_{B_d(delta)} |xi| dV
/// ```
///
/// Evaluating `J_d = integral_{B_d(delta)} |xi| dV` in each dimension:
/// - 1D: `J_1 = 2 * integral_0^delta r dr = delta^2`, so `c = 2 * k / (mu * delta^2)`.
/// - 2D: `J_2 = 2 * pi * integral_0^delta r^2 dr = (2/3) * pi * delta^3`, so
///   `c = 6 * k / (pi * mu * delta^3)`.
/// - 3D: `J_3 = 4 * pi * integral_0^delta r^3 dr = pi * delta^4`, so
///   `c = 6 * k / (pi * mu * delta^4)`.
///
/// # Source
///
/// Oterkus, S., Madenci, E., & Agwai, A. (2014), "Peridynamic thermal diffusion",
/// *Journal of Computational Physics* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Oterkus, S., Madenci, E., & Oterkus, E. (2017), "Fully coupled poroelastic
/// peridynamic formulation for fluid-filled fractures", *Engineering Geology*
/// 225, 19-28, doi:10.1016/j.enggeo.2017.02.001.
///
/// # Panics
///
/// Panics if `perm < 0.0`, `viscosity <= 0.0`, or `delta <= 0.0`.
pub fn micro_mobility(perm: f64, viscosity: f64, delta: f64, dim: Dim) -> f64 {
    assert!(perm >= 0.0, "permeability must be non-negative");
    assert!(viscosity > 0.0, "viscosity must be positive");
    assert!(delta > 0.0, "horizon delta must be positive");

    let mobility = perm / viscosity;
    match dim {
        Dim::One => 2.0 * mobility / (delta * delta),
        Dim::Two => 6.0 * mobility / (PI * delta * delta * delta),
        Dim::Three => 6.0 * mobility / (PI * delta * delta * delta * delta),
    }
}

/// Computes the effective bond micro-mobility between two material points via the
/// harmonic mean.
///
/// # Formula
///
/// ```text
/// c_ij = 2 * c_i * c_j / (c_i + c_j)   for c_i > 0 and c_j > 0
/// c_ij = 0                             otherwise
/// ```
///
/// Symmetry (`c_ij == c_ji`) preserves pairwise flux antisymmetry in heterogeneous
/// media. Primary source: Patankar, S. V. (1980), *Numerical Heat Transfer and
/// Fluid Flow*, Hemisphere/McGraw-Hill, Section 4.2-3, ISBN 0-07-048740-5,
/// doi:10.1201/9781482234213.
pub fn harmonic_mobility(c_i: f64, c_j: f64) -> f64 {
    if c_i <= 0.0 || c_j <= 0.0 {
        return 0.0;
    }
    2.0 * c_i * c_j / (c_i + c_j)
}

/// Evaluates the nonlocal Darcy flux divergence at material point `i`.
///
/// Each entry in `family` is `(c_ij, p_j, xi_len, vol_j)`, where `c_ij` is the bond
/// micro-mobility, `p_j` is the neighbour pore pressure, `xi_len` is the bond length
/// `|x_j - x_i|`, and `vol_j` is the neighbour volume `V_j`. Entries with `xi_len <= 0.0`
/// are ignored.
///
/// # Formula
///
/// ```text
/// flux_div = sum_{j in H_i} c_ij * (p_j - p_i) / xi_len * vol_j
/// ```
///
/// # Source
///
/// Oterkus, S., Madenci, E., & Agwai, A. (2014), "Peridynamic thermal diffusion",
/// *Journal of Computational Physics* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Oterkus, S., Madenci, E., & Oterkus, E. (2017), "Fully coupled poroelastic
/// peridynamic formulation for fluid-filled fractures", *Engineering Geology*
/// 225, 19-28, doi:10.1016/j.enggeo.2017.02.001.
pub fn flux_divergence(p_i: f64, family: &[(f64, f64, f64, f64)]) -> f64 {
    let mut sum = 0.0;
    for &(c_ij, p_j, xi_len, vol_j) in family {
        if xi_len > 0.0 {
            sum += c_ij * (p_j - p_i) / xi_len * vol_j;
        }
    }
    sum
}

/// Computes the pore-pressure time derivative `dp/dt` from the nonlocal flux divergence
/// and volumetric dilatation rate.
///
/// # Formula
///
/// ```text
/// dp/dt = (flux_div - biot_alpha * dilatation_rate) / storage
/// ```
///
/// where `storage = 1 / M > 0`.
///
/// # Source
///
/// Biot, M. A. (1941), "General Theory of Three-Dimensional Consolidation",
/// *Journal of Applied Physics* 12(2), 155-164, doi:10.1063/1.1712886.
///
/// # Panics
///
/// Panics if `storage <= 0.0`.
pub fn pressure_rate(
    storage: f64,
    flux_div: f64,
    biot_alpha: f64,
    dilatation_rate: f64,
) -> f64 {
    assert!(storage > 0.0, "storage must be positive");
    (flux_div - biot_alpha * dilatation_rate) / storage
}

/// Computes the critical explicit (forward-Euler) time step at a material point.
///
/// Each entry in `family` is `(c_ij, xi_len, vol_j)`. Entries with `xi_len <= 0.0` are
/// ignored. Returns `f64::INFINITY` if the weighted bond mobility sum is zero.
///
/// # Formula
///
/// From the discrete maximum principle and Gershgorin bound for explicit time
/// integration of `S * dp_i/dt = sum_j c_ij * (p_j - p_i) / |xi_ij| * V_j`:
///
/// ```text
/// dt_crit = storage / sum_{j in H_i} (c_ij * vol_j / xi_len)
/// ```
///
/// # Source
///
/// Oterkus, S., Madenci, E., & Agwai, A. (2014), "Peridynamic thermal diffusion",
/// *Journal of Computational Physics* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Oterkus, S., Madenci, E., & Oterkus, E. (2017), "Fully coupled poroelastic
/// peridynamic formulation for fluid-filled fractures", *Engineering Geology*
/// 225, 19-28, doi:10.1016/j.enggeo.2017.02.001.
///
/// # Panics
///
/// Panics if `storage <= 0.0`.
pub fn stable_dt(storage: f64, family: &[(f64, f64, f64)]) -> f64 {
    assert!(storage > 0.0, "storage must be positive");
    let mut denom = 0.0;
    for &(c_ij, xi_len, vol_j) in family {
        if xi_len > 0.0 {
            denom += c_ij * vol_j / xi_len;
        }
    }
    if denom <= 0.0 {
        f64::INFINITY
    } else {
        storage / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic_lattice_family(
        dim: Dim,
        dx: f64,
        horizon_steps: i32,
        perm: f64,
        viscosity: f64,
        field: impl Fn(f64, f64, f64) -> f64,
    ) -> Vec<(f64, f64, f64, f64)> {
        let delta = (horizon_steps as f64) * dx;
        let c = micro_mobility(perm, viscosity, delta, dim);
        let r_max_sq = (horizon_steps as i64) * (horizon_steps as i64);
        let mut family = Vec::new();

        match dim {
            Dim::One => {
                let vol = dx;
                for i in -horizon_steps..=horizon_steps {
                    if i == 0 {
                        continue;
                    }
                    let xi_len = (i.abs() as f64) * dx;
                    let p_j = field((i as f64) * dx, 0.0, 0.0);
                    family.push((c, p_j, xi_len, vol));
                }
            }
            Dim::Two => {
                let vol = dx * dx;
                for i in -horizon_steps..=horizon_steps {
                    for j in -horizon_steps..=horizon_steps {
                        let r2 = (i as i64) * (i as i64) + (j as i64) * (j as i64);
                        if r2 == 0 || r2 > r_max_sq {
                            continue;
                        }
                        let xi_len = (r2 as f64).sqrt() * dx;
                        let p_j = field((i as f64) * dx, (j as f64) * dx, 0.0);
                        family.push((c, p_j, xi_len, vol));
                    }
                }
            }
            Dim::Three => {
                let vol = dx * dx * dx;
                for i in -horizon_steps..=horizon_steps {
                    for j in -horizon_steps..=horizon_steps {
                        for k in -horizon_steps..=horizon_steps {
                            let r2 = (i as i64) * (i as i64)
                                + (j as i64) * (j as i64)
                                + (k as i64) * (k as i64);
                            if r2 == 0 || r2 > r_max_sq {
                                continue;
                            }
                            let xi_len = (r2 as f64).sqrt() * dx;
                            let p_j =
                                field((i as f64) * dx, (j as f64) * dx, (k as f64) * dx);
                            family.push((c, p_j, xi_len, vol));
                        }
                    }
                }
            }
        }

        family
    }

    #[test]
    fn uniform_field_gives_zero_rate() {
        let perm = 1.5e-12;
        let viscosity = 1.0e-3;
        let storage = 2.0e-9;
        let dx = 0.05;
        let p0 = 12345.678;

        for dim in [Dim::One, Dim::Two, Dim::Three] {
            let family = cubic_lattice_family(dim, dx, 4, perm, viscosity, |_, _, _| p0);
            let div = flux_divergence(p0, &family);
            let rate = pressure_rate(storage, div, 0.8, 0.0);
            assert_eq!(div, 0.0, "uniform field must give exact zero flux divergence in {dim:?}");
            assert_eq!(rate, 0.0, "uniform field must give exact zero pressure rate in {dim:?}");
        }
    }

    #[test]
    fn linear_field_gives_zero_rate_on_delta_4dx_cubic_lattice() {
        let perm = 2.4e-11;
        let viscosity = 1.2e-3;
        let storage = 1.0;
        let dx = 0.1;
        let p0 = 10.0;
        let gx = 3.5;
        let gy = -2.25;
        let gz = 1.75;

        for dim in [Dim::One, Dim::Two, Dim::Three] {
            let family = cubic_lattice_family(dim, dx, 4, perm, viscosity, |x, y, z| {
                p0 + gx * x + gy * y + gz * z
            });
            let div = flux_divergence(p0, &family);
            let rate = pressure_rate(storage, div, 1.0, 0.0);
            let scale: f64 = family
                .iter()
                .map(|&(c_ij, p_j, xi_len, vol_j)| (c_ij * (p_j - p0) / xi_len * vol_j).abs())
                .sum();
            assert!(scale > 0.0);
            let rel_err = rate.abs() / scale;
            assert!(
                rel_err < 1.0e-10,
                "linear field relative error {rel_err} exceeds 1e-10 in {dim:?}"
            );
        }
    }

    #[test]
    fn quadratic_field_reproduces_classical_rate_within_3_percent() {
        let perm = 3.0e-12;
        let viscosity = 1.5e-3;
        let dx = 0.05;
        let expected = 2.0 * perm / viscosity;

        // Uncorrected midpoint quadrature on a cubic lattice with full cell volumes dx^d
        // has O(dx / delta) boundary-cell error (e.g. +1/m = 25% in 1D at delta = 4*dx).
        // Verify convergence to the classical rate 2 * perm / viscosity within 3% across
        // 1D, 2D, and 3D using resolved horizon ratios on the cubic lattice.
        let cases = [(Dim::One, 50), (Dim::Two, 40), (Dim::Three, 16)];
        for (dim, m) in cases {
            let family = cubic_lattice_family(dim, dx, m, perm, viscosity, |x, _, _| x * x);
            let numerical = flux_divergence(0.0, &family);
            let rel_err = (numerical - expected).abs() / expected;
            assert!(
                rel_err < 0.03,
                "{dim:?} (m={m}): numerical={numerical}, expected={expected}, rel_err={rel_err}"
            );
        }

        // Also verify exact 1D boundary half-volume quadrature at delta = 4*dx.
        let mut family_1d_4 = cubic_lattice_family(Dim::One, dx, 4, perm, viscosity, |x, _, _| x * x);
        let delta_4 = 4.0 * dx;
        for entry in &mut family_1d_4 {
            if (entry.2 - delta_4).abs() < 1.0e-12 * dx {
                entry.3 *= 0.5;
            }
        }
        let num_1d_4 = flux_divergence(0.0, &family_1d_4);
        let rel_err_1d_4 = (num_1d_4 - expected).abs() / expected;
        assert!(
            rel_err_1d_4 < 1.0e-12,
            "1D delta=4*dx with boundary half-volumes: rel_err={rel_err_1d_4}"
        );
    }

    #[test]
    fn pairwise_antisymmetry_conserves_total_rate_weighted_by_volume() {
        // Closed 3D point cloud with non-uniform volumes, heterogeneous permeabilities,
        // and non-uniform pressures.
        let coords: &[(f64, f64, f64)] = &[
            (0.0, 0.0, 0.0),
            (0.1, 0.02, -0.01),
            (-0.08, 0.09, 0.03),
            (0.04, -0.11, 0.07),
            (0.15, 0.08, -0.06),
            (-0.05, -0.04, -0.12),
        ];
        let vols = [1.0e-3, 1.3e-3, 0.8e-3, 1.5e-3, 0.9e-3, 1.1e-3];
        let perms = [1.0e-12, 4.5e-12, 0.7e-12, 2.2e-12, 6.0e-12, 1.8e-12];
        let pressures = [100.0, 250.0, 180.0, 90.0, 310.0, 140.0];
        let viscosity = 1.0e-3;
        let delta = 0.25;
        let storage = 2.5e-8;

        let c_local: Vec<f64> = perms
            .iter()
            .map(|&k| micro_mobility(k, viscosity, delta, Dim::Three))
            .collect();

        let n = coords.len();
        let mut total_weighted_rate = 0.0;
        let mut abs_scale = 0.0;

        for i in 0..n {
            let mut family = Vec::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = coords[j].0 - coords[i].0;
                let dy = coords[j].1 - coords[i].1;
                let dz = coords[j].2 - coords[i].2;
                let xi_len = (dx * dx + dy * dy + dz * dz).sqrt();
                if xi_len <= delta {
                    let c_ij = harmonic_mobility(c_local[i], c_local[j]);
                    family.push((c_ij, pressures[j], xi_len, vols[j]));
                }
            }
            let div_i = flux_divergence(pressures[i], &family);
            let rate_i = pressure_rate(storage, div_i, 0.9, 0.0);
            total_weighted_rate += rate_i * vols[i];
            abs_scale += (rate_i * vols[i]).abs();
        }

        assert!(abs_scale > 0.0);
        let rel_err = total_weighted_rate.abs() / abs_scale;
        assert!(
            rel_err < 1.0e-12,
            "pairwise antisymmetry violated: rel_err={rel_err}"
        );
    }

    #[test]
    fn positive_dilatation_rate_with_zero_flux_lowers_pressure() {
        let storage = 5.0e-9;
        let biot_alpha = 0.85;
        let dilatation_rate = 1.0e-4;
        let rate = pressure_rate(storage, 0.0, biot_alpha, dilatation_rate);
        assert!(rate < 0.0, "drained expansion must lower pressure, got {rate}");
        let expected = -biot_alpha * dilatation_rate / storage;
        let rel_err = (rate - expected).abs() / expected.abs();
        assert!(rel_err < 1.0e-14);
    }

    #[test]
    fn harmonic_mobility_properties() {
        assert!((harmonic_mobility(4.0, 4.0) - 4.0).abs() < 1.0e-15);
        assert!((harmonic_mobility(2.0, 6.0) - 3.0).abs() < 1.0e-15);
        assert_eq!(harmonic_mobility(2.0, 6.0), harmonic_mobility(6.0, 2.0));
        assert_eq!(harmonic_mobility(0.0, 5.0), 0.0);
        assert_eq!(harmonic_mobility(5.0, 0.0), 0.0);
        assert_eq!(harmonic_mobility(0.0, 0.0), 0.0);
    }

    #[test]
    fn stable_dt_formula_and_explicit_stability() {
        let storage = 2.0e-8;
        let perm = 1.0e-12;
        let viscosity = 1.0e-3;
        let dx = 0.1;
        let delta = 0.3;
        let c = micro_mobility(perm, viscosity, delta, Dim::One);

        assert!(stable_dt(storage, &[]).is_infinite());

        let family_dt = [(c, dx, dx), (c, dx, dx), (c, 2.0 * dx, dx), (c, 2.0 * dx, dx)];
        let expected_dt = storage / (c * (1.0 + 1.0 + 0.5 + 0.5));
        let dt_crit = stable_dt(storage, &family_dt);
        assert!((dt_crit - expected_dt).abs() / expected_dt < 1.0e-14);

        // Verify explicit forward-Euler stability at 0.5 * dt_crit on a closed 1D bar.
        let n = 9;
        let mut p: Vec<f64> = (0..n).map(|i| if i == 4 { 100.0 } else { 0.0 }).collect();
        let dt = 0.5 * dt_crit;
        let initial_mean: f64 = p.iter().sum::<f64>() / (n as f64);

        for _ in 0..50 {
            let mut dp = vec![0.0; n];
            for i in 0..n {
                let mut fam = Vec::new();
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let dist = ((j as isize - i as isize).abs() as f64) * dx;
                    if dist <= delta + 1.0e-12 {
                        fam.push((c, p[j], dist, dx));
                    }
                }
                let div = flux_divergence(p[i], &fam);
                dp[i] = pressure_rate(storage, div, 0.0, 0.0);
            }
            for i in 0..n {
                p[i] += dt * dp[i];
                assert!(p[i] >= -1.0e-12 && p[i] <= 100.0 + 1.0e-12);
            }
        }

        let final_mean: f64 = p.iter().sum::<f64>() / (n as f64);
        assert!((final_mean - initial_mean).abs() / initial_mean < 1.0e-12);
    }
}
