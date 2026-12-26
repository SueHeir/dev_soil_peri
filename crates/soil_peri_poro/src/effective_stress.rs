//! Biot effective-stress coupling for the 3-D ordinary state-based linear
//! peridynamic solid (LPS).
//!
//! ## Force-state convention
//!
//! Following `soil_peri_state` and Silling, Epton, Weckner, Xu & Askari,
//! *Peridynamic States and Constitutive Modeling*, Journal of Elasticity **88**
//! (2007) 151–184 (doi:10.1007/s10659-007-9125-1), for a reference bond
//! `xi = x_j - x_i` of length `|xi|`, deformed bond `y_ij = y_j - y_i` with
//! unit direction `M_ij = y_ij / |y_ij|`, influence function `omega(|xi|)`,
//! weighted volume `m = sum_j omega(|xi|) |xi|^2 V_j`, dilatation `theta`,
//! and deviatoric extension `e_d = e - theta |xi| / 3`, the elastic scalar
//! force state is
//!
//! ```text
//! t_eff = (3 K theta / m) omega(|xi|) |xi| + (15 mu / m) omega(|xi|) e_d
//! ```
//!
//! and the pairwise force density exerted on point `i` by point `j` is
//!
//! ```text
//! f_ij V_j = (t_ij + t_ji) M_ij V_j.
//! ```
//!
//! ## Biot effective-stress coupling and virial verification
//!
//! Under the tension-positive Biot effective-stress relation
//! `sigma = sigma_eff - biot_alpha * p * I` (Biot, M. A., 1941, "General Theory
//! of Three-Dimensional Consolidation", *J. Appl. Phys.* **12**(2), 155-164,
//! doi:10.1063/1.1712886; peridynamic poroelastic state coupling: Ouchi, H.,
//! Katiyar, A., York, J., Foster, J. T. & Sharma, M. M., 2015, *Comput. Mech.*
//! **55**(3), 561-576, doi:10.1007/s00466-015-1123-8; Oterkus, S., Madenci, E.
//! & Oterkus, E., 2017, "Fully coupled poroelastic peridynamic formulation for
//! fluid-filled fractures", *Eng. Geol.* **225**, 19-28,
//! doi:10.1016/j.enggeo.2017.02.001), pore pressure `p` adds an isotropic
//! scalar force state
//!
//! ```text
//! t_p = -(3 * biot_alpha * p / m) * omega(|xi|) * |xi|.
//! ```
//!
//! **Virial verification:** For a uniform pore pressure `p` on an interior
//! point with complete symmetric family `H`, `t_ij = t_ji = t_p`, so the
//! pairwise bond force-density vector in the reference configuration
//! (`M_ij = xi / |xi|`) is
//!
//! ```text
//! f_ij = (t_ij + t_ji) M_ij = 2 * t_p * (xi / |xi|)
//!      = -(6 * biot_alpha * p / m) * omega(|xi|) * xi.
//! ```
//!
//! Substituting into the virial / peridynamic stress tensor (Lehoucq, R. B. &
//! Silling, S. A., 2008, "Force flux and the peridynamic stress tensor",
//! *J. Mech. Phys. Solids* **56**(4), 1566-1577, doi:10.1016/j.jmps.2007.08.004)
//!
//! ```text
//! sigma = 0.5 * sum_j (f_ij (x) xi_ij) V_j
//!       = -(3 * biot_alpha * p / m) * sum_j omega(|xi_ij|) (xi_ij (x) xi_ij) V_j.
//! ```
//!
//! By cubic/isotropic symmetry of the complete family `H`, off-diagonal
//! components vanish and each diagonal component satisfies
//! `sum_j omega(|xi|) xi_a^2 V_j = (1/3) sum_j omega(|xi|) |xi|^2 V_j = m / 3`,
//! yielding
//!
//! ```text
//! sigma = -(3 * biot_alpha * p / m) * (m / 3) * I = -biot_alpha * p * I.
//! ```
//!
//! In plane strain the sum over the flat family is `m / 2`, so the factor 3 becomes 2.

use soil_peri_atom::dilatation_factor;

/// Pore-pressure contribution to the 3-D LPS scalar force state.
///
/// Formula:
/// ```text
/// t_p = -(3 * biot_alpha * p / m) * omega * xi_len
/// ```
///
/// Returns `0.0` if the weighted volume `m <= 0.0`.
///
/// Derived from the tension-positive Biot effective-stress law
/// `sigma = sigma_eff - biot_alpha * p * I` (Biot, 1941, doi:10.1063/1.1712886)
/// paired with the LPS scalar force state of Silling et al. (2007,
/// doi:10.1007/s10659-007-9125-1); peridynamic poroelastic state-based coupling
/// follows Ouchi, H., Katiyar, A., York, J., Foster, J. T. & Sharma, M. M.
/// (2015), *Comput. Mech.* 55(3), 561-576, doi:10.1007/s00466-015-1123-8, and
/// Oterkus, S., Madenci, E. & Oterkus, E. (2017), *Eng. Geol.* 225, 19-28,
/// doi:10.1016/j.enggeo.2017.02.001.
#[inline]
pub fn pressure_scalar_state(
    biot_alpha: f64,
    p: f64,
    m: f64,
    omega: f64,
    xi_len: f64,
) -> f64 {
    pressure_scalar_state_for_dim(biot_alpha, p, m, omega, xi_len, 3)
}

/// [`pressure_scalar_state`] for a family of dimension `dim`, with coefficient 2 in plane strain.
#[inline]
pub fn pressure_scalar_state_for_dim(
    biot_alpha: f64,
    p: f64,
    m: f64,
    omega: f64,
    xi_len: f64,
    dim: usize,
) -> f64 {
    if m <= 0.0 {
        return 0.0;
    }
    -(dilatation_factor(dim) * biot_alpha * p / m) * omega * xi_len
}

/// Pairwise bond force density on point `i` from neighbour `j` in the
/// ordinary state-based LPS assembly.
///
/// Formula:
/// ```text
/// f_ij * V_j = (t_ij + t_ji) * (y_ij / |y_ij|) * vol_j
/// ```
///
/// where `t_ij` and `t_ji` are the scalar force states evaluated at endpoints
/// `i` and `j` (including any pore-pressure contribution `t_p`), `y_ij` is the
/// deformed bond vector `y_j - y_i`, and `vol_j` is the neighbour quadrature
/// volume `V_j`. Returns `[0.0; 3]` if `|y_ij| == 0.0`.
///
/// Matches the ordinary state-based assembly of Silling et al. (2007) and
/// `soil_peri_state`.
#[inline]
pub fn pair_force_density(
    t_ij: f64,
    t_ji: f64,
    y_ij: [f64; 3],
    vol_j: f64,
) -> [f64; 3] {
    let y_len = (y_ij[0] * y_ij[0] + y_ij[1] * y_ij[1] + y_ij[2] * y_ij[2]).sqrt();
    if y_len == 0.0 {
        return [0.0; 3];
    }
    let coeff = (t_ij + t_ji) * vol_j / y_len;
    [coeff * y_ij[0], coeff * y_ij[1], coeff * y_ij[2]]
}

/// Virial stress tensor at a point from its neighbour family.
///
/// Formula (Lehoucq, R. B. & Silling, S. A., 2008, "Force flux and the
/// peridynamic stress tensor", *J. Mech. Phys. Solids* 56(4), 1566-1577,
/// doi:10.1016/j.jmps.2007.08.004):
/// ```text
/// sigma[a][b] = 0.5 * sum_j force_state_vector_j[a] * xi_j[b] * vol_j
/// ```
///
/// ## Convention
///
/// Each entry of `family` is `(xi, force_state_vector, vol_j)`, where:
/// - `xi` is the reference bond vector `x_j - x_i`,
/// - `force_state_vector` is the **pairwise** bond force-density vector
///   `f_ij = T[x_i]<xi_ij> - T[x_j]<-xi_ij> = (t_ij + t_ji) * unit(y_ij)`
///   (equivalently `pair_force_density(t_ij, t_ji, y_ij, 1.0)`),
/// - `vol_j` is the neighbour quadrature volume `V_j`.
///
/// With this pairwise convention, a uniform pure-pressure state
/// `t_ij = t_ji = t_p = -(3 * biot_alpha * p / m) * omega * |xi|` gives
/// `force_state_vector = 2 * t_p * unit(xi)`, and the factor `0.5` cancels
/// the factor `2` so that `virial_stress` recovers `-biot_alpha * p * I`.
/// (Note: if one instead sums the single-sided force state
/// `T[x_i]<xi> = t_ij * unit(y_ij)`, the stress integral has no `0.5` factor.)
pub fn virial_stress(family: &[([f64; 3], [f64; 3], f64)]) -> [[f64; 3]; 3] {
    let mut sigma = [[0.0f64; 3]; 3];
    for &(xi, force_state_vector, vol_j) in family {
        let half_v = 0.5 * vol_j;
        for a in 0..3 {
            let fa = force_state_vector[a] * half_v;
            for b in 0..3 {
                sigma[a][b] += fa * xi[b];
            }
        }
    }
    sigma
}

#[cfg(test)]
mod tests {
    use super::*;

    type LatticeFamily = Vec<([f64; 3], f64, f64, f64)>;

    /// Builds a complete interior cubic-lattice family with `delta = 3 * dx`,
    /// `omega = 1 / |xi|`, and discrete weighted volume `m = sum omega * |xi|^2 * V`.
    fn cubic_lattice_family(dx: f64) -> (LatticeFamily, f64) {
        let delta = 3.0 * dx;
        let vol = dx * dx * dx;
        let mut bonds = Vec::new();
        let mut m = 0.0;
        for ix in -3i32..=3 {
            for iy in -3i32..=3 {
                for iz in -3i32..=3 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi = [ix as f64 * dx, iy as f64 * dx, iz as f64 * dx];
                    let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                    if r <= delta {
                        let omega = 1.0 / r;
                        m += omega * r * r * vol;
                        bonds.push((xi, r, omega, vol));
                    }
                }
            }
        }
        (bonds, m)
    }

    #[test]
    fn uniform_pressure_virial_stress_recovers_biot_isotropic_stress() {
        let dx = 0.125;
        let (bonds, m) = cubic_lattice_family(dx);
        let biot_alpha = 0.85;
        let p = 2.4e6;

        let family: Vec<([f64; 3], [f64; 3], f64)> = bonds
            .iter()
            .map(|&(xi, r, omega, vol)| {
                let t_p = pressure_scalar_state(biot_alpha, p, m, omega, r);
                let f_ij = pair_force_density(t_p, t_p, xi, 1.0);
                (xi, f_ij, vol)
            })
            .collect();

        let sigma = virial_stress(&family);
        let expected_diag = -biot_alpha * p;
        let scale = expected_diag.abs();

        for (a, row) in sigma.iter().enumerate() {
            for (b, &val) in row.iter().enumerate() {
                if a == b {
                    let rel = (val - expected_diag).abs() / scale;
                    assert!(
                        rel < 0.02,
                        "sigma[{a}][{b}] = {val}, expected {expected_diag}, rel = {rel}",
                    );
                } else {
                    let rel = val.abs() / scale;
                    assert!(
                        rel < 1e-12,
                        "off-diagonal sigma[{a}][{b}] = {}, rel = {rel}",
                        sigma[a][b]
                    );
                }
            }
        }
    }

    #[test]
    fn uniform_pressure_gives_zero_net_pair_force_on_interior_point() {
        let dx = 0.125;
        let (bonds, m) = cubic_lattice_family(dx);
        let biot_alpha = 0.75;
        let p = 1.2e6;

        let mut net = [0.0f64; 3];
        let mut sum_mag = 0.0f64;
        for &(xi, r, omega, vol) in &bonds {
            let t_p = pressure_scalar_state(biot_alpha, p, m, omega, r);
            let f = pair_force_density(t_p, t_p, xi, vol);
            net[0] += f[0];
            net[1] += f[1];
            net[2] += f[2];
            sum_mag += (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        }

        let net_mag = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
        let rel = net_mag / sum_mag;
        assert!(
            rel < 1e-12,
            "net pair force magnitude = {net_mag}, sum_mag = {sum_mag}, rel = {rel}"
        );
    }

    #[test]
    fn response_is_linear_in_pressure_and_biot_alpha() {
        let dx = 0.125;
        let (bonds, m) = cubic_lattice_family(dx);
        let (xi0, r0, omega0, _vol0) = bonds[0];

        let alpha1 = 0.4;
        let alpha2 = 0.6;
        let p1 = 1.5e5;
        let p2 = 3.5e5;
        let c = 2.75;

        // Linearity of pressure_scalar_state in p
        let t_p1 = pressure_scalar_state(alpha1, p1, m, omega0, r0);
        let t_p2 = pressure_scalar_state(alpha1, p2, m, omega0, r0);
        let t_p_sum = pressure_scalar_state(alpha1, p1 + p2, m, omega0, r0);
        let t_p_scaled = pressure_scalar_state(alpha1, c * p1, m, omega0, r0);
        assert!((t_p_sum - (t_p1 + t_p2)).abs() / t_p_sum.abs() < 1e-12);
        assert!((t_p_scaled - c * t_p1).abs() / t_p_scaled.abs() < 1e-12);

        // Linearity of pressure_scalar_state in biot_alpha
        let t_a1 = pressure_scalar_state(alpha1, p1, m, omega0, r0);
        let t_a2 = pressure_scalar_state(alpha2, p1, m, omega0, r0);
        let t_a_sum = pressure_scalar_state(alpha1 + alpha2, p1, m, omega0, r0);
        let t_a_scaled = pressure_scalar_state(c * alpha1, p1, m, omega0, r0);
        assert!((t_a_sum - (t_a1 + t_a2)).abs() / t_a_sum.abs() < 1e-12);
        assert!((t_a_scaled - c * t_a1).abs() / t_a_scaled.abs() < 1e-12);

        // Linearity of virial_stress in p and biot_alpha
        let stress_for = |alpha: f64, p: f64| {
            let fam: Vec<([f64; 3], [f64; 3], f64)> = bonds
                .iter()
                .map(|&(xi, r, omega, vol)| {
                    let t = pressure_scalar_state(alpha, p, m, omega, r);
                    (xi, pair_force_density(t, t, xi, 1.0), vol)
                })
                .collect();
            virial_stress(&fam)
        };

        let s_base = stress_for(alpha1, p1);
        let s_scaled_p = stress_for(alpha1, c * p1);
        let s_scaled_a = stress_for(c * alpha1, p1);
        for k in 0..3 {
            let ref_val = (c * s_base[k][k]).abs();
            assert!((s_scaled_p[k][k] - c * s_base[k][k]).abs() / ref_val < 1e-12);
            assert!((s_scaled_a[k][k] - c * s_base[k][k]).abs() / ref_val < 1e-12);
        }

        // Zero-length bond and non-positive weighted volume guards
        assert_eq!(pressure_scalar_state(alpha1, p1, 0.0, omega0, r0), 0.0);
        assert_eq!(pair_force_density(t_p1, t_p1, [0.0; 3], 1.0), [0.0; 3]);
        let _ = xi0;
    }
}
