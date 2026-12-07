//! 3-D orthotropic bond-based peridynamic heat conduction.
//!
//! Extends the isotropic `1 / |xi|` bond-based thermal diffusion kernel in
//! [`crate::kernel`] to three-dimensional orthotropic media with positive
//! principal thermal conductivities `k = [k_x, k_y, k_z]` aligned with the
//! Cartesian coordinate axes `(x, y, z)`.
//!
//! # Directional micro-conductivity
//!
//! For a bond vector `xi = x_j - x_i` with unit direction `n = xi / |xi|` and
//! horizon `delta > 0`, the strictly positive ellipsoidal directional
//! micro-conductivity is
//!
//! ```text
//! kappa(n; k, delta) = (6 / (pi * delta^4 * sqrt(k_x * k_y * k_z)))
//!                    * (n_x^2 / k_x + n_y^2 / k_y + n_z^2 / k_z)^(-5/2)
//! ```
//!
//! Integrating `kappa(n) * (xi_a^2 / |xi|)` over the spherical 3-D horizon
//! `H_delta = { |xi| <= delta }` yields `2 * k_a` for every axis `a in {0, 1, 2}`
//! and zero for all cross-derivatives `xi_a * xi_b` (`a != b`), reproducing the
//! classical orthotropic conduction operator
//!
//! ```text
//! div(K grad T) = k_x * d^2T/dx^2 + k_y * d^2T/dy^2 + k_z * d^2T/dz^2
//! ```
//!
//! for arbitrary positive anisotropy ratios without ever producing negative
//! bond micro-conductivities. In the isotropic limit `k_x = k_y = k_z = k`,
//! `kappa(n)` reduces identically to [`crate::kernel::micro_conductivity`]
//! (`6 * k / (pi * delta^4)`).
//!
//! # Pairwise symmetry and surface correction
//!
//! For spatially varying orthotropic conductivities `k_i` and `k_j`, the
//! pairwise bond micro-conductivity uses the harmonic mean of the endpoint
//! directional values ([`ortho_pair_micro_conductivity`]), preserving exact
//! pairwise flux antisymmetry (`V_i q_ij = -V_j q_ji`) and discrete thermal
//! energy conservation. Axis-wise surface correction
//! ([`ortho_correction_factors`]) evaluates the quadratic probes `T(x) = x_a^2`
//! with the directional kernel and pairs endpoint factors symmetrically via
//! [`crate::boundary::bond_correction`].
//!
//! Primary sources: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
//! thermal diffusion", *J. Comput. Phys.* 265, 71-96,
//! doi:10.1016/j.jcp.2014.01.027; Bobaru, F. & Duangpanya, M. (2010), "The
//! peridynamic formulation for transient heat conduction", *Int. J. Heat Mass
//! Transf.* 53(19-20), 4047-4059, doi:10.1016/j.ijheatmasstransfer.2010.05.024;
//! Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and Its Applications*,
//! Springer, Ch. 5-6, doi:10.1007/978-1-4614-8465-3; Patankar, S. V. (1980),
//! *Numerical Heat Transfer and Fluid Flow*, Hemisphere/McGraw-Hill,
//! Section 4.2-3 (harmonic mean).

use std::f64::consts::PI;

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

use crate::boundary::bond_correction;
use crate::kernel::{harmonic_conductivity, pair_rate};

/// Principal 3-D orthotropic thermal conductivities `[k_x, k_y, k_z]` [W/(m*K)]
/// aligned with the Cartesian coordinate axes `(x, y, z)`.
///
/// Deserializes from TOML either as a 3-element array (`conductivity_ortho = [4.0, 2.0, 1.0]`)
/// or as a table (`[peri_thermal.conductivity_ortho]` with `kx`, `ky`, `kz` fields).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthotropicConductivity {
    /// Principal thermal conductivity along the x-axis `k_x > 0` [W/(m*K)].
    pub kx: f64,
    /// Principal thermal conductivity along the y-axis `k_y > 0` [W/(m*K)].
    pub ky: f64,
    /// Principal thermal conductivity along the z-axis `k_z > 0` [W/(m*K)].
    pub kz: f64,
}

impl OrthotropicConductivity {
    /// Constructs a validated [`OrthotropicConductivity`] with strictly
    /// positive, finite principal conductivities.
    ///
    /// # Panics
    ///
    /// Panics if any component is `<= 0.0` or not finite.
    pub fn new(kx: f64, ky: f64, kz: f64) -> Self {
        let val = Self { kx, ky, kz };
        val.validate();
        val
    }

    /// Constructs a validated [`OrthotropicConductivity`] from `[kx, ky, kz]`.
    ///
    /// # Panics
    ///
    /// Panics if any component is `<= 0.0` or not finite.
    pub fn from_array(k: [f64; 3]) -> Self {
        Self::new(k[0], k[1], k[2])
    }

    /// Returns the principal conductivities as `[kx, ky, kz]`.
    #[inline]
    pub const fn as_array(self) -> [f64; 3] {
        [self.kx, self.ky, self.kz]
    }

    /// Returns the arithmetic mean `(kx + ky + kz) / 3`.
    #[inline]
    pub fn mean(self) -> f64 {
        (self.kx + self.ky + self.kz) / 3.0
    }

    /// Validates that all three principal conductivities are strictly positive
    /// and finite.
    ///
    /// # Panics
    ///
    /// Panics if any component is `<= 0.0` or not finite.
    pub fn validate(self) {
        validate_ortho_k([self.kx, self.ky, self.kz]);
    }
}

impl<'de> Deserialize<'de> for OrthotropicConductivity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrthoVisitor;

        impl<'de> Visitor<'de> for OrthoVisitor {
            type Value = OrthotropicConductivity;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a 3-element array [kx, ky, kz] or table { kx, ky, kz }")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let kx: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let ky: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let kz: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(4, &self));
                }
                if !(kx > 0.0 && kx.is_finite() && ky > 0.0 && ky.is_finite() && kz > 0.0 && kz.is_finite()) {
                    return Err(de::Error::custom(format!(
                        "orthotropic conductivities must be strictly positive and finite, got [{kx}, {ky}, {kz}]"
                    )));
                }
                Ok(OrthotropicConductivity { kx, ky, kz })
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut kx = None;
                let mut ky = None;
                let mut kz = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "kx" => {
                            if kx.is_some() {
                                return Err(de::Error::duplicate_field("kx"));
                            }
                            kx = Some(map.next_value::<f64>()?);
                        }
                        "ky" => {
                            if ky.is_some() {
                                return Err(de::Error::duplicate_field("ky"));
                            }
                            ky = Some(map.next_value::<f64>()?);
                        }
                        "kz" => {
                            if kz.is_some() {
                                return Err(de::Error::duplicate_field("kz"));
                            }
                            kz = Some(map.next_value::<f64>()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(other, &["kx", "ky", "kz"]));
                        }
                    }
                }
                let kx = kx.ok_or_else(|| de::Error::missing_field("kx"))?;
                let ky = ky.ok_or_else(|| de::Error::missing_field("ky"))?;
                let kz = kz.ok_or_else(|| de::Error::missing_field("kz"))?;
                if !(kx > 0.0 && kx.is_finite() && ky > 0.0 && ky.is_finite() && kz > 0.0 && kz.is_finite()) {
                    return Err(de::Error::custom(format!(
                        "orthotropic conductivities must be strictly positive and finite, got [{kx}, {ky}, {kz}]"
                    )));
                }
                Ok(OrthotropicConductivity { kx, ky, kz })
            }
        }

        deserializer.deserialize_any(OrthoVisitor)
    }
}

/// Validates that all three orthotropic principal conductivities are strictly
/// positive and finite.
#[inline]
pub(crate) fn validate_ortho_k(k: [f64; 3]) {
    for (axis, &ka) in k.iter().enumerate() {
        assert!(
            ka > 0.0 && ka.is_finite(),
            "orthotropic conductivity k[{axis}] must be strictly positive and finite, got {ka}"
        );
    }
}

/// Computes the 3-D orthotropic directional bond micro-conductivity
/// `kappa(xi; k, delta)` for bond vector `xi` and principal conductivities
/// `k = [k_x, k_y, k_z]`.
///
/// Formula (with unit bond direction `n = xi / |xi|`):
///
/// ```text
/// kappa(n; k, delta) = (6 / (pi * delta^4 * sqrt(k_x * k_y * k_z)))
///                    * (n_x^2 / k_x + n_y^2 / k_y + n_z^2 / k_z)^(-5/2)
/// ```
///
/// Properties:
/// - Strictly positive for all `k_a > 0` and any non-zero `xi`.
/// - Even in bond direction: `kappa(-xi) = kappa(xi)`.
/// - Homogeneous of degree 1 in `k`: `kappa(s * k, delta, xi) = s * kappa(k, delta, xi)`.
/// - Reduces identically to `6 * k0 / (pi * delta^4)` when `k = [k0, k0, k0]`.
/// - Continuous spherical horizon integral of `kappa(xi) * xi_a^2 / |xi|` equals
///   `2 * k_a` for every axis `a in {0, 1, 2}` and zero for all cross terms.
///
/// # Panics
///
/// Panics if `delta <= 0.0`, `!delta.is_finite()`, any `k[a] <= 0.0` or
/// non-finite, or `xi` has zero or non-finite norm.
#[inline]
pub fn ortho_micro_conductivity(k: [f64; 3], delta: f64, xi: [f64; 3]) -> f64 {
    assert!(
        delta > 0.0 && delta.is_finite(),
        "horizon delta must be positive and finite, got {delta}"
    );
    validate_ortho_k(k);

    let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
    assert!(
        norm_sq > 0.0 && norm_sq.is_finite(),
        "bond vector xi must have positive finite norm, got {xi:?}"
    );

    // Normalize k by k_scale = max(kx, ky, kz) to prevent intermediate
    // overflow/underflow while preserving exact degree-1 homogeneity in k.
    let k_scale = k[0].max(k[1]).max(k[2]);
    let rx = k[0] / k_scale;
    let ry = k[1] / k_scale;
    let rz = k[2] / k_scale;

    let inv_norm_sq = 1.0 / norm_sq;
    let nx2 = xi[0] * xi[0] * inv_norm_sq;
    let ny2 = xi[1] * xi[1] * inv_norm_sq;
    let nz2 = xi[2] * xi[2] * inv_norm_sq;

    let q = nx2 / rx + ny2 / ry + nz2 / rz;
    let q_inv = 1.0 / q;
    let q_inv_5_2 = q_inv * q_inv * q_inv.sqrt();
    let det_r_sqrt = (rx * ry * rz).sqrt();

    let d2 = delta * delta;
    let pref = (6.0 * k_scale) / (PI * d2 * d2 * det_r_sqrt);
    pref * q_inv_5_2
}

/// Computes the symmetric pairwise 3-D orthotropic bond micro-conductivity
/// between points `i` and `j` via the harmonic mean of their directional
/// micro-conductivities.
///
/// Formula:
///
/// ```text
/// kappa_ij = harmonic_conductivity(
///     ortho_micro_conductivity(k_i, delta, xi),
///     ortho_micro_conductivity(k_j, delta, xi),
/// )
/// ```
///
/// Symmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`, preserving exact
/// pairwise heat-flux antisymmetry and discrete thermal energy conservation.
#[inline]
pub fn ortho_pair_micro_conductivity(
    k_i: [f64; 3],
    k_j: [f64; 3],
    delta: f64,
    xi: [f64; 3],
) -> f64 {
    let kappa_i = ortho_micro_conductivity(k_i, delta, xi);
    let kappa_j = ortho_micro_conductivity(k_j, delta, xi);
    harmonic_conductivity(kappa_i, kappa_j)
}

/// Computes axis-wise orthotropic surface correction factors `[f_x, f_y, f_z]`
/// for a point's reference family.
///
/// Each entry in `family` is `(xi, vol_j)`, where `xi = x_j - x_i` is the bond
/// vector and `vol_j` is the neighbor volume.
///
/// For each axis `a in {0, 1, 2}`, the quadratic test field `T(x) = x_a^2` has
/// classical orthotropic conduction rate `div(K grad T) = 2 * k[a]`. The
/// discrete nonlocal rate at `x = 0` is:
///
/// ```text
/// rate[a] = sum_{(xi, vol_j) in family, |xi| > 0}
///     ortho_micro_conductivity(k, delta, xi) * (xi[a]^2 / |xi|) * vol_j
/// ```
///
/// The returned factor is `f[a] = (2.0 * k[a]) / rate[a]`, or `1.0` if
/// `rate[a] == 0.0`. Because `ortho_micro_conductivity` is homogeneous of degree
/// 1 in `k`, the factors depend only on the conductivity ratios `k_x : k_y : k_z`
/// and the family geometry, and reduce identically to
/// [`crate::boundary::correction_factors`] in the isotropic limit `k_x = k_y = k_z`.
///
/// # Panics
///
/// Panics if `delta <= 0.0`, `!delta.is_finite()`, or any `k[a] <= 0.0` or
/// non-finite.
pub fn ortho_correction_factors(
    k: [f64; 3],
    delta: f64,
    family: &[([f64; 3], f64)],
) -> [f64; 3] {
    assert!(
        delta > 0.0 && delta.is_finite(),
        "horizon delta must be positive and finite, got {delta}"
    );
    validate_ortho_k(k);

    let mut rates = [0.0_f64; 3];
    for &(xi, vol) in family {
        let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
        if norm_sq == 0.0 {
            continue;
        }
        let dist = norm_sq.sqrt();
        let kappa = ortho_micro_conductivity(k, delta, xi);
        let coeff = kappa * vol / dist;
        for a in 0..3 {
            rates[a] += coeff * xi[a] * xi[a];
        }
    }

    let mut factors = [1.0_f64; 3];
    for a in 0..3 {
        if rates[a] != 0.0 {
            factors[a] = (2.0 * k[a]) / rates[a];
        }
    }
    factors
}

/// Evaluates the pairwise 3-D orthotropic heat flow density `[W/m^6]` between
/// points `i` and `j`.
///
/// Formula:
///
/// ```text
/// f_h(i, j) = kappa_eff * (t_j - t_i) / |xi|
/// ```
///
/// where `kappa_eff = ortho_pair_micro_conductivity(k_i, k_j, delta, xi)`
/// multiplied by [`bond_correction`]`(f_i, f_j, xi)` when `surface_correction`
/// is `true`. Antisymmetric under `(i, j) <-> (j, i)` and `xi <-> -xi`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn ortho_bond_heat_rate(
    t_i: f64,
    t_j: f64,
    k_i: [f64; 3],
    k_j: [f64; 3],
    f_i: [f64; 3],
    f_j: [f64; 3],
    delta: f64,
    xi: [f64; 3],
    surface_correction: bool,
) -> f64 {
    let xi_len = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
    let mut kappa_eff = ortho_pair_micro_conductivity(k_i, k_j, delta, xi);
    if surface_correction {
        kappa_eff *= bond_correction(f_i, f_j, xi);
    }
    pair_rate(kappa_eff, t_i, t_j, xi_len)
}

/// Neighbor bond data for standalone evaluation of [`ortho_heat_rate_density`]
/// and [`ortho_stable_dt`].
#[derive(Clone, Copy, Debug)]
pub struct OrthoNeighbor {
    /// Neighbor temperature `T_j` \[K\].
    pub t_j: f64,
    /// Neighbor principal orthotropic conductivities `[k_x, k_y, k_z]` [W/(m*K)].
    pub k_j: [f64; 3],
    /// Neighbor axis-wise surface correction factors `[f_x, f_y, f_z]`.
    pub f_j: [f64; 3],
    /// Bond vector `xi = x_j - x_i` \[m\].
    pub xi: [f64; 3],
    /// Neighbor volume `V_j` \[m^3\].
    pub vol_j: f64,
}

/// Evaluates the 3-D orthotropic volumetric heat rate density `[W/m^3]` at
/// point `i` by summing pairwise orthotropic bond heat exchanges over `family`.
pub fn ortho_heat_rate_density(
    t_i: f64,
    k_i: [f64; 3],
    f_i: [f64; 3],
    delta: f64,
    surface_correction: bool,
    family: &[OrthoNeighbor],
) -> f64 {
    let mut sum = 0.0_f64;
    for nb in family {
        sum += ortho_bond_heat_rate(
            t_i,
            nb.t_j,
            k_i,
            nb.k_j,
            f_i,
            nb.f_j,
            delta,
            nb.xi,
            surface_correction,
        ) * nb.vol_j;
    }
    sum
}

/// Computes the explicit forward-Euler stable time-step bound `[s]` at a point
/// for 3-D orthotropic heat conduction.
///
/// Formula:
///
/// ```text
/// dt_max = rho_c / sum_j (kappa_eff(i, j) * vol_j / |xi_ij|)
/// ```
///
/// Returns `f64::INFINITY` if `family` is empty.
///
/// # Panics
///
/// Panics if `rho_c <= 0.0`, `!rho_c.is_finite()`, or any neighbor volume is
/// negative or non-finite.
pub fn ortho_stable_dt(
    rho_c: f64,
    k_i: [f64; 3],
    f_i: [f64; 3],
    delta: f64,
    surface_correction: bool,
    family: &[OrthoNeighbor],
) -> f64 {
    assert!(
        rho_c > 0.0 && rho_c.is_finite(),
        "volumetric heat capacity rho_c must be positive and finite, got {rho_c}"
    );
    let mut denom = 0.0_f64;
    for nb in family {
        assert!(
            nb.vol_j >= 0.0 && nb.vol_j.is_finite(),
            "neighbor volume must be non-negative and finite, got {}",
            nb.vol_j
        );
        let xi_len = (nb.xi[0] * nb.xi[0] + nb.xi[1] * nb.xi[1] + nb.xi[2] * nb.xi[2]).sqrt();
        let mut kappa_eff = ortho_pair_micro_conductivity(k_i, nb.k_j, delta, nb.xi);
        if surface_correction {
            kappa_eff *= bond_correction(f_i, nb.f_j, nb.xi);
        }
        denom += kappa_eff * nb.vol_j / xi_len;
    }
    if denom == 0.0 {
        f64::INFINITY
    } else {
        rho_c / denom
    }
}

/// Probes the discrete realized principal conductivities `[k_x_eff, k_y_eff, k_z_eff]`
/// of a uniform orthotropic family by evaluating the quadratic fields `T(x) = x_a^2`
/// (`a = 0, 1, 2`) and dividing each resulting heat rate by `2`.
pub fn ortho_effective_conductivity(
    k: [f64; 3],
    delta: f64,
    f_i: [f64; 3],
    surface_correction: bool,
    family: &[([f64; 3], f64)],
) -> [f64; 3] {
    let mut rates = [0.0_f64; 3];
    for &(xi, vol) in family {
        let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
        if norm_sq == 0.0 {
            continue;
        }
        let dist = norm_sq.sqrt();
        let mut kappa = ortho_micro_conductivity(k, delta, xi);
        if surface_correction {
            kappa *= bond_correction(f_i, f_i, xi);
        }
        let coeff = kappa * vol / dist;
        for a in 0..3 {
            rates[a] += coeff * xi[a] * xi[a];
        }
    }
    [0.5 * rates[0], 0.5 * rates[1], 0.5 * rates[2]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::correction_factors;
    use crate::kernel::{micro_conductivity, Dim};

    fn cubic_family_geom(dx: f64, m: i32) -> Vec<([f64; 3], f64)> {
        let delta = (m as f64) * dx;
        let vol = dx * dx * dx;
        let mut family = Vec::new();
        for ix in -m..=m {
            for iy in -m..=m {
                for iz in -m..=m {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                    if r <= delta + 1e-12 * dx {
                        family.push((xi, vol));
                    }
                }
            }
        }
        family
    }

    #[test]
    fn isotropic_limit_matches_kernel_micro_conductivity_and_correction() {
        let k0 = 3.7;
        let delta = 0.04;
        let expected_kappa = micro_conductivity(k0, delta, Dim::Three);

        let dirs = [
            [1.0, 0.0, 0.0],
            [0.0, -2.5, 0.0],
            [0.0, 0.0, 0.3],
            [1.0, 2.0, -3.0],
            [-0.4, 0.7, 0.9],
        ];
        for xi in dirs {
            let kap = ortho_micro_conductivity([k0, k0, k0], delta, xi);
            assert!(
                (kap - expected_kappa).abs() / expected_kappa < 1e-14,
                "isotropic ortho kappa {kap} != {expected_kappa} for xi={xi:?}"
            );
        }

        let family = cubic_family_geom(0.01, 3);
        let f_iso = correction_factors(k0, expected_kappa, &family);
        let f_ortho = ortho_correction_factors([k0, k0, k0], delta, &family);
        for a in 0..3 {
            assert!(
                (f_ortho[a] - f_iso[a]).abs() < 1e-14,
                "axis {a}: ortho={:?} vs iso={:?}",
                f_ortho,
                f_iso
            );
        }
    }

    #[test]
    fn ortho_micro_conductivity_symmetry_positivity_and_homogeneity() {
        let k = [12.0, 3.5, 0.8];
        let delta = 0.05;
        let xi = [0.02, -0.015, 0.03];
        let neg_xi = [-xi[0], -xi[1], -xi[2]];

        let kap = ortho_micro_conductivity(k, delta, xi);
        let kap_neg = ortho_micro_conductivity(k, delta, neg_xi);
        assert!(kap > 0.0 && kap.is_finite());
        assert!((kap - kap_neg).abs() / kap < 1e-15);

        // Degree-1 homogeneity in k.
        let s = 4.25;
        let kap_scaled = ortho_micro_conductivity([s * k[0], s * k[1], s * k[2]], delta, xi);
        assert!((kap_scaled - s * kap).abs() / (s * kap) < 1e-14);

        // Pairwise harmonic symmetry.
        let k2 = [2.0, 9.0, 1.5];
        let p_ij = ortho_pair_micro_conductivity(k, k2, delta, xi);
        let p_ji = ortho_pair_micro_conductivity(k2, k, delta, neg_xi);
        assert!((p_ij - p_ji).abs() / p_ij < 1e-15);
    }

    #[test]
    fn quadratic_and_cross_derivative_field_matches_classical_orthotropic_operator() {
        // For T(x, y, z) = c_x x^2 + c_y y^2 + c_z z^2 + c_xy x y + c_xz x z + c_yz y z,
        // the exact classical orthotropic operator div(K grad T) = 2*(k_x*c_x + k_y*c_y + k_z*c_z),
        // with zero contribution from all mixed cross terms.
        let dx = 0.01;
        let m = 20;
        let delta = (m as f64) * dx;
        let geom = cubic_family_geom(dx, m);
        let x0 = [0.25, -0.4, 0.15];
        let (cx, cy, cz) = (1.7, -0.9, 2.3);
        let (cxy, cxz, cyz) = (5.0, -3.5, 4.2);
        let field = |x: f64, y: f64, z: f64| {
            cx * x * x + cy * y * y + cz * z * z + cxy * x * y + cxz * x * z + cyz * y * z
        };
        let t_i = field(x0[0], x0[1], x0[2]);

        for k in [[4.0, 2.0, 1.0], [8.0, 8.0, 1.0], [10.0, 1.0, 1.0]] {
            let expected = 2.0 * (k[0] * cx + k[1] * cy + k[2] * cz);
            let family: Vec<OrthoNeighbor> = geom
                .iter()
                .map(|&(xi, vol_j)| OrthoNeighbor {
                    t_j: field(x0[0] + xi[0], x0[1] + xi[1], x0[2] + xi[2]),
                    k_j: k,
                    f_j: [1.0; 3],
                    xi,
                    vol_j,
                })
                .collect();
            let rate = ortho_heat_rate_density(t_i, k, [1.0; 3], delta, false, &family);
            let rel_err = (rate - expected).abs() / expected.abs();
            assert!(
                rel_err < 0.04,
                "k={k:?}: rate={rate}, expected={expected}, rel_err={rel_err:.4}"
            );

            // Pure cross-term field T = x*y + x*z + y*z must give zero heat rate.
            let cross_field = |x: f64, y: f64, z: f64| x * y + x * z + y * z;
            let t_cross_i = cross_field(x0[0], x0[1], x0[2]);
            let cross_family: Vec<OrthoNeighbor> = geom
                .iter()
                .map(|&(xi, vol_j)| OrthoNeighbor {
                    t_j: cross_field(x0[0] + xi[0], x0[1] + xi[1], x0[2] + xi[2]),
                    k_j: k,
                    f_j: [1.0; 3],
                    xi,
                    vol_j,
                })
                .collect();
            let cross_rate =
                ortho_heat_rate_density(t_cross_i, k, [1.0; 3], delta, false, &cross_family);
            assert!(
                cross_rate.abs() < 1e-11,
                "k={k:?}: cross-derivative rate should vanish, got {cross_rate:.3e}"
            );
        }
    }

    #[test]
    fn half_space_ortho_surface_correction_compensates_truncated_axis() {
        let dx = 0.01;
        let m = 4;
        let delta = (m as f64) * dx;
        let full = cubic_family_geom(dx, m);
        let k = [4.0, 2.0, 1.0];

        let f_full = ortho_correction_factors(k, delta, &full);
        let half_x: Vec<([f64; 3], f64)> = full
            .iter()
            .copied()
            .filter(|&(xi, _)| xi[0] >= 0.0)
            .collect();
        let f_half_x = ortho_correction_factors(k, delta, &half_x);

        // Truncating the x < 0 half-space removes half of the x-axis moment,
        // so f_half_x[0] / f_full[0] is exactly 2.0.
        let ratio_x = f_half_x[0] / f_full[0];
        assert!(
            (ratio_x - 2.0).abs() < 1e-12,
            "expected x half-space correction ratio 2.0, got {ratio_x}"
        );
        // Scale invariance: scaling k by 7.5 leaves correction factors unchanged.
        let f_scaled = ortho_correction_factors([7.5 * k[0], 7.5 * k[1], 7.5 * k[2]], delta, &half_x);
        for a in 0..3 {
            assert!((f_scaled[a] - f_half_x[a]).abs() < 1e-14);
        }

        // Realized effective conductivity with surface correction matches k closely.
        let keff = ortho_effective_conductivity(k, delta, f_full, true, &full);
        for a in 0..3 {
            let rel = (keff[a] - k[a]).abs() / k[a];
            assert!(
                rel < 0.02,
                "axis {a}: keff={} vs k={} (rel={rel:.4})",
                keff[a],
                k[a]
            );
        }
    }

    #[test]
    fn pairwise_antisymmetry_conserves_total_power_for_heterogeneous_ortho() {
        let delta = 1.5;
        let coords: [[f64; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [0.4, 0.2, -0.1],
            [-0.3, 0.5, 0.2],
            [0.6, -0.4, 0.3],
            [-0.5, -0.3, -0.4],
            [0.1, 0.1, 0.8],
        ];
        let vols = [0.12, 0.08, 0.15, 0.10, 0.20, 0.09];
        let temps = [300.0, 325.0, 285.0, 355.0, 270.0, 310.0];
        let ks = [
            [4.0, 2.0, 1.0],
            [8.0, 3.0, 1.5],
            [2.5, 6.0, 0.9],
            [5.0, 5.0, 1.2],
            [3.0, 1.5, 4.5],
            [6.0, 2.0, 2.0],
        ];
        let fs = [
            [1.1, 1.2, 1.0],
            [1.5, 1.0, 1.3],
            [1.2, 1.4, 1.1],
            [1.0, 1.1, 1.6],
            [1.3, 1.2, 1.2],
            [1.4, 1.1, 1.5],
        ];

        let n = coords.len();
        let mut total_power = 0.0;
        let mut power_scale = 0.0;
        for i in 0..n {
            let mut family = Vec::new();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let xi = [
                    coords[j][0] - coords[i][0],
                    coords[j][1] - coords[i][1],
                    coords[j][2] - coords[i][2],
                ];
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                if r <= delta {
                    family.push(OrthoNeighbor {
                        t_j: temps[j],
                        k_j: ks[j],
                        f_j: fs[j],
                        xi,
                        vol_j: vols[j],
                    });
                }
            }
            let rate_i = ortho_heat_rate_density(temps[i], ks[i], fs[i], delta, true, &family);
            let power_i = rate_i * vols[i];
            total_power += power_i;
            power_scale += power_i.abs();
        }
        assert!(power_scale > 0.0);
        assert!(
            total_power.abs() / power_scale < 1e-13,
            "total power not conserved: total={total_power:.3e}, scale={power_scale:.3e}"
        );
    }

    #[test]
    fn orthotropic_conductivity_deserializes_from_array_and_table() {
        #[derive(Deserialize)]
        struct Wrapper {
            conductivity_ortho: OrthotropicConductivity,
        }
        let from_arr: Wrapper =
            toml::from_str("conductivity_ortho = [5.0, 2.5, 1.0]").expect("array form");
        assert_eq!(
            from_arr.conductivity_ortho,
            OrthotropicConductivity::new(5.0, 2.5, 1.0)
        );

        let from_tbl: Wrapper = toml::from_str(
            "[conductivity_ortho]\nkx = 5.0\nky = 2.5\nkz = 1.0\n",
        )
        .expect("table form");
        assert_eq!(
            from_tbl.conductivity_ortho,
            OrthotropicConductivity::new(5.0, 2.5, 1.0)
        );

        // Non-positive values must fail deserialization cleanly.
        assert!(toml::from_str::<Wrapper>("conductivity_ortho = [5.0, 0.0, 1.0]").is_err());
        assert!(toml::from_str::<Wrapper>("conductivity_ortho = [5.0, -1.0, 1.0]").is_err());
    }
}
