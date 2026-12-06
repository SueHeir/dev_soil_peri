//! Volumetric boundary conditions and surface correction for nonlocal heat conduction.

use serde::Deserialize;

/// Side of a coordinate axis on which a planar boundary face lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Low-coordinate side of the domain (fictitious layer lies at `x[axis] <= face`).
    Low,
    /// High-coordinate side of the domain (fictitious layer lies at `x[axis] >= face`).
    High,
}

/// Volumetric boundary layer prescribing a fixed scalar value in a fictitious region
/// outside a planar domain face.
///
/// Convention: the fictitious layer lies outside the body, extending a thickness
/// `depth` (typically equal to the peridynamic horizon) beyond `face` along
/// coordinate axis `axis` (`0` = x, `1` = y, `2` = z):
/// - [`Side::Low`]: `face - depth <= x[axis] <= face`
/// - [`Side::High`]: `face <= x[axis] <= face + depth`
///
/// Primary sources: Macek, R. W. & Silling, S. A. (2007), "Peridynamics via
/// finite element analysis", *Finite Elem. Anal. Des.* 43(15), 1169-1178,
/// doi:10.1016/j.finel.2007.08.012; Bobaru, F. & Duangpanya, M. (2010), "The
/// peridynamic formulation for transient heat conduction", *Int. J. Heat Mass
/// Transf.* 53(19-20), 4047-4059, doi:10.1016/j.ijheatmasstransfer.2010.05.024;
/// Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and Its Applications*,
/// Springer, Ch. 6, doi:10.1007/978-1-4614-8465-3; Oterkus, S., Madenci, E. &
/// Agwai, A. (2014), "Peridynamic thermal diffusion", *J. Comput. Phys.* 265,
/// 71-96,
/// doi:10.1016/j.jcp.2014.01.027.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FixedLayer {
    /// Coordinate axis index (`0`, `1`, or `2`).
    pub axis: usize,
    /// Side of the domain on which the boundary face lies.
    pub side: Side,
    /// Coordinate of the boundary face along `axis`.
    pub face: f64,
    /// Thickness of the fictitious layer outside `face` (typically equal to the horizon).
    pub depth: f64,
    /// Prescribed scalar value imposed on points inside the layer.
    pub value: f64,
}

impl FixedLayer {
    /// Returns `true` if point `x` lies within the fictitious boundary layer.
    ///
    /// Membership criterion:
    /// - [`Side::Low`]: `self.face - self.depth <= x[self.axis] && x[self.axis] <= self.face`
    /// - [`Side::High`]: `self.face <= x[self.axis] && x[self.axis] <= self.face + self.depth`
    ///
    /// Returns `false` if `self.axis >= 3` or `self.depth < 0.0`.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        if self.axis >= 3 || self.depth < 0.0 {
            return false;
        }
        let coord = x[self.axis];
        match self.side {
            Side::Low => coord >= self.face - self.depth && coord <= self.face,
            Side::High => coord >= self.face && coord <= self.face + self.depth,
        }
    }

    /// Assigns `self.value` to `t[i]` for every point `xs[i]` contained in the layer.
    ///
    /// Formula: for each index `i`, if `self.contains(xs[i])`, then `t[i] = self.value`.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() != t.len()`.
    pub fn apply(&self, xs: &[[f64; 3]], t: &mut [f64]) {
        assert_eq!(
            xs.len(),
            t.len(),
            "position and field slices must have equal length"
        );
        for (x, val) in xs.iter().zip(t.iter_mut()) {
            if self.contains(*x) {
                *val = self.value;
            }
        }
    }
}

/// Volumetric boundary layer prescribing an inward surface heat flux `flux`
/// [W/m^2] over an interior boundary region adjacent to a planar domain face.
///
/// Convention: the flux layer lies *inside* the body, extending a thickness
/// `depth` (typically one grid spacing `dx` or one horizon `delta`) inward from
/// `face` along coordinate axis `axis` (`0` = x, `1` = y, `2` = z):
/// - [`Side::Low`]: `face <= x[axis] <= face + depth`
/// - [`Side::High`]: `face - depth <= x[axis] <= face`
///
/// A positive `flux` injects thermal energy into the body via the equivalent
/// volumetric heat generation `q_vol = flux / depth` [W/m^3]; a negative `flux`
/// extracts heat. When the layer spans an integer number of uniform grid planes
/// with `depth = n_planes * dx`, total injected power `sum_{i in layer} q_vol * V_i`
/// equals `flux * A` exactly.
///
/// Primary source: Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic
/// thermal diffusion", *J. Comput. Phys.* 265, 71–96,
/// doi:10.1016/j.jcp.2014.01.027 (§3.2, volumetric heat-flux boundary layer).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FluxLayer {
    /// Coordinate axis index (`0`, `1`, or `2`).
    pub axis: usize,
    /// Side of the domain on which the boundary face lies.
    pub side: Side,
    /// Coordinate of the boundary face along `axis`.
    pub face: f64,
    /// Thickness of the interior volumetric flux layer (> 0).
    pub depth: f64,
    /// Prescribed inward surface heat flux `q_s` [W/m^2] (positive = heating).
    pub flux: f64,
}

impl FluxLayer {
    /// Returns `true` if point `x` lies within the interior flux boundary layer.
    ///
    /// Membership criterion:
    /// - [`Side::Low`]: `self.face <= x[self.axis] && x[self.axis] <= self.face + self.depth`
    /// - [`Side::High`]: `self.face - self.depth <= x[self.axis] && x[self.axis] <= self.face`
    ///
    /// Returns `false` if `self.axis >= 3` or `self.depth <= 0.0`.
    pub fn contains(&self, x: [f64; 3]) -> bool {
        if self.axis >= 3 || self.depth <= 0.0 {
            return false;
        }
        let coord = x[self.axis];
        match self.side {
            Side::Low => coord >= self.face && coord <= self.face + self.depth,
            Side::High => coord >= self.face - self.depth && coord <= self.face,
        }
    }

    /// Returns the equivalent volumetric heat source `flux / depth` [W/m^3].
    ///
    /// # Panics
    ///
    /// Panics if `self.depth <= 0.0` or `!self.depth.is_finite()` or `!self.flux.is_finite()`.
    pub fn volumetric_source(&self) -> f64 {
        assert!(
            self.depth > 0.0 && self.depth.is_finite(),
            "FluxLayer depth must be positive and finite, got {}",
            self.depth
        );
        assert!(
            self.flux.is_finite(),
            "FluxLayer flux must be finite, got {}",
            self.flux
        );
        self.flux / self.depth
    }

    /// Adds `self.volumetric_source()` to `q[i]` for every point `xs[i]` in the layer.
    ///
    /// # Panics
    ///
    /// Panics if `xs.len() != q.len()`.
    pub fn apply_source(&self, xs: &[[f64; 3]], q: &mut [f64]) {
        assert_eq!(
            xs.len(),
            q.len(),
            "position and heat-source slices must have equal length"
        );
        let q_vol = self.volumetric_source();
        for (x, val) in xs.iter().zip(q.iter_mut()) {
            if self.contains(*x) {
                *val += q_vol;
            }
        }
    }
}

/// Computes axis-wise surface correction factors for nonlocal heat conduction.
///
/// Each entry in `family` is `(xi, vol_j)`, where `xi` is the bond vector
/// `x_j - x_i` and `vol_j` is the volume associated with neighbor `j`.
///
/// For each axis `a in {0, 1, 2}`, the quadratic test field `T(x) = x_a^2` has
/// classical conduction rate `div(k grad T) = 2 * k`. At `x = 0`, the nonlocal
/// operator evaluates to:
///
/// `rate[a] = sum_{(xi, vol_j) in family, |xi| > 0} kappa * (xi[a]^2 / |xi|) * vol_j`
///
/// The returned factor for axis `a` is the classical-to-nonlocal ratio:
///
/// `f[a] = (2.0 * k) / rate[a]`, or `1.0` if `rate[a] == 0.0`.
///
/// Primary sources: Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and
/// Its Applications*, Springer, Ch. 5-6, doi:10.1007/978-1-4614-8465-3;
/// Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic thermal
/// diffusion", *J. Comput. Phys.* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Le, Q. V. & Bobaru, F. (2018), "Surface corrections for peridynamic models
/// in elasticity and fracture", *Comput. Mech.* 61(4), 499-518,
/// doi:10.1007/s00466-017-1469-1 (energy/flux-matching surface correction
/// framework adapted to quadratic thermal test fields).
pub fn correction_factors(k: f64, kappa: f64, family: &[([f64; 3], f64)]) -> [f64; 3] {
    let mut rates = [0.0_f64; 3];
    for &(xi, vol) in family {
        let dist = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
        if dist == 0.0 {
            continue;
        }
        let coeff = kappa * vol / dist;
        for a in 0..3 {
            rates[a] += coeff * xi[a] * xi[a];
        }
    }

    let classical = 2.0 * k;
    let mut factors = [1.0_f64; 3];
    for a in 0..3 {
        if rates[a] != 0.0 {
            factors[a] = classical / rates[a];
        }
    }
    factors
}

/// Combines endpoint surface correction factors into a scalar bond correction factor.
///
/// With unit bond direction `n = xi / |xi|`, the bond correction factor is:
///
/// `g = 0.5 * (sum_{a=0..3} n_a^2 * f_i[a] + sum_{a=0..3} n_a^2 * f_j[a])`
///
/// Returns `1.0` if `|xi| == 0.0`.
///
/// Primary sources: Madenci, E. & Oterkus, E. (2014), *Peridynamic Theory and
/// Its Applications*, Springer, Ch. 5-6, doi:10.1007/978-1-4614-8465-3;
/// Oterkus, S., Madenci, E. & Agwai, A. (2014), "Peridynamic thermal
/// diffusion", *J. Comput. Phys.* 265, 71-96, doi:10.1016/j.jcp.2014.01.027;
/// Le, Q. V. & Bobaru, F. (2018), "Surface corrections for peridynamic models
/// in elasticity and fracture", *Comput. Mech.* 61(4), 499-518,
/// doi:10.1007/s00466-017-1469-1. Note: this function uses the symmetric
/// quadratic-form directional average `sum_a n_a^2 f[a]`, which matches the
/// axis factors along coordinate directions, rather than the ellipsoid
/// interpolation `((n_a / f[a])^2)^{-1/2}` of Madenci & Oterkus (2014).
pub fn bond_correction(f_i: [f64; 3], f_j: [f64; 3], xi: [f64; 3]) -> f64 {
    let norm_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
    if norm_sq == 0.0 {
        return 1.0;
    }
    let mut g_i = 0.0;
    let mut g_j = 0.0;
    for a in 0..3 {
        let n_sq = (xi[a] * xi[a]) / norm_sq;
        g_i += n_sq * f_i[a];
        g_j += n_sq * f_j[a];
    }
    0.5 * (g_i + g_j)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic_lattice_family(dx: f64, radius_steps: i32) -> Vec<([f64; 3], f64)> {
        let vol = dx * dx * dx;
        let delta = (radius_steps as f64) * dx;
        let delta_sq = delta * delta + 1e-12;
        let mut family = Vec::new();
        for ix in -radius_steps..=radius_steps {
            for iy in -radius_steps..=radius_steps {
                for iz in -radius_steps..=radius_steps {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let xi = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    let r_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
                    if r_sq <= delta_sq {
                        family.push((xi, vol));
                    }
                }
            }
        }
        family
    }

    #[test]
    fn complete_family_factors_are_unity() {
        let family = cubic_lattice_family(0.25, 3);
        let k = 1.75;
        let sum_x: f64 = family
            .iter()
            .map(|&(xi, vol)| {
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                (xi[0] * xi[0] / r) * vol
            })
            .sum();
        let kappa = (2.0 * k) / sum_x;
        let factors = correction_factors(k, kappa, &family);
        for (a, &f) in factors.iter().enumerate() {
            assert!(
                (f - 1.0).abs() < 1e-12,
                "axis {a}: expected 1.0 within 1e-12, got {f}"
            );
        }
    }

    #[test]
    fn half_space_truncated_family_factors() {
        let full_family = cubic_lattice_family(0.5, 1);
        let k = 2.0;
        let sum_x: f64 = full_family
            .iter()
            .map(|&(xi, vol)| {
                let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
                (xi[0] * xi[0] / r) * vol
            })
            .sum();
        let kappa = (2.0 * k) / sum_x;

        let half_family: Vec<([f64; 3], f64)> = full_family
            .into_iter()
            .filter(|&(xi, _)| xi[0] >= 0.0)
            .collect();
        let factors = correction_factors(k, kappa, &half_family);

        assert!(
            (factors[0] - 2.0).abs() / 2.0 < 0.10,
            "x-factor expected near 2.0 (within 10%), got {}",
            factors[0]
        );
        assert!(
            (factors[1] - 1.0).abs() < 0.10,
            "y-factor expected near 1.0 (within 10%), got {}",
            factors[1]
        );
        assert!(
            (factors[2] - 1.0).abs() < 0.10,
            "z-factor expected near 1.0 (within 10%), got {}",
            factors[2]
        );
    }

    #[test]
    fn zero_nonlocal_rate_axis_returns_one() {
        let family = [([1.0, 0.0, 0.0], 1.0), ([0.0, 1.0, 0.0], 1.0)];
        let factors = correction_factors(1.5, 3.0, &family);
        assert!((factors[0] - 1.0).abs() < 1e-12);
        assert!((factors[1] - 1.0).abs() < 1e-12);
        assert!((factors[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bond_correction_projection_and_symmetry() {
        let f_i = [2.0, 1.2, 1.5];
        let f_j = [1.4, 1.8, 1.1];

        let gx = bond_correction(f_i, f_j, [2.5, 0.0, 0.0]);
        assert!((gx - 0.5 * (f_i[0] + f_j[0])).abs() < 1e-12);

        let gy = bond_correction(f_i, f_j, [0.0, -3.0, 0.0]);
        assert!((gy - 0.5 * (f_i[1] + f_j[1])).abs() < 1e-12);

        let diag = [1.0, 1.0, 1.0];
        let expected_diag =
            0.5 * ((f_i[0] + f_i[1] + f_i[2]) / 3.0 + (f_j[0] + f_j[1] + f_j[2]) / 3.0);
        let gd = bond_correction(f_i, f_j, diag);
        assert!((gd - expected_diag).abs() < 1e-12);

        let gd_rev = bond_correction(f_j, f_i, [-2.0, -2.0, -2.0]);
        assert!((gd - gd_rev).abs() < 1e-12);

        assert!((bond_correction(f_i, f_j, [0.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn fixed_layer_contains_and_apply() {
        let low_layer = FixedLayer {
            axis: 0,
            side: Side::Low,
            face: 0.0,
            depth: 0.3,
            value: 100.0,
        };
        let xs = [
            [-0.35, 0.0, 0.0],
            [-0.30, 0.5, -0.5],
            [-0.15, 0.0, 0.0],
            [0.00, 1.0, 0.0],
            [0.05, 0.0, 0.0],
        ];
        let expected_contains = [false, true, true, true, false];
        for (x, &exp) in xs.iter().zip(expected_contains.iter()) {
            assert_eq!(low_layer.contains(*x), exp);
        }

        let mut t = [10.0, 20.0, 30.0, 40.0, 50.0];
        low_layer.apply(&xs, &mut t);
        let expected_t = [10.0, 100.0, 100.0, 100.0, 50.0];
        for (val, exp) in t.iter().zip(expected_t.iter()) {
            assert!((val - exp).abs() < 1e-12);
        }

        let high_layer = FixedLayer {
            axis: 1,
            side: Side::High,
            face: 1.0,
            depth: 0.25,
            value: 250.0,
        };
        let ys = [
            [0.0, 0.90, 0.0],
            [0.0, 1.00, 0.0],
            [0.0, 1.20, 0.0],
            [0.0, 1.25, 0.0],
            [0.0, 1.30, 0.0],
        ];
        let expected_high_contains = [false, true, true, true, false];
        for (y, &exp) in ys.iter().zip(expected_high_contains.iter()) {
            assert_eq!(high_layer.contains(*y), exp);
        }

        let mut t_high = [1.0, 2.0, 3.0, 4.0, 5.0];
        high_layer.apply(&ys, &mut t_high);
        let expected_t_high = [1.0, 250.0, 250.0, 250.0, 5.0];
        for (val, exp) in t_high.iter().zip(expected_t_high.iter()) {
            assert!((val - exp).abs() < 1e-12);
        }
    }

    #[test]
    fn flux_layer_contains_and_apply_source() {
        let low_flux = FluxLayer {
            axis: 0,
            side: Side::Low,
            face: 0.0,
            depth: 0.1,
            flux: 500.0,
        };
        let xs = [
            [-0.01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.15, 0.0, 0.0],
        ];
        let mut q = [10.0; 5];
        low_flux.apply_source(&xs, &mut q);
        let expected = [10.0, 5010.0, 5010.0, 5010.0, 10.0];
        for (v, e) in q.iter().zip(expected.iter()) {
            assert!((v - e).abs() < 1e-12, "got {v}, expected {e}");
        }

        let high_flux = FluxLayer {
            axis: 0,
            side: Side::High,
            face: 1.0,
            depth: 0.2,
            flux: -200.0,
        };
        assert!(!high_flux.contains([0.79, 0.0, 0.0]));
        assert!(high_flux.contains([0.80, 0.0, 0.0]));
        assert!(high_flux.contains([1.00, 0.0, 0.0]));
        assert!(!high_flux.contains([1.01, 0.0, 0.0]));
        assert!((high_flux.volumetric_source() - (-1000.0)).abs() < 1e-12);
    }
}
