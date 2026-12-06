//! Effective small-strain elastic stiffness of a 3D bond-based (prototype
//! microelastic) peridynamic material with an arbitrary direction-dependent
//! micromodulus `c(n)` that is constant in bond length `|xi|` over a spherical
//! horizon of radius `delta`.
//!
//! # Strain-energy equivalence
//!
//! For a bond vector `xi = r * n` with length `r = |xi|` and unit direction
//! `n = xi / |xi|`, the small-strain bond stretch under uniform infinitesimal
//! strain `eps` is:
//!
//! `s = n . eps . n = eps_ij * n_i * n_j`.
//!
//! The pairwise bond micropotential is `w_bond(xi) = (1/2) * c(n) * s^2 * |xi|`.
//! Accounting for the factor `1/2` to avoid double-counting bonds shared by two
//! material points, the strain-energy density over the spherical horizon
//! `H = { xi in R^3 : |xi| <= delta }` is:
//!
//! `w = (1/4) * integral_H c(n) * s^2 * |xi| dV(xi)`
//! `  = (1/4) * eps_ij * eps_kl * integral_H c(n) * |xi| * n_i * n_j * n_k * n_l dV(xi)`.
//!
//! Equating this with the classical linear-elastic strain-energy density
//! `w = (1/2) * C_ijkl * eps_ij * eps_kl` yields the effective stiffness tensor:
//!
//! `C_ijkl = (1/2) * integral_H c(n) * |xi| * n_i * n_j * n_k * n_l dV(xi)`.
//!
//! Separating radial and angular coordinates (`dV = r^2 dr dOmega`) and
//! integrating analytically over `r in [0, delta]` (`integral_0^delta r^3 dr = delta^4 / 4`)
//! gives:
//!
//! `C_ijkl = (delta^4 / 8) * integral_{S^2} c(n) * n_i * n_j * n_k * n_l dOmega`.
//!
//! Voigt indexing follows the standard engineering convention
//! `(xx, yy, zz, yz, xz, xy)` corresponding to indices `(0, 1, 2, 3, 4, 5)`.

use std::f64::consts::PI;

/// Returns the isotropic 3D bond-based micromodulus for bulk modulus `bulk` (`K`)
/// and spherical horizon radius `delta`.
///
/// Formula:
///
/// `c = 18 * K / (pi * delta^4)`
///
/// Primary source: S. A. Silling and E. Askari (2005), "A meshfree method based
/// on the peridynamic model of solid mechanics", *Computers & Structures*,
/// 83(17-18), 1526-1535, doi:10.1016/j.compstruc.2004.11.026.
///
/// # Panics
///
/// Panics if `delta <= 0.0`.
pub fn isotropic_micromodulus(bulk: f64, delta: f64) -> f64 {
    assert!(delta > 0.0, "horizon radius delta must be positive");
    18.0 * bulk / (PI * delta.powi(4))
}

/// Computes the effective 6x6 Voigt-notation small-strain elastic stiffness
/// tensor for a 3D bond-based peridynamic material with direction-dependent
/// micromodulus `c(n)` over a spherical horizon of radius `delta`.
///
/// Formula:
///
/// `C_ijkl = (1/2) * integral_{|xi| <= delta} c(n) * |xi| * n_i * n_j * n_k * n_l dV(xi)`
/// `       = (delta^4 / 8) * integral_{S^2} c(n) * n_i * n_j * n_k * n_l dOmega`,
///
/// derived from strain-energy equivalence between
/// `w = (1/4) * integral_{|xi| <= delta} c(n) * s^2 * |xi| dV(xi)`
/// (with `s = n . eps . n`) and `w = (1/2) * C_ijkl * eps_ij * eps_kl`.
///
/// In Voigt notation `(xx, yy, zz, yz, xz, xy)`, letting
/// `m(n) = [n_x^2, n_y^2, n_z^2, n_y*n_z, n_x*n_z, n_x*n_y]`, each entry is:
///
/// `C_IJ = (delta^4 / 8) * integral_{-1}^{1} integral_{0}^{2*pi} c(n) * m_I(n) * m_J(n) dphi d(cos(theta))`.
///
/// The radial integral is evaluated analytically; the angular integral uses
/// `n_theta`-point Gauss-Legendre quadrature in `u = cos(theta) in [-1, 1]` and
/// `n_phi`-point uniform quadrature in `phi in [0, 2*pi)`.
///
/// Primary source: Ghajari, M., Iannucci, L., & Curtis, P. (2014), "A
/// peridynamic material model for the analysis of dynamic crack propagation in
/// orthotropic media", *Comput. Methods Appl. Mech. Eng.* 276, 431-452,
/// doi:10.1016/j.cma.2014.04.002 (generalizing the strain-energy equivalence of
/// Silling, S. A., 2000, *J. Mech. Phys. Solids* 48(1), 175-209,
/// doi:10.1016/S0022-5096(99)00029-0).
///
/// # Panics
///
/// Panics if `delta <= 0.0`, `n_theta == 0`, or `n_phi == 0`.
pub fn stiffness_tensor<F: Fn([f64; 3]) -> f64>(
    c: F,
    delta: f64,
    n_theta: usize,
    n_phi: usize,
) -> [[f64; 6]; 6] {
    assert!(delta > 0.0, "horizon radius delta must be positive");
    assert!(n_theta > 0, "n_theta must be positive");
    assert!(n_phi > 0, "n_phi must be positive");

    let (u_nodes, u_weights) = gauss_legendre(n_theta);
    let d_phi = 2.0 * PI / (n_phi as f64);

    let mut cos_phi = Vec::with_capacity(n_phi);
    let mut sin_phi = Vec::with_capacity(n_phi);
    for b in 0..n_phi {
        let phi = (b as f64) * d_phi;
        cos_phi.push(phi.cos());
        sin_phi.push(phi.sin());
    }

    let mut stiffness = [[0.0_f64; 6]; 6];

    for (&u, &wu) in u_nodes.iter().zip(u_weights.iter()) {
        let sin_theta = (1.0 - u * u).max(0.0).sqrt();
        for b in 0..n_phi {
            let n = [sin_theta * cos_phi[b], sin_theta * sin_phi[b], u];
            let weight = wu * d_phi * c(n);
            let m = [
                n[0] * n[0],
                n[1] * n[1],
                n[2] * n[2],
                n[1] * n[2],
                n[0] * n[2],
                n[0] * n[1],
            ];
            for i in 0..6 {
                let wm_i = weight * m[i];
                for j in i..6 {
                    stiffness[i][j] += wm_i * m[j];
                }
            }
        }
    }

    let radial_factor = delta.powi(4) / 8.0;
    for i in 0..6 {
        for j in i..6 {
            let val = stiffness[i][j] * radial_factor;
            stiffness[i][j] = val;
            stiffness[j][i] = val;
        }
    }

    stiffness
}

/// Extracts the five engineering constants of a transversely isotropic material
/// whose symmetry axis is aligned with the `z` axis (Voigt index 2) and whose
/// plane of isotropy is the `xy` plane (Voigt indices 0 and 1).
///
/// Returns `(E_axial, E_transverse, nu_transverse_plane, nu_axial, G_axial)`.
///
/// Formulas from the compliance matrix `S = C^{-1}` (computed by Gauss-Jordan
/// elimination with partial pivoting):
///
/// - `E_axial = 1 / S_22`
/// - `E_transverse = 2 / (S_00 + S_11)` (equals `1 / S_00` for exact symmetry)
/// - `nu_transverse_plane = -0.5 * (S_01 + S_10) * E_transverse` (equals `-S_01 / S_00`)
/// - `nu_axial = -0.5 * (S_02 + S_12) * E_axial` (equals `-S_02 / S_22`, transverse
///   contraction per unit axial extension under uniaxial `z` stress)
/// - `G_axial = 2 / (S_33 + S_44)` (equals `1 / S_33` for exact symmetry)
///
/// Primary sources: Ting, T. C. T. (1996), *Anisotropic Elasticity: Theory and
/// Applications*, Oxford University Press, Ch. 2, ISBN 978-0195074475,
/// doi:10.1093/oso/9780195074475.001.0001; Bower, A. F. (2009), *Applied
/// Mechanics of Solids*, CRC Press, Section 3.2.14, ISBN 978-1439802472,
/// doi:10.1201/9781439802489.
///
/// # Panics
///
/// Panics if the 6x6 stiffness matrix `c` is singular.
pub fn engineering_constants_transverse(c: &[[f64; 6]; 6]) -> (f64, f64, f64, f64, f64) {
    let s = invert_6x6(c);
    let e_axial = 1.0 / s[2][2];
    let e_transverse = 2.0 / (s[0][0] + s[1][1]);
    let nu_transverse_plane = -0.5 * (s[0][1] + s[1][0]) * e_transverse;
    let nu_axial = -0.5 * (s[0][2] + s[1][2]) * e_axial;
    let g_axial = 2.0 / (s[3][3] + s[4][4]);
    (e_axial, e_transverse, nu_transverse_plane, nu_axial, g_axial)
}

/// Computes `n`-point Gauss-Legendre quadrature nodes and weights on `[-1, 1]`
/// using Newton's method on the Legendre polynomial `P_n(x)`.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let half = (n + 1) / 2;
    let n_f = n as f64;

    for i in 0..half {
        let mut x = (PI * ((i as f64) + 0.75) / (n_f + 0.5)).cos();
        let mut dp = 0.0_f64;

        for _ in 0..64 {
            let (p_n, p_nm1) = legendre_pair(n, x);
            dp = n_f * (x * p_n - p_nm1) / (x * x - 1.0);
            let dx = p_n / dp;
            x -= dx;
            if dx.abs() <= 1e-15 * (1.0 + x.abs()) {
                let (p_n_final, p_nm1_final) = legendre_pair(n, x);
                dp = n_f * (x * p_n_final - p_nm1_final) / (x * x - 1.0);
                break;
            }
        }

        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        let j = n - 1 - i;
        if i == j {
            nodes[i] = 0.0;
            weights[i] = w;
        } else {
            nodes[i] = -x;
            nodes[j] = x;
            weights[i] = w;
            weights[j] = w;
        }
    }

    (nodes, weights)
}

/// Evaluates `(P_n(x), P_{n-1}(x))` for `n >= 1` using the three-term
/// recurrence `k * P_k(x) = (2k - 1) * x * P_{k-1}(x) - (k - 1) * P_{k-2}(x)`.
fn legendre_pair(n: usize, x: f64) -> (f64, f64) {
    let mut p_prev = 1.0_f64;
    let mut p_curr = x;
    for k in 2..=n {
        let k_f = k as f64;
        let p_next = ((2.0 * k_f - 1.0) * x * p_curr - (k_f - 1.0) * p_prev) / k_f;
        p_prev = p_curr;
        p_curr = p_next;
    }
    (p_curr, p_prev)
}

/// Inverts a 6x6 matrix via Gauss-Jordan elimination with partial pivoting.
fn invert_6x6(a: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut aug = [[0.0_f64; 12]; 6];
    for r in 0..6 {
        for c in 0..6 {
            aug[r][c] = a[r][c];
        }
        aug[r][6 + r] = 1.0;
    }

    for col in 0..6 {
        let mut pivot_row = col;
        let mut max_abs = aug[col][col].abs();
        for r in (col + 1)..6 {
            let val = aug[r][col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = r;
            }
        }
        assert!(max_abs > 1e-30, "6x6 stiffness matrix is singular");

        if pivot_row != col {
            aug.swap(col, pivot_row);
        }

        let inv_pivot = 1.0 / aug[col][col];
        for j in col..12 {
            aug[col][j] *= inv_pivot;
        }

        for r in 0..6 {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor != 0.0 {
                for j in col..12 {
                    aug[r][j] -= factor * aug[col][j];
                }
            }
        }
    }

    let mut inv = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            inv[r][c] = aug[r][6 + c];
        }
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_exact_for_polynomials_up_to_2n_minus_1() {
        let tol = 1e-13;
        for n in 1..=12 {
            let (nodes, weights) = gauss_legendre(n);
            assert_eq!(nodes.len(), n);
            assert_eq!(weights.len(), n);

            let weight_sum: f64 = weights.iter().sum();
            assert!(
                (weight_sum - 2.0).abs() < tol,
                "n={n}: weight sum {weight_sum} != 2.0"
            );

            for deg in 0..(2 * n) {
                let approx: f64 = nodes
                    .iter()
                    .zip(weights.iter())
                    .map(|(&x, &w)| w * x.powi(deg as i32))
                    .sum();
                let exact = if deg % 2 == 1 {
                    0.0
                } else {
                    2.0 / ((deg + 1) as f64)
                };
                assert!(
                    (approx - exact).abs() < tol,
                    "n={n}, deg={deg}: approx={approx}, exact={exact}"
                );
            }
        }
    }

    #[test]
    fn isotropic_constant_micromodulus_yields_bulk_modulus_and_poisson_quarter() {
        let tol = 1e-10;
        let bulk = 12.5;
        let delta = 0.75;
        let c0 = isotropic_micromodulus(bulk, delta);

        let c = stiffness_tensor(|_| c0, delta, 6, 12);

        let expected_c11 = 1.8 * bulk;
        let expected_c12 = 0.6 * bulk;

        // Diagonal normal components
        for i in 0..3 {
            assert!(
                (c[i][i] - expected_c11).abs() < tol,
                "C[{i}][{i}] = {}, expected {expected_c11}",
                c[i][i]
            );
        }

        // Off-diagonal normal components and diagonal shear components (Cauchy relation C12 = C44)
        for &(i, j) in &[(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1), (3, 3), (4, 4), (5, 5)] {
            assert!(
                (c[i][j] - expected_c12).abs() < tol,
                "C[{i}][{j}] = {}, expected {expected_c12}",
                c[i][j]
            );
        }
        assert!(
            (c[0][1] - c[3][3]).abs() < tol,
            "Cauchy relation violated: C12={}, C44={}",
            c[0][1],
            c[3][3]
        );

        // Zero shear-normal and shear-shear couplings
        for i in 0..6 {
            for j in 0..6 {
                let is_nonzero = (i < 3 && j < 3) || (i >= 3 && i == j);
                if !is_nonzero {
                    assert!(
                        c[i][j].abs() < tol,
                        "C[{i}][{j}] = {} expected 0",
                        c[i][j]
                    );
                }
            }
        }

        // Bulk modulus K = (C11 + 2*C12) / 3
        let k_eff = (c[0][0] + 2.0 * c[0][1]) / 3.0;
        assert!(
            (k_eff - bulk).abs() < tol,
            "effective bulk modulus {k_eff} != {bulk}"
        );

        // Engineering constants via compliance inversion
        let (e_axial, e_transverse, nu_t, nu_a, g_axial) = engineering_constants_transverse(&c);
        let expected_e = 1.5 * bulk;
        let expected_g = 0.6 * bulk;
        let expected_nu = 0.25;

        assert!((e_axial - expected_e).abs() < tol, "E_axial={e_axial}");
        assert!(
            (e_transverse - expected_e).abs() < tol,
            "E_transverse={e_transverse}"
        );
        assert!((nu_t - expected_nu).abs() < tol, "nu_t={nu_t}");
        assert!((nu_a - expected_nu).abs() < tol, "nu_a={nu_a}");
        assert!((g_axial - expected_g).abs() < tol, "G_axial={g_axial}");

        let k_from_eng = e_axial / (3.0 * (1.0 - 2.0 * nu_a));
        assert!(
            (k_from_eng - bulk).abs() < tol,
            "K from engineering constants {k_from_eng} != {bulk}"
        );
    }

    #[test]
    fn smooth_cos2_sin2_law_yields_transverse_isotropy_about_z() {
        let tol = 1e-10;
        let c_par = 4.0;
        let c_perp = 1.5;
        let delta = 0.8;

        let c = stiffness_tensor(
            |n| {
                let cos2 = n[2] * n[2];
                let sin2 = 1.0 - cos2;
                c_par * cos2 + c_perp * sin2
            },
            delta,
            8,
            16,
        );

        // Transverse isotropy symmetries about z
        assert!((c[0][0] - c[1][1]).abs() < tol, "C11={} != C22={}", c[0][0], c[1][1]);
        assert!((c[0][2] - c[1][2]).abs() < tol, "C13={} != C23={}", c[0][2], c[1][2]);
        assert!((c[3][3] - c[4][4]).abs() < tol, "C44={} != C55={}", c[3][3], c[4][4]);
        assert!(
            (c[5][5] - 0.5 * (c[0][0] - c[0][1])).abs() < tol,
            "C66={} != (C11-C12)/2={}",
            c[5][5],
            0.5 * (c[0][0] - c[0][1])
        );
        assert!(
            c[2][2] > c[0][0],
            "expected C33 > C11 when c_par > c_perp: C33={}, C11={}",
            c[2][2],
            c[0][0]
        );

        // Zero shear-normal and shear-shear couplings
        for i in 0..6 {
            for j in 0..6 {
                let is_nonzero = (i < 3 && j < 3) || (i >= 3 && i == j);
                if !is_nonzero {
                    assert!(
                        c[i][j].abs() < tol,
                        "C[{i}][{j}] = {} expected 0",
                        c[i][j]
                    );
                }
            }
        }

        // Cross-check against analytical integrals
        let factor = PI * delta.powi(4);
        let exact_c11 = factor * (6.0 * c_perp + c_par) / 70.0;
        let exact_c12 = factor * (6.0 * c_perp + c_par) / 210.0;
        let exact_c33 = factor * (2.0 * c_perp + 5.0 * c_par) / 70.0;
        let exact_c13 = factor * (4.0 * c_perp + 3.0 * c_par) / 210.0;
        assert!((c[0][0] - exact_c11).abs() < tol);
        assert!((c[0][1] - exact_c12).abs() < tol);
        assert!((c[2][2] - exact_c33).abs() < tol);
        assert!((c[0][2] - exact_c13).abs() < tol);
        assert!((c[3][3] - exact_c13).abs() < tol);

        // Verify Gauss-Jordan inverse C * S = I and engineering constants
        let s = invert_6x6(&c);
        for i in 0..6 {
            for j in 0..6 {
                let mut dot = 0.0;
                for k in 0..6 {
                    dot += c[i][k] * s[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < tol,
                    "(C*S)[{i}][{j}] = {dot}, expected {expected}"
                );
            }
        }

        let (e_axial, e_transverse, nu_t, nu_a, g_axial) = engineering_constants_transverse(&c);
        assert!(e_axial > e_transverse);
        assert!(e_transverse > 0.0);
        assert!(g_axial > 0.0);
        assert!(
            (c[5][5] - e_transverse / (2.0 * (1.0 + nu_t))).abs() < tol,
            "G_transverse relation mismatch"
        );
        assert!(
            (s[0][2] + nu_a / e_axial).abs() < tol,
            "nu_axial compliance relation mismatch"
        );
    }
}
