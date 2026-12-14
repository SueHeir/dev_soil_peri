//! Independent reference: form principal engineering S with Sii = 1/Ei,
//! Sij = -nu_ij/Ei (i < j, symmetric) and shear entries 1/Gij.
//! Let D, O, H sum the normal diagonal, strict upper normal triangle and
//! shear diagonal of S or its exact inverse C. Isotropic projection preserves
//! the volumetric and deviatoric traces, with different engineering shear factors.

use soil_peri_corr::Orthotropic;
use std::f64::consts::TAU;

type Matrix = [[f64; 6]; 6];

fn haar_mean(project: fn(Matrix) -> Matrix) -> Matrix {
    let material =
        Orthotropic::from_engineering(60., 40., 30., 0.25, 0.2, 0.15, 14., 11., 8.).unwrap();
    let mut mean = [[0.; 6]; 6];
    let azimuth = |j: i32| (TAU * f64::from(j) / 5.).sin_cos();
    let root = (3.0_f64 / 5.).sqrt();
    // Five azimuths cancel harmonics 1..4; the remaining polynomial in
    // cos(b) has degree at most four, within the three-point Gauss rule.
    for (cb, w) in [(-root, 5.), (0., 8.), (root, 5.)] {
        let sb = (1. - cb * cb).sqrt();
        let weight = w / 18. / 25.;
        for j in 0..5 {
            let (sa, ca) = azimuth(j);
            for k in 0..5 {
                let (sc, cc) = azimuth(k);
                // First two columns of Rz(a) Ry(b) Rz(c).
                let d1 = [ca * cb * cc - sa * sc, sa * cb * cc + ca * sc, -sb * cc];
                let d2 = [-ca * cb * sc - sa * cc, -sa * cb * sc + ca * cc, sb * sc];
                let stiffness = material.stiffness_voigt(d1, d2).unwrap();
                assert!(stiffness.iter().flatten().all(|x| x.is_finite()));
                for (sum, x) in mean
                    .iter_mut()
                    .flatten()
                    .zip(project(stiffness).into_iter().flatten())
                {
                    assert!(x.is_finite());
                    *sum += weight * x;
                }
            }
        }
    }
    mean
}

fn inverse(matrix: Matrix) -> Matrix {
    let mut rows = [[0.; 12]; 6];
    for (i, row) in rows.iter_mut().enumerate() {
        row[..6].copy_from_slice(&matrix[i]);
        row[6 + i] = 1.;
    }
    for col in 0..6 {
        let pivot = (col..6)
            .max_by(|&i, &j| rows[i][col].abs().total_cmp(&rows[j][col].abs()))
            .unwrap();
        rows.swap(col, pivot);
        let scale = rows[col][col];
        assert!(
            scale.is_finite() && scale.abs() > 0.,
            "invalid pivot at {col}"
        );
        for x in &mut rows[col] {
            *x /= scale;
        }
        let normalized = rows[col];
        for (i, row) in rows.iter_mut().enumerate() {
            if i != col {
                let factor = row[col];
                for (x, y) in row.iter_mut().zip(normalized) {
                    *x -= factor * y;
                }
            }
        }
    }
    rows.map(|row| row[6..].try_into().unwrap())
}

fn check(mean: Matrix, diagonal: f64, off: f64, shear: f64, tol: f64) {
    for (i, row) in mean.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            let expected = match (i, j) {
                (0..=2, 0..=2) if i == j => diagonal,
                (0..=2, 0..=2) => off,
                _ if i == j => shear,
                _ => 0.,
            };
            assert!(
                x.is_finite() && (x - expected).abs() <= tol,
                "mean[{i}][{j}] = {x}, expected {expected} within {tol}"
            );
        }
    }
}

#[test]
fn voigt_mean_stiffness() {
    // From C: K = (D+2O)/9, G = (D-O+3H)/15.
    // Normal entries are K+4G/3 and K-2G/3; shear is G.
    check(
        haar_mean(std::convert::identity),
        877608. / 21935.,
        257146. / 21935.,
        310231. / 21935.,
        2e-11,
    );
}

#[test]
fn reuss_mean_engineering_compliance() {
    // From S: 1/K = D+2O, 1/G = (4(D-O)+3H)/15.
    // Normal entries are 1/(9K)+1/(3G) and 1/(9K)-1/(6G); shear is 1/G.
    check(
        haar_mean(inverse),
        5029. / 154000.,
        -1167. / 154000.,
        1549. / 19250.,
        2e-13,
    );
}
