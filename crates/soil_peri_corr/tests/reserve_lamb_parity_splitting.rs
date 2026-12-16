use soil_peri_corr::{
    tensor::{identity, Mat3, Vec3},
    Orthotropic,
};
use std::f64::consts::PI;

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn material(lambda: f64) -> Orthotropic {
    let e = (3.0 * lambda + 2.0) / (lambda + 1.0);
    let nu = lambda / (2.0 * (lambda + 1.0));
    Orthotropic::from_engineering(e, e, e, nu, nu, nu, 1.0, 1.0, 1.0).unwrap()
}

// Each pair stores the real part first, then the imaginary part.
struct Mode {
    u: [Vec3; 2],
    strain: [Mat3; 2],
    strain_dy: [Mat3; 2],
}

fn strain(f: f64, df: f64, g: f64, dg: f64) -> [Mat3; 2] {
    let mut re = [[0.0; 3]; 3];
    let mut im = re;
    re[0][0] = dg - f;
    re[1][1] = -f - dg;
    im[0][1] = df + 4.0 * g;
    im[1][0] = im[0][1];
    [re, im]
}

fn mode(f: f64, df: f64, g: f64, dg: f64) -> Mode {
    Mode {
        u: [[0.0, df - g, 0.0], [f - dg, 0.0, 0.0]],
        strain: strain(f, df, g, dg),
        // Differentiation commutes with symmetric gradient; f''=-f, g''=-9g.
        strain_dy: strain(df, -f, dg, -9.0 * g),
    }
}

fn modes(y: f64) -> [Mode; 2] {
    let (s, c) = y.sin_cos();
    let (s3, c3) = (3.0 * y).sin_cos();
    [
        mode(c, -s, -4.0 * s3 / 3.0, -4.0 * c3),
        mode(s, c, -c3 / 4.0, 3.0 * s3 / 4.0),
    ]
}

fn stress(law: &Orthotropic, eps: [Mat3; 2]) -> [Mat3; 2] {
    eps.map(|part| law.pk2_from_strain_with_frame(&part, &identity()))
}

#[test]
fn both_modes_are_traction_free_and_balance_at_omega_squared_ten() {
    let law = material(3.0);
    for y in [-PI, PI] {
        for m in modes(y) {
            for part in stress(&law, m.strain) {
                for row in part {
                    close(row[1], 0.0);
                }
            }
        }
    }
    for y in [-1.3, 0.2, 1.1] {
        for m in modes(y) {
            let [re, im] = stress(&law, m.strain);
            let [dre, dim] = stress(&law, m.strain_dy);
            for k in 0..3 {
                close(-im[k][0] + dre[k][1], -10.0 * m.u[0][k]);
                close(re[k][0] + dim[k][1], -10.0 * m.u[1][k]);
            }
        }
    }
}

fn add_conjugate_product(sum: &mut [f64; 2], [a, b]: [f64; 2], [c, d]: [f64; 2]) {
    sum[0] += a * c + b * d;
    sum[1] += a * d - b * c;
}

#[test]
fn odd_bulk_perturbation_splits_the_mass_normalized_pair() {
    const N: usize = 32;
    let base = material(3.0);
    let mut raw = [[[0.0; 2]; 2]; 2];
    let mut gram = raw;
    for n in 0..N {
        let y = -PI + 2.0 * PI * n as f64 / N as f64;
        let perturbed = material(3.0 + (2.0 * y).sin());
        let pair = modes(y);
        for (j, right) in pair.iter().enumerate() {
            let original = stress(&base, right.strain);
            let shifted = stress(&perturbed, right.strain);
            for (i, left) in pair.iter().enumerate() {
                for r in 0..3 {
                    add_conjugate_product(
                        &mut gram[i][j],
                        left.u.map(|u| u[r]),
                        right.u.map(|u| u[r]),
                    );
                    for c in 0..3 {
                        let delta = [0, 1].map(|p| shifted[p][r][c] - original[p][r][c]);
                        add_conjugate_product(&mut raw[i][j], left.strain.map(|e| e[r][c]), delta);
                    }
                }
            }
        }
    }

    let expected_raw = [[0.0, 1.0], [1.0, 0.0]];
    let expected_gram = [[89.0 / 9.0, 0.0], [0.0, 21.0 / 16.0]];
    for i in 0..2 {
        for j in 0..2 {
            for entry in [&mut raw[i][j], &mut gram[i][j]] {
                *entry = entry.map(|v| v / N as f64);
                close(entry[1], 0.0);
            }
            close(raw[i][j][0], expected_raw[i][j]);
            close(gram[i][j][0], expected_gram[i][j]);
        }
    }

    let normalized = |i: usize, j: usize| raw[i][j][0] / (gram[i][i][0] * gram[j][j][0]).sqrt();
    let center = (normalized(0, 0) + normalized(1, 1)) / 2.0;
    let half_diff = (normalized(0, 0) - normalized(1, 1)) / 2.0;
    let radius = (half_diff * half_diff + normalized(0, 1) * normalized(1, 0)).sqrt();
    let expected = 12.0 / 1869.0_f64.sqrt();
    close(center - radius, -expected);
    close(center + radius, expected);
}
