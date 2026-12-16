use soil_peri_corr::{tensor::Mat3, transversely_isotropic::TransverselyIsotropic};
use std::f64::consts::PI;

const DEPTHS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];

fn flamant_field(material: &TransverselyIsotropic, a: f64, y: f64, d: [f64; 2]) -> (Mat3, f64) {
    let mut stress = [[0.0; 3]; 3];
    let mut load = 0.0;
    let step = PI / 128.0;
    for i in 0..128 {
        let theta = (i as f64 + 0.5) * step;
        let x = a * theta.cos();
        let w = a * a * theta.sin().powi(2) * step;
        load += w;
        let r2 = x * x + y * y;
        let b = -2.0 * w * (-d[0] * x + d[1] * y) / (PI * r2 * r2);
        let xy = -b * x * y / 4.0;
        let strain = [
            [b * (x * x - 0.25 * r2) / 4.0, xy, 0.0],
            [xy, b * (y * y - 0.25 * r2) / 4.0, 0.0],
            [0.0; 3],
        ];
        let contribution = material.pk2_from_strain(&strain, [0.0, 0.0, 1.0]);
        for (row, terms) in stress.iter_mut().zip(contribution) {
            for (sum, term) in row.iter_mut().zip(terms) {
                *sum += term;
            }
        }
    }
    (stress, load)
}

fn f(a: f64, y: f64) -> f64 {
    (a * a + 2.0 * y * y) / (a * a + y * y).sqrt() - 2.0 * y
}

#[track_caller]
fn check(y: f64, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "y={y}: got {actual}, expected {expected}, error={error:e}"
    );
}

#[test]
fn hertz_normal_centerline_stresses() {
    let material = TransverselyIsotropic::from_engineering(5.0, 5.0, 0.25, 0.25, 2.0).unwrap();
    for y in DEPTHS {
        let (s, _) = flamant_field(&material, 1.0, y, [0.0, 1.0]);
        let xx = -f(1.0, y);
        let yy = -1.0 / (1.0 + y * y).sqrt();
        check(y, s[0][0], xx);
        check(y, s[1][1], yy);
        check(y, s[0][1], 0.0);
        check(y, s[2][2], (xx + yy) / 4.0);
    }
}

#[test]
fn cattaneo_partial_slip_centerline_stresses_and_load() {
    let material = TransverselyIsotropic::from_engineering(5.0, 5.0, 0.25, 0.25, 2.0).unwrap();
    for y in DEPTHS {
        let (full, full_load) = flamant_field(&material, 1.0, y, [1.0, 0.0]);
        let (stick, stick_load) = flamant_field(&material, 0.5, y, [1.0, 0.0]);
        check(y, 0.5 * (full_load - stick_load), 3.0 * PI / 16.0);
        check(
            y,
            0.5 * (full[0][1] - stick[0][1]),
            -0.5 * (f(1.0, y) - f(0.5, y)),
        );
        for i in 0..3 {
            check(y, 0.5 * (full[i][i] - stick[i][i]), 0.0);
        }
    }
}
