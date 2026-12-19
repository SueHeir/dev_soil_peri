//! Normalized fourth-power tensile hazards for manufactured PK2 fields, not fracture simulations.

use soil_peri_corr::{tensor::Mat3, Orthotropic};

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0)
        .expect("admissible isotropic constants")
}

fn stress(law: &Orthotropic, strain: Mat3) -> Mat3 {
    let sigma = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("Cartesian axes");
    assert!(sigma.iter().flatten().all(|v| v.is_finite()));
    sigma
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

fn gauss3(a: f64, b: f64) -> [(f64, f64); 3] {
    let mid = (a + b) / 2.0;
    let half = (b - a) / 2.0;
    let offset = half * (3.0_f64 / 5.0).sqrt();
    [
        (mid - offset, half * 5.0 / 9.0),
        (mid, half * 8.0 / 9.0),
        (mid + offset, half * 5.0 / 9.0),
    ]
}

#[test]
fn rectangular_bending_tensile_volume() {
    let law = material();
    let hazard = |cuts: &[f64], moment: fn(f64) -> f64| {
        let mut integral = 0.0;
        for span in cuts.windows(2) {
            for (x, wx) in gauss3(span[0], span[1]) {
                for (lo, hi) in [(-1.0, 0.0), (0.0, 1.0)] {
                    for (y, wy) in gauss3(lo, hi) {
                        let e = y * moment(x) / 5.0;
                        let sigma = stress(
                            &law,
                            [[e, 0.0, 0.0], [0.0, -e / 4.0, 0.0], [0.0, 0.0, -e / 4.0]],
                        );
                        let largest = sigma[0][0].max(sigma[1][1]).max(sigma[2][2]);
                        integral += wx * wy * largest.max(0.0).powi(4);
                    }
                }
            }
        }
        integral / 2.0
    };

    // The mean of y_+^4 is 1/10; the moment fourth powers integrate to 1/5 and 7/15.
    let triangular = hazard(&[0.0, 0.5, 1.0], |x| (2.0 * x).min(2.0 - 2.0 * x));
    let third_point = hazard(&[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], |x| {
        (3.0 * x).min(1.0).min(3.0 - 3.0 * x)
    });
    check(triangular, 1.0 / 50.0);
    check(third_point, 7.0 / 150.0);
}

#[test]
fn circular_shaft_tensile_volume() {
    const PANELS: u32 = 2048;
    let law = material();
    let dr = 1.0 / f64::from(PANELS);
    for (cos, sin) in [(1.0, 0.0), (0.0, 1.0), (-0.6, 0.8), (0.8, -0.6)] {
        let mut sum = 0.0;
        for i in 0..=PANELS {
            let r = f64::from(i) * dr;
            let (x, y) = (r * cos, r * sin);
            let sigma = stress(
                &law,
                [
                    [0.15, 0.0, -y / 2.0],
                    [0.0, 0.15, x / 2.0],
                    [-y / 2.0, x / 2.0, -0.6],
                ],
            );
            for row in &sigma[..2] {
                for &entry in &row[..2] {
                    check(entry, 0.0);
                }
            }
            let axial = sigma[2][2];
            let shear = sigma[0][2].hypot(sigma[1][2]);
            let largest = (axial + axial.hypot(2.0 * shear)) / 2.0;
            let weight = match i {
                0 | PANELS => 1.0,
                _ if i % 2 == 0 => 2.0,
                _ => 4.0,
            };
            sum += weight * 2.0 * r * largest.max(0.0).powi(4);
        }
        // q = (sqrt(9 + 16r²) - 3)/2 runs from 0 to 1; 2r dr = (2q + 3)dq/4.
        check(sum * dr / 3.0, 7.0 / 30.0);
    }
}
