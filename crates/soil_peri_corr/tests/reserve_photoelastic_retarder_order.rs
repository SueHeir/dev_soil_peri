//! Manufactured stress-optic response using PK2 as a linear stress map.

use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::PI;

type Field = [(f64, f64); 2];
const X_POLARIZED: Field = [(1.0, 0.0), (0.0, 0.0)];

fn plate(strain: Mat3, theta: f64) -> impl Fn(Field) -> Field {
    let material =
        Orthotropic::from_engineering(128.0, 64.0, 96.0, 0.0, 0.0, 0.0, 32.0, 40.0, 48.0)
            .expect("valid engineering constants");
    let (s, c) = theta.sin_cos();
    let stress = material
        .pk2_from_strain(&strain, [c, s, 0.0], [-s, c, 0.0])
        .expect("valid material axes");
    assert!(stress.iter().flatten().all(|v| v.is_finite()));

    let d11 = (stress[0][0] - stress[1][1]) / 2.0;
    let d12 = stress[0][1];
    let d = d11.hypot(d12);
    assert!(d.is_finite() && d > 0.0);
    let (sin, cos) = (PI * d / 4.0).sin_cos();
    let a = sin * d11 / d;
    let b = sin * d12 / d;

    move |[(xr, xi), (yr, yi)]| {
        [
            (cos * xr - a * xi - b * yi, cos * xi + a * xr + b * yr),
            (cos * yr - b * xi + a * yi, cos * yi + b * xr - a * yr),
        ]
    }
}

fn check(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn rotated_half_wave_plate_preserves_intensity_and_follows_crossed_law() {
    let u = 2.0 / 128.0;
    let v = -2.0 / 64.0;
    for theta in [0.0, PI / 12.0, PI / 8.0, PI / 4.0] {
        let (s, c) = theta.sin_cos();
        let xy = (u - v) * s * c;
        let strain = [
            [u * c * c + v * s * s, xy, 0.0],
            [xy, u * s * s + v * c * c, 0.0],
            [0.0; 3],
        ];
        let [(xr, xi), (yr, yi)] = plate(strain, theta)(X_POLARIZED);
        let crossed = yr * yr + yi * yi;
        check(crossed, (2.0 * theta).sin().powi(2));
        check(xr * xr + xi * xi + crossed, 1.0);
    }
}

#[test]
fn quarter_wave_plate_order_selects_circular_or_diagonal_polarization() {
    let a = plate(
        [[1.0 / 128.0, 0.0, 0.0], [0.0, -1.0 / 64.0, 0.0], [0.0; 3]],
        0.0,
    );
    let b = plate(
        [[0.0, 1.0 / 64.0, 0.0], [1.0 / 64.0, 0.0, 0.0], [0.0; 3]],
        0.0,
    );

    for ([(xr, xi), (yr, yi)], im, re) in
        [(b(a(X_POLARIZED)), 1.0, 0.0), (a(b(X_POLARIZED)), 0.0, 1.0)]
    {
        check(2.0 * (xr * yi - xi * yr), im);
        check(2.0 * (xr * yr + xi * yi), re);
    }
}
