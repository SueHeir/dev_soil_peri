use soil_peri_corr::shape::deformation_gradient;
use std::f64::consts::TAU;

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn wrapped_curl_splits_signed_burgers_charge_between_four_corners() {
    let xi = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];

    for sign in [1.0, -1.0] {
        let u = |x: f64, y: f64| sign * (y - 0.5).atan2(x - 0.5) / TAU;
        let g = |i: i32, j: i32| {
            let (x, y) = (f64::from(i), f64::from(j));
            let bonds = xi.map(|[dx, dy, dz]| {
                let d = u(x + dx, y + dy) - u(x, y);
                [dx, dy, dz + (d - d.round())]
            });
            let f = deformation_gradient(&xi, &bonds, &[1.0; 6], &[1.0; 6])
                .expect("Cartesian bonds span three dimensions");
            assert!(f.iter().flatten().all(|v| v.is_finite()));
            [f[2][0], f[2][1]]
        };

        let mut total = 0.0;
        for i in -3..=3 {
            for j in -3..=3 {
                let dx_gy = (g(i + 1, j)[1] - g(i - 1, j)[1]) / 2.0;
                let dy_gx = (g(i, j + 1)[0] - g(i, j - 1)[0]) / 2.0;
                let curl = dx_gy - dy_gx;
                let corner = (0..=1).contains(&i) && (0..=1).contains(&j);
                assert_close(curl, if corner { sign / 4.0 } else { 0.0 });
                total += curl;
            }
        }
        assert_close(total, sign);
    }
}

#[test]
fn diagonal_slip_has_signed_weighted_projection_and_residuals() {
    let xi = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let omega = [1.0, 2.0, 2.0, 1.0];
    let vol = [1.0, 1.0, 2.0, 1.0];

    for s in [1.0, -1.0] {
        let mut y = xi.map(|[a, b, c]| [a, b, c + a / 8.0 - b / 4.0]);
        y[2][2] += s;
        let f = deformation_gradient(&xi, &y, &omega, &vol)
            .expect("weighted bonds span three dimensions");
        assert!(f.iter().flatten().all(|v| v.is_finite()));
        let [fx, fy, fz] = f[2];
        assert_close(fx, 1.0 / 8.0 + 4.0 * s / 7.0);
        assert_close(fy, -1.0 / 4.0 + 2.0 * s / 7.0);
        assert_close(fz, 1.0);

        let expected = [-4.0 * s / 7.0, -2.0 * s / 7.0, s / 7.0, 0.0];
        let mut weighted_sum = 0.0;
        for (k, [a, b, c]) in xi.iter().copied().enumerate() {
            let residual = y[k][2] - (fx * a + fy * b + fz * c);
            assert_close(residual, expected[k]);
            weighted_sum += omega[k] * vol[k] * residual * residual;
        }
        assert_close(weighted_sum, 4.0 / 7.0);
    }
}
