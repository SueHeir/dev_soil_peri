use soil_peri_poro::darcy::{flux_divergence, pressure_rate};

fn rates([p1, p2]: [f64; 2], compression_rate: f64) -> [f64; 2] {
    let flux1 = flux_divergence(p1, &[(2.0, p2, 1.0, 1.0)]);
    let flux2 = flux_divergence(p2, &[(2.0, p1, 1.0, 1.0)]);
    [
        pressure_rate(1.0, flux1, 1.0, -compression_rate),
        pressure_rate(2.0, flux2, 0.5, -compression_rate),
    ]
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn sealed_patches_conserve_storage_and_relax_after_compression() {
    let dt = 1.0 / 6.0;
    let mut p = rates([0.0, 0.0], 1.0);
    for n in 0..=8 {
        if n > 0 {
            let [dp1, dp2] = rates(p, 0.0);
            p = [p[0] + dt * dp1, p[1] + dt * dp2];
        }
        let [p1, p2] = p;
        check(p1 + 2.0 * p2, 1.5);
        check(p1 + 0.5 * p2, 0.75 + 0.375 * 2.0_f64.powi(-n));
    }
}

#[test]
fn harmonic_response_matches_reference_and_balances_power() {
    type Complex = (f64, f64);

    fn det((a, b): Complex, (c, d): Complex, (e, f): Complex, (g, h): Complex) -> Complex {
        (a * g - b * h - c * e + d * f, a * h + b * g - c * f - d * e)
    }

    fn divide((a, b): Complex, (c, d): Complex) -> Complex {
        let norm = c * c + d * d;
        ((a * c + b * d) / norm, (b * c - a * d) / norm)
    }

    let [a11, a21] = rates([1.0, 0.0], 0.0);
    let [a12, a22] = rates([0.0, 1.0], 0.0);
    let [b1, b2] = rates([0.0, 0.0], 1.0);

    for (w, expected_re, expected_im) in [
        (1.0, 0.7875, 0.1125),
        (3.0, 0.9375, 0.1875),
        (9.0, 1.0875, 0.1125),
    ] {
        // Cramer's rule for (i w I - A) p = i w b.
        let m11 = (-a11, w);
        let m12 = (-a12, 0.0);
        let m21 = (-a21, 0.0);
        let m22 = (-a22, w);
        let r1 = (0.0, w * b1);
        let r2 = (0.0, w * b2);
        let denominator = det(m11, m12, m21, m22);
        let (re1, im1) = divide(det(r1, m12, r2, m22), denominator);
        let (re2, im2) = divide(det(m11, r1, m21, r2), denominator);

        let response_im = im1 + 0.5 * im2;
        check(re1 + 0.5 * re2, expected_re);
        check(response_im, expected_im);
        check(
            w * response_im / 2.0,
            (re1 - re2).powi(2) + (im1 - im2).powi(2),
        );
    }
}
