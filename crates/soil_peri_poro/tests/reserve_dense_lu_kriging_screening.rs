use soil_peri_poro::fixed_stress::DenseLu;

const SITES: [f64; 4] = [5.0, 0.0, 9.0, 2.0];

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn krige(target: f64) -> ([f64; 4], f64, f64) {
    let mut matrix = vec![1.0; 25];
    matrix[24] = 0.0;
    let mut rhs = [1.0; 5];
    for (i, x) in SITES.into_iter().enumerate() {
        for (j, y) in SITES.into_iter().enumerate() {
            matrix[5 * i + j] = (x - y).abs();
        }
        rhs[i] = (x - target).abs();
    }

    let mut solution = [f64::NAN; 5];
    DenseLu::factor(5, matrix).solve_with_scratch(&rhs, &mut [0.0; 5], &mut solution);
    let [a, b, c, d, multiplier] = solution;
    let weights = [a, b, c, d];
    let variance = weights
        .iter()
        .zip(rhs)
        .map(|(w, gamma)| w * gamma)
        .sum::<f64>()
        + multiplier;
    (weights, multiplier, variance)
}

#[test]
fn bracketing_sites_screen_distant_observations() {
    let ([w5, w0, w9, w2], multiplier, variance) = krige(3.0);
    assert_close(w2, 2.0 / 3.0);
    assert_close(w5, 1.0 / 3.0);
    assert_close(w0, 0.0);
    assert_close(w9, 0.0);
    assert_close(multiplier, 0.0);
    assert_close(variance, 4.0 / 3.0);
}

#[test]
fn extrapolation_uses_last_site_and_matches_brownian_covariance() {
    let target = 12.0;
    let (weights, multiplier, variance) = krige(target);
    for (weight, expected) in weights.into_iter().zip([0.0, 0.0, 1.0, 0.0]) {
        assert_close(weight, expected);
    }
    assert_close(multiplier, 3.0);
    assert_close(variance, 6.0);

    let error_terms = SITES.into_iter().zip(weights).chain([(target, -1.0)]);
    let mut covariance_variance = 0.0;
    for (x, a) in error_terms.clone() {
        for (y, b) in error_terms.clone() {
            covariance_variance += a * b * 2.0 * x.min(y);
        }
    }
    assert_close(covariance_variance, 6.0);
    assert_close(variance, covariance_variance);
}
