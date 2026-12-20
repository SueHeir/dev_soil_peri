use soil_peri_poro::DenseLu;

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn mixed_inhibition_recovers_both_inhibition_constants() {
    let observations = [
        (1.0, 0.0, 3.0),
        (2.0, 0.0, 24.0 / 5.0),
        (1.0, 4.0, 12.0 / 11.0),
        (2.0, 4.0, 24.0 / 13.0),
    ];
    let rows = observations
        .into_iter()
        .flat_map(|(s, i, _)| [1.0, 1.0 / s, i, i / s])
        .collect();
    let rhs = observations.map(|(_, _, v)| 1.0 / v);
    let mut coefficients = [0.0; 4];
    DenseLu::factor(4, rows).solve_with_scratch(&rhs, &mut [0.0; 4], &mut coefficients);

    let [a, b, c, d] = coefficients;
    check(a, 1.0 / 12.0);
    check(b, 1.0 / 4.0);
    check(c, 1.0 / 48.0);
    check(d, 1.0 / 8.0);

    let vmax = 1.0 / a;
    let km = b / a;
    let ki_competitive = b / d;
    let ki_uncompetitive = a / c;
    check(vmax, 12.0);
    check(km, 3.0);
    check(ki_competitive, 2.0);
    check(ki_uncompetitive, 4.0);

    let (s, i) = (3.0, 2.0);
    let rate = vmax * s / (km * (1.0 + i / ki_competitive) + s * (1.0 + i / ki_uncompetitive));
    check(rate, 24.0 / 7.0);
}

#[test]
fn substrate_inhibition_peaks_at_four() {
    let observations = [(1.0, 96.0 / 25.0), (2.0, 16.0 / 3.0), (8.0, 16.0 / 3.0)];
    let rows = observations
        .into_iter()
        .flat_map(|(s, _)| [1.0, 1.0 / s, s])
        .collect();
    let rhs = observations.map(|(_, v)| 1.0 / v);
    let mut coefficients = [0.0; 3];
    DenseLu::factor(3, rows).solve_with_scratch(&rhs, &mut [0.0; 3], &mut coefficients);

    let [a, b, c] = coefficients;
    check(a, 1.0 / 12.0);
    check(b, 1.0 / 6.0);
    check(c, 1.0 / 96.0);

    let rate = |s: f64| 1.0 / (a + b / s + c * s);
    let derivative = |s: f64| (b / (s * s) - c) * rate(s).powi(2);
    let peak = (b / c).sqrt();
    check(peak, 4.0);
    check(rate(peak), 6.0);
    check(derivative(peak), 0.0);
    let left = derivative(2.0);
    let right = derivative(8.0);
    assert!(left.is_finite() && left > 0.0);
    assert!(right.is_finite() && right < 0.0);
    check(rate(16.0), 96.0 / 25.0);
}
