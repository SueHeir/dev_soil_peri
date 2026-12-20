use soil_peri_poro::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "expected {expected}, got {actual}; absolute error {error}"
    );
}

fn synthetic_power(powers: &[f64], t: f64) -> f64 {
    powers
        .iter()
        .enumerate()
        .map(|(index, &power)| {
            let it = (index + 1) as f64 * t;
            power * (1.0 + it + it * it + it * it * it)
        })
        .sum()
}

#[test]
fn two_elements_cancel_linear_dispersion() {
    let lu = DenseLu::factor(2, vec![1.0, 1.0, 1.0, 2.0]);
    let mut powers = [0.0; 2];
    lu.solve_with_scratch(&[1.0, 0.0], &mut [0.0; 2], &mut powers);

    let [a, b] = powers;
    assert_close(a, 2.0);
    assert_close(b, -1.0);
    assert_close(a + b, 1.0);
    assert_close(a + 2.0 * b, 0.0);
    assert_close(a + 4.0 * b, -2.0);
    assert_close(synthetic_power(&powers, 0.125), 245.0 / 256.0);
    assert_close(synthetic_power(&powers, -0.125), 251.0 / 256.0);
}

#[test]
fn three_elements_cancel_linear_and_quadratic_dispersion() {
    let lu = DenseLu::factor(3, vec![1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 1.0, 4.0, 9.0]);
    let mut powers = [0.0; 3];
    lu.solve_with_scratch(&[1.0, 0.0, 0.0], &mut [0.0; 3], &mut powers);

    let [a, b, c] = powers;
    assert_close(a, 3.0);
    assert_close(b, -3.0);
    assert_close(c, 1.0);
    assert_close(a + b + c, 1.0);
    assert_close(a + 2.0 * b + 3.0 * c, 0.0);
    assert_close(a + 4.0 * b + 9.0 * c, 0.0);
    assert_close(a + 8.0 * b + 27.0 * c, 6.0);
    assert_close(synthetic_power(&powers, 0.125), 259.0 / 256.0);
    assert_close(synthetic_power(&powers, -0.125), 253.0 / 256.0);
}
