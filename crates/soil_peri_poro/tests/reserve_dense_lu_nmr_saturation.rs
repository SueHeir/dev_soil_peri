use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "expected {expected}, got {actual} (absolute error {error})"
    );
}

#[test]
fn continuous_wave_bloch_lorentzian_and_dispersion() {
    let solve = |d: f64| {
        let lu = DenseLu::factor(3, vec![2.0, -d, 0.0, d, 2.0, -2.0, 0.0, 2.0, 1.0]);
        let mut state = [0.0; 3];
        lu.solve_with_scratch(&[0.0, 0.0, 1.0], &mut [0.0; 3], &mut state);

        let [x, y, z] = state;
        let absorption = 4.0 / (12.0 + d * d);
        assert_close(x, d * absorption / 2.0);
        assert_close(y, absorption);
        assert_close(z, 1.0 - 2.0 * absorption);
        (x, y)
    };

    let (_, peak) = solve(0.0);
    let half_width = 12.0_f64.sqrt();
    let (left_x, left_y) = solve(-half_width);
    let (right_x, right_y) = solve(half_width);
    assert_close(left_y, peak / 2.0);
    assert_close(right_y, peak / 2.0);
    assert!(left_x < 0.0 && right_x > 0.0);
    assert!(solve(-2.0).0 < 0.0 && solve(2.0).0 > 0.0);
}

#[test]
fn spoiled_pulse_ernst_angle_has_unique_sampled_maximum() {
    let e = 3.0 / 5.0;
    let signal = |c: f64, s: f64, expected_transverse: f64, expected_longitudinal: f64| {
        let lu = DenseLu::factor(2, vec![1.0, -s * e, 0.0, 1.0 - c * e]);
        let rhs = [(1.0 - e) * s, (1.0 - e) * c];
        let mut state = [0.0; 2];
        lu.solve_with_scratch(&rhs, &mut [0.0; 2], &mut state);
        let [transverse, longitudinal] = state;
        assert_close(transverse, expected_transverse);
        assert_close(longitudinal, expected_longitudinal);
        transverse
    };

    let ernst = signal(e, 4.0 / 5.0, 1.0 / 2.0, 3.0 / 8.0);
    let smaller_angle = signal(4.0 / 5.0, 3.0 / 5.0, 6.0 / 13.0, 8.0 / 13.0);
    let right_angle = signal(0.0, 1.0, 2.0 / 5.0, 0.0);
    assert!(ernst > smaller_angle && ernst > right_angle);
}
