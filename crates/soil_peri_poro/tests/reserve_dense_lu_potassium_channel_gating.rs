use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn fully_closed_channel_has_expected_laplace_mass_and_conducting_occupancy() {
    for (s, conducting) in [(1.0, 48.0 / 455.0), (4.0, 3.0 / 455.0)] {
        let mut shifted_transpose = vec![0.0; 25];
        for k in 0..5 {
            let up = (2 * (4 - k)) as f64;
            let down = k as f64;
            shifted_transpose[k * 5 + k] = s + up + down;
            if k < 4 {
                shifted_transpose[(k + 1) * 5 + k] = -up;
            }
            if k > 0 {
                shifted_transpose[(k - 1) * 5 + k] = -down;
            }
        }

        let lu = DenseLu::factor(5, shifted_transpose);
        let mut x = [0.0; 5];
        lu.solve_with_scratch(&[1.0, 0.0, 0.0, 0.0, 0.0], &mut [0.0; 5], &mut x);
        assert!(x.iter().all(|p| p.is_finite() && *p >= 0.0), "s={s}: {x:?}");
        assert_close(x.iter().sum(), 1.0 / s);
        assert_close(x[4], conducting);
    }
}

#[test]
fn first_opening_has_expected_moments_from_each_transient_state() {
    // The last diagonal includes the rate 2 into the absorbing open state.
    let minus_t = [
        [8.0, -8.0, 0.0, 0.0],
        [-1.0, 7.0, -6.0, 0.0],
        [0.0, -2.0, 6.0, -4.0],
        [0.0, 0.0, -3.0, 5.0],
    ];
    let lu = DenseLu::factor(4, minus_t.concat());
    let mut scratch = [0.0; 4];
    let mut means = [0.0; 4];
    let mut second = [0.0; 4];
    lu.solve_with_scratch(&[1.0; 4], &mut scratch, &mut means);
    lu.solve_with_scratch(&means.map(|m| 2.0 * m), &mut scratch, &mut second);

    let expected_means = [107.0, 99.0, 87.0, 65.0].map(|n| n / 64.0);
    let expected_second = [
        9113.0 / 2048.0,
        8257.0 / 2048.0,
        21175.0 / 6144.0,
        5067.0 / 2048.0,
    ];
    for k in 0..4 {
        assert_close(means[k], expected_means[k]);
        assert_close(second[k], expected_second[k]);
        let variance = second[k] - means[k] * means[k];
        assert!(
            variance.is_finite() && variance > 0.0,
            "state {k}: {variance}"
        );
    }
    assert!(means.windows(2).all(|pair| pair[0] > pair[1]), "{means:?}");
}
