use soil_peri_poro::fixed_stress::DenseLu;

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve<const N: usize>(lu: &DenseLu, a: &[f64], rhs: [f64; N]) -> [f64; N] {
    let mut x = [0.0; N];
    lu.solve_with_scratch(&rhs, &mut [0.0; N], &mut x);
    assert!(x.iter().all(|v| v.is_finite()));
    for (row, b) in a.as_chunks::<N>().0.iter().zip(rhs) {
        close(row.iter().zip(&x).map(|(c, v)| c * v).sum(), b);
    }
    x
}

#[test]
fn trap_search_has_unit_coefficient_of_variation_only_at_optimal_sample() {
    for (r, expected_variance) in [
        (0.0, 51.0 / 25.0),
        (1.0, 121.0 / 100.0),
        (3.0, 129.0 / 100.0),
    ] {
        let a = [
            [5.0, -5.0, 0.0],
            [-r, 2.0 + 1.0 + r, -1.0],
            [-r, -1.0, 1.0 + r],
        ]
        .concat();
        let lu = DenseLu::factor(3, a.clone());
        let t = solve(&lu, &a, [1.0; 3]);
        let s = solve(&lu, &a, t.map(|v| 2.0 * v));
        let u = solve(&lu, &a, [0.0, t[0] - t[1], t[0] - t[2]]);

        close(t[0], (8.0 + r + 4.0 / (1.0 + r)) / 10.0);
        close(u[0], (1.0 - 4.0 / (1.0 + r).powi(2)) / 10.0);
        let variance = s[0] - t[0].powi(2);
        close(variance, expected_variance);
        let cv = variance.sqrt() / t[0];
        if r == 1.0 {
            close(cv, 1.0);
        } else {
            assert!(cv.is_finite() && (cv - 1.0).abs() > 1e-12);
        }
    }
}

#[test]
fn reset_walk_exit_conditioned_times_mix_to_unconditional_mean() {
    let r = 0.5;
    // Rows correspond to sites 1..=4; the reset at site 2 is a self-jump.
    let a = [
        [2.0 + r, -1.0 - r, 0.0, 0.0],
        [-1.0, 2.0, -1.0, 0.0],
        [0.0, -1.0 - r, 2.0 + r, -1.0],
        [0.0, -r, -1.0, 2.0 + r],
    ]
    .concat();
    let lu = DenseLu::factor(4, a.clone());
    let left = solve(&lu, &a, [1.0, 0.0, 0.0, 0.0]);
    let right = solve(&lu, &a, [0.0, 0.0, 0.0, 1.0]);
    for (i, numerator) in [25.0, 21.0, 17.0, 11.0].into_iter().enumerate() {
        close(left[i], numerator / 31.0);
        close(right[i], 1.0 - numerator / 31.0);
    }

    let left_time = solve(&lu, &a, left)[1] / left[1];
    let right_time = solve(&lu, &a, right)[1] / right[1];
    close(left_time, 4325.0 / 1302.0);
    close(right_time, 1201.0 / 310.0);
    close(left[1] * left_time + right[1] * right_time, 7.0 / 2.0);
}
