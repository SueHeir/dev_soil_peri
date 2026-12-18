use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn stommel_western_intensification_and_reflection() {
    const H: f64 = 1.0 / 8.0;
    const N: usize = 7;
    let solve = |drift: f64| {
        let mut a = vec![0.0; N * N];
        let diffusion = 1.0 / (H * H);
        let advection = drift / (2.0 * H);
        for row in 0..N {
            let diag = row * N + row;
            a[diag] = 2.0 * diffusion;
            if row > 0 {
                a[diag - 1] = -diffusion - advection;
            }
            if row + 1 < N {
                a[diag + 1] = -diffusion + advection;
            }
        }
        let mut psi = [0.0; N];
        DenseLu::factor(N, a).solve_with_scratch(&[1.0; N], &mut [0.0; N], &mut psi);
        psi
    };

    let west = solve(-8.0);
    let east = solve(8.0);
    for i in 1..=N {
        let expected =
            ((1.0 - 3.0_f64.powi(-(i as i32))) / (1.0 - 3.0_f64.powi(-8)) - i as f64 * H) / 8.0;
        assert_close(west[i - 1], expected);
        assert_close(east[N - i], expected);
        if i != 2 {
            assert!(west[1] > west[i - 1], "peak at i=2 must exceed i={i}");
        }
    }
}

#[test]
fn ekman_three_layer_profiles_and_work_balance() {
    let d = [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]];
    let mut a = vec![0.0; 36];
    for (i, row) in d.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            a[i * 6 + j] = value;
            a[(i + 3) * 6 + j + 3] = value;
        }
        a[i * 6 + i + 3] = -1.0;
        a[(i + 3) * 6 + i] = 1.0;
    }

    let lu = DenseLu::factor(6, a);
    let mut scratch = [0.0; 6];
    for (layer, numerators, expected_work) in [
        (0, [12, -3, -4, -26, -14, -5], 12.0 / 41.0),
        (2, [-4, 1, 15, -5, -9, -12], 15.0 / 41.0),
    ] {
        let mut rhs = [0.0; 6];
        rhs[layer] = 1.0;
        let mut solution = [0.0; 6];
        lu.solve_with_scratch(&rhs, &mut scratch, &mut solution);
        for (&actual, numerator) in solution.iter().zip(numerators) {
            assert_close(actual, f64::from(numerator) / 41.0);
        }

        let (u, v) = solution.split_at(3);
        let work = u[layer];
        let dissipation = |w: &[f64]| (w[0] - w[1]).powi(2) + (w[1] - w[2]).powi(2) + w[2].powi(2);
        let loss = dissipation(u) + dissipation(v);
        assert_close(work, expected_work);
        assert_close(loss, expected_work);
        assert_close(work, loss);
    }
}
