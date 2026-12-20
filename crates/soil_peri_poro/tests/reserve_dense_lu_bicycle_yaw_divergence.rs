use soil_peri_poro::DenseLu;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "got {actual}, expected {expected}"
    );
}

#[test]
fn steady_yaw_gain_and_axle_loads() {
    let delta = 0.01;
    for (cf, cr) in [(2.0, 4.0), (4.0, 2.0)] {
        for u in [2.0, 5.0] {
            let rows = [
                [cf / u, cf / u, 1.0, 0.0],
                [cr / u, -cr / u, 0.0, 1.0],
                [0.0, -u, 1.0, 1.0],
                [0.0, 0.0, 1.0, -1.0],
            ];
            let lu = DenseLu::factor(4, rows.concat());
            let mut solution = [0.0; 4];
            lu.solve_with_scratch(&[cf * delta, 0.0, 0.0, 0.0], &mut [0.0; 4], &mut solution);
            let [v, r, ff, fr] = solution;
            check(ff, cf * (delta - (v + r) / u));
            check(fr, cr * (r - v) / u);
            check(ff + fr, u * r);
            check(ff - fr, 0.0);

            let gain = r / delta;
            check(gain, u / (2.0 + 0.5 * (1.0 / cf - 1.0 / cr) * u * u));
            check(ff, u * r / 2.0);
            check(fr, u * r / 2.0);
            // The reversal is algebraic, not a claim that the motion settles there.
            if cf > cr && u > 4.0 {
                assert!(gain < 0.0);
            } else {
                assert!(gain > 0.0);
            }
        }
    }
}

#[test]
fn zero_steering_amplification_straddles_yaw_divergence() {
    let (cf, cr) = (4.0, 2.0);
    let h = 0.1;
    for u in [2.0_f64, 5.0] {
        let a = [
            [-(cf + cr) / u, (cr - cf) / u - u],
            [(cr - cf) / (2.0 * u), -(cf + cr) / (2.0 * u)],
        ];
        let identity = [[1.0, 0.0], [0.0, 1.0]];
        let mut lhs = identity;
        let mut rhs = identity;
        for i in 0..2 {
            for j in 0..2 {
                lhs[i][j] -= h * a[i][j];
                rhs[i][j] += h * a[i][j];
            }
        }

        let lu = DenseLu::factor(2, lhs.concat());
        let mut scratch = [0.0; 2];
        let mut columns = [[0.0; 2]; 2];
        for (j, column) in columns.iter_mut().enumerate() {
            let b = [rhs[0][j], rhs[1][j]];
            lu.solve_with_scratch(&b, &mut scratch, column);
            for (row, target) in lhs.iter().zip(b) {
                check(row[0] * column[0] + row[1] * column[1], target);
            }
        }

        let [[g00, g10], [g01, g11]] = columns;
        let trace = g00 + g11;
        let det = g00 * g11 - g01 * g10;
        let gap = (trace * trace - 4.0 * det).sqrt();
        let roots = [(trace - gap) / 2.0, (trace + gap) / 2.0];
        let pole_gap = (17.0 / (u * u) + 4.0).sqrt();
        for (root, sign) in roots.into_iter().zip([-1.0, 1.0]) {
            let p = (-9.0 / u + sign * pole_gap) / 2.0;
            check(root, (1.0 + h * p) / (1.0 - h * p));
        }
        let radius = roots[0].abs().max(roots[1].abs());
        if u < 4.0 {
            assert!(radius < 1.0);
        } else {
            assert!(radius > 1.0);
        }
    }
}
