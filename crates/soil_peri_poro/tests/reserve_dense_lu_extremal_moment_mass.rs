use soil_peri_poro::fixed_stress::DenseLu;

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve(matrix: Vec<f64>, rhs: &[f64]) -> Vec<f64> {
    let n = rhs.len();
    let mut result = vec![0.0; n];
    DenseLu::factor(n, matrix).solve_with_scratch(rhs, &mut vec![0.0; n], &mut result);
    assert!(result.iter().all(|x| x.is_finite()));
    result
}

fn matching_weights(nodes: &[f64], moments: &[f64; 5]) -> Vec<f64> {
    let n = nodes.len();
    let matrix = (0..n)
        .flat_map(|k| nodes.iter().map(move |x| x.powi(k as i32)))
        .collect();
    let weights = solve(matrix, &moments[..n]);
    assert!(weights.iter().all(|&w| w > 0.0));
    for (k, &moment) in moments.iter().enumerate() {
        close(
            nodes
                .iter()
                .zip(&weights)
                .map(|(x, w)| w * x.powi(k as i32))
                .sum(),
            moment,
        );
    }
    weights
}

#[test]
fn uniform_moments_maximize_mass_at_zero() {
    let m = [1.0, 0.0, 1.0 / 3.0, 0.0, 1.0 / 5.0];
    let hankel = m.windows(3).flatten().copied().collect();
    let c = solve(hankel, &[1.0, 0.0, 0.0]);
    assert_ne!(c[0], 0.0);
    let q = c.iter().map(|x| x / c[0]).collect::<Vec<_>>();
    close(q[0], 1.0);
    let radius = (3.0_f64 / 5.0).sqrt();
    let disc = (q[1] * q[1] - 4.0 * q[2] * q[0]).sqrt();
    assert!(q[2] < 0.0);
    close((-q[1] + disc) / (2.0 * q[2]), -radius);
    close((-q[1] - disc) / (2.0 * q[2]), radius);

    // Q² dominates the indicator of zero everywhere. Its degree-four expectation
    // is fixed by the moments, and the three atoms attain equality pointwise.
    let mut expectation = 0.0;
    for (i, a) in q.iter().enumerate() {
        for (j, b) in q.iter().enumerate() {
            expectation += a * b * m[i + j];
        }
    }
    close(expectation, 4.0 / 9.0);
    let weights = matching_weights(&[-radius, 0.0, radius], &m);
    close(weights[1], 4.0 / 9.0);
}

#[test]
fn normal_moments_maximize_two_sided_tail_at_two() {
    let m = [1.0, 0.0, 1.0, 0.0, 3.0];
    let t = 1.0 / 3.0;
    let rows = [[1.0, t, t * t], [0.0, 1.0, 2.0 * t], [1.0, 4.0, 16.0]];
    let r = solve(rows.concat(), &[0.0, 0.0, 1.0]);
    let value = |y: f64| r[0] + y * (r[1] + y * r[2]);
    let derivative = |y: f64| r[1] + 2.0 * y * r[2];
    close(value(t), 0.0);
    close(derivative(t), 0.0);
    close(value(4.0), 1.0);
    assert!(r[2] > 0.0);
    assert!(derivative(4.0).is_finite() && derivative(4.0) > 0.0);

    // The double root and positive curvature give R >= 0, and R increases
    // from 1 for y >= 4. Thus R(X²) bounds the tail indicator for every law
    // with these moments, with equality at all four atoms below.
    close(r[0] * m[0] + r[1] * m[2] + r[2] * m[4], 2.0 / 11.0);
    let inner = t.sqrt();
    let weights = matching_weights(&[-2.0, -inner, inner, 2.0], &m);
    close(weights[0] + weights[3], 2.0 / 11.0);
}
