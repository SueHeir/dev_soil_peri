use soil_peri_poro::fixed_stress::DenseLu;

fn row(t: f64, order: usize) -> [f64; 6] {
    std::array::from_fn(|degree| {
        if degree < order {
            return 0.0;
        }
        let scale: usize = (0..order).map(|i| degree - i).product();
        scale as f64 * t.powi((degree - order) as i32)
    })
}

fn derivative(c: &[f64], t: f64, order: usize) -> f64 {
    assert_eq!(c.len(), 6);
    c.iter().zip(row(t, order)).map(|(a, b)| a * b).sum()
}

fn jerk_energy(c: &[f64]) -> f64 {
    let offset = 0.5 * (3.0_f64 / 5.0).sqrt();
    [
        (0.5 - offset, 5.0 / 18.0),
        (0.5, 4.0 / 9.0),
        (0.5 + offset, 5.0 / 18.0),
    ]
    .into_iter()
    .map(|(t, weight)| weight * derivative(c, t, 3).powi(2))
    .sum()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= tolerance,
        "got {actual}, expected {expected}, error {error} exceeds {tolerance}"
    );
}

#[test]
fn rest_to_rest_quintic() {
    let mut matrix = Vec::new();
    for t in [0.0, 1.0] {
        for order in 0..=2 {
            matrix.extend(row(t, order));
        }
    }
    let mut c = [0.0; 6];
    DenseLu::factor(6, matrix).solve_with_scratch(
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        &mut [0.0; 6],
        &mut c,
    );

    for (actual, expected) in c.into_iter().zip([0.0, 0.0, 0.0, 10.0, -15.0, 6.0]) {
        close(actual, expected, 1e-11);
    }
    // The expected velocity 30 t²(1-t)² peaks at the midpoint.
    close(derivative(&c, 0.5, 1), 15.0 / 8.0, 1e-11);
    close(derivative(&c, 0.5, 2), 0.0, 1e-11);
    close(jerk_energy(&c), 720.0, 1e-9);
}

#[test]
fn free_waypoint_with_continuous_derivatives() {
    let mut matrix = Vec::new();
    let zero = [0.0; 6];
    for order in 0..=2 {
        matrix.extend(row(0.0, order));
        matrix.extend(zero);
        matrix.extend(zero);
        matrix.extend(row(1.0, order));
    }
    matrix.extend(row(1.0, 0));
    matrix.extend(zero);
    matrix.extend(zero);
    matrix.extend(row(0.0, 0));
    for order in 1..=4 {
        matrix.extend(row(1.0, order));
        matrix.extend(row(0.0, order).map(|v| -v));
    }
    let mut rhs = [0.0; 12];
    rhs[6] = 1.0;
    rhs[7] = 1.0;
    let mut c = [0.0; 12];
    DenseLu::factor(12, matrix).solve_with_scratch(&rhs, &mut [0.0; 12], &mut c);
    let (first, second) = c.split_at(6);

    let forward = [0.0, 0.0, 0.0, 20.0 / 3.0, -25.0 / 3.0, 8.0 / 3.0];
    let reversed = [1.0, 0.0, -10.0 / 3.0, 0.0, 5.0, -8.0 / 3.0];
    for (actual, expected) in c.into_iter().zip(forward.into_iter().chain(reversed)) {
        close(actual, expected, 1e-11);
    }
    for order in 1..=4 {
        close(
            derivative(first, 1.0, order),
            derivative(second, 0.0, order),
            1e-11,
        );
    }
    close(derivative(first, 1.0, 2), -20.0 / 3.0, 1e-11);
    let energy = jerk_energy(first) + jerk_energy(second);
    close(energy, 640.0, 1e-9);
    assert!(energy < 2.0 * 720.0);
}
