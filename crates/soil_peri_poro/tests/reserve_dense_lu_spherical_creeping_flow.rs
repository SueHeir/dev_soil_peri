use soil_peri_poro::fixed_stress::DenseLu;

fn basis(r: f64) -> [f64; 4] {
    [1.0 / r, r, r.powi(2), r.powi(4)]
}

fn derivative(r: f64) -> [f64; 4] {
    [-1.0 / r.powi(2), 1.0, 2.0 * r, 4.0 * r.powi(3)]
}

fn second_derivative(r: f64) -> [f64; 4] {
    [2.0 / r.powi(3), 0.0, 2.0, 12.0 * r.powi(2)]
}

fn solve(rows: [[f64; 4]; 4], rhs: [f64; 4]) -> [f64; 4] {
    let lu = DenseLu::factor(4, rows.concat());
    let mut coefficients = [0.0; 4];
    lu.solve_with_scratch(&rhs, &mut [0.0; 4], &mut coefficients);
    assert!(
        coefficients.iter().all(|x| x.is_finite()),
        "{coefficients:?}"
    );
    coefficients
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn translating_sphere_inside_stationary_shell() {
    let rows = [basis(1.0), derivative(1.0), basis(2.0), derivative(2.0)];
    let [a, b, c, d] = solve(rows, [0.5, 1.0, 0.0, 0.0]);
    check(4.0 * b / 3.0, 124.0 / 17.0);

    let r: f64 = 1.5;
    let f = a / r + b * r + c * r.powi(2) + d * r.powi(4);
    check(2.0 * f / r.powi(2), 611.0 / 1836.0);
}

#[test]
fn unbounded_drop_in_uniform_flow() {
    let q = basis(1.0);
    let dq = derivative(1.0);
    let ddq = second_derivative(1.0);
    let stress = |i: usize| -ddq[i] + 2.0 * dq[i] - 2.0 * q[i];

    // The imposed exterior flow is half the quadratic basis mode.
    let rhs = [-0.5 * q[2], 0.0, -0.5 * dq[2], -0.5 * stress(2)];
    for m in [0.0, 2.0, 5.0] {
        let rows = [
            [q[0], q[1], 0.0, 0.0],
            [0.0, 0.0, q[2], q[3]],
            [dq[0], dq[1], -dq[2], -dq[3]],
            [stress(0), stress(1), -m * stress(2), -m * stress(3)],
        ];
        let [a, b, c, _] = solve(rows, rhs);
        let g_prime = 0.5 * dq[2] + a * dq[0] + b * dq[1];
        let expected_velocity = -1.0 / (2.0 * (1.0 + m));
        check(-4.0 * b / 3.0, (2.0 + 3.0 * m) / (3.0 * (1.0 + m)));
        check(2.0 * c, expected_velocity);
        check(-g_prime, expected_velocity);
    }
}
