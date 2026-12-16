use soil_peri_poro::fixed_stress::DenseLu;

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-10,
        "got {actual}, expected {expected}, error {error}"
    );
}

type Constraint = (Vec<(usize, f64)>, f64);

fn solve_kkt(hessian_diag: &[f64], constraints: &[Constraint]) -> Vec<f64> {
    let n = hessian_diag.len();
    let dim = n + constraints.len();
    let mut matrix = vec![0.0; dim * dim];
    let mut rhs = vec![0.0; dim];
    for (i, &h) in hessian_diag.iter().enumerate() {
        matrix[i * dim + i] = h;
    }
    for (i, (terms, value)) in constraints.iter().enumerate() {
        let row = n + i;
        rhs[row] = *value;
        for &(col, coefficient) in terms {
            matrix[row * dim + col] = coefficient;
            matrix[col * dim + row] = coefficient;
        }
    }
    let mut solution = vec![0.0; dim];
    DenseLu::factor(dim, matrix).solve_with_scratch(&rhs, &mut vec![0.0; dim], &mut solution);
    solution.truncate(n);
    solution
}

#[test]
fn scalar_horizon_matches_riccati_policy_and_cost() {
    const N: usize = 6;
    const A: f64 = 1.25;
    let mut h = [2.0; 2 * N + 1];
    h[N] = 6.0;
    h[N + 1..].fill(4.0);
    let mut constraints = vec![(vec![(0, 1.0)], 2.0)];
    for k in 0..N {
        constraints.push((vec![(k + 1, 1.0), (k, -A), (N + 1 + k, -1.0)], 0.0));
    }
    let solution = solve_kkt(&h, &constraints);
    let (x, u) = solution.split_at(N + 1);

    let mut p = [0.0; N + 1];
    p[N] = 3.0;
    for k in (0..N).rev() {
        let next = p[k + 1];
        p[k] = 1.0 + A * A * 2.0 * next / (2.0 + next);
    }
    let mut state = 2.0;
    let mut cost = 0.0;
    check(x[0], state);
    for k in 0..N {
        let control = -A * p[k + 1] * state / (2.0 + p[k + 1]);
        check(u[k], control);
        state = A * state + control;
        check(x[k + 1], state);
        cost += x[k] * x[k] + 2.0 * u[k] * u[k];
    }
    check(cost + 3.0 * x[N] * x[N], 4.0 * p[0]);
}

#[test]
fn double_integrator_matches_minimum_norm_impulses() {
    const N: usize = 5;
    const V: usize = N + 1;
    const U: usize = 2 * V;
    let mut h = [0.0; U + N];
    h[U..].fill(2.0);
    let mut constraints = vec![
        (vec![(0, 1.0)], 0.0),
        (vec![(V, 1.0)], 0.0),
        (vec![(N, 1.0)], 5.0),
        (vec![(V + N, 1.0)], -1.0),
    ];
    for k in 0..N {
        constraints.push((vec![(k + 1, 1.0), (k, -1.0), (V + k, -1.0)], 0.0));
        constraints.push((vec![(V + k + 1, 1.0), (V + k, -1.0), (U + k, -1.0)], 0.0));
    }
    let solution = solve_kkt(&h, &constraints);
    let (x, rest) = solution.split_at(V);
    let (v, u) = rest.split_at(N + 1);

    // sum u = -1 and sum (4-k)u = 5. Centering the weights makes the
    // two moment rows orthogonal; the minimum-norm solution lies in their span.
    let velocity_change = -1.0;
    let mean = velocity_change / N as f64;
    let weights = [2.0, 1.0, 0.0, -1.0, -2.0];
    let slope = (5.0 - 2.0 * velocity_change) / weights.iter().map(|w| w * w).sum::<f64>();
    let expected = [1.2, 0.5, -0.2, -0.9, -1.6];
    check(x[0], 0.0);
    check(v[0], 0.0);
    for k in 0..N {
        check(u[k], mean + slope * weights[k]);
        check(u[k], expected[k]);
        check(x[k + 1], x[k] + v[k]);
        check(v[k + 1], v[k] + u[k]);
    }
    check(x[N], 5.0);
    check(v[N], -1.0);
    check(u.iter().map(|a| a * a).sum(), 5.1);
}
