use soil_peri_poro::darcy;
use std::array::from_fn;

type Matrix = [[f64; 3]; 3];
const S: [f64; 3] = [1.0, 2.0, 3.0];
const I: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn matrix(entry: impl Fn(usize, usize) -> f64) -> Matrix {
    from_fn(|i| from_fn(|j| entry(i, j)))
}

fn transpose(a: Matrix) -> Matrix {
    matrix(|i, j| a[j][i])
}

fn mul(a: Matrix, b: Matrix) -> Matrix {
    matrix(|i, j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
}

fn add_scaled(a: Matrix, scale: f64, b: Matrix) -> Matrix {
    matrix(|i, j| a[i][j] + scale * b[i][j])
}

fn propagate(m: Matrix, c: Matrix) -> Matrix {
    mul(mul(m, c), transpose(m))
}

fn trace(a: Matrix) -> f64 {
    a[0][0] + a[1][1] + a[2][2]
}

fn inverse(m: Matrix) -> Matrix {
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let adj = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ];
    let det = a * adj[0][0] + b * adj[1][0] + c * adj[2][0];
    assert!(det.is_finite() && det.abs() > 0.0);
    matrix(|r, s| adj[r][s] / det)
}

fn generator() -> Matrix {
    transpose(I.map(|p| {
        let div = [
            darcy::flux_divergence(p[0], &[(6.0, p[1], 2.0, 1.0)]),
            darcy::flux_divergence(p[1], &[(6.0, p[0], 2.0, 1.0), (6.0, p[2], 3.0, 1.0)]),
            darcy::flux_divergence(p[2], &[(6.0, p[1], 3.0, 1.0)]),
        ];
        from_fn(|i| darcy::pressure_rate(S[i], div[i], 1.0, 0.0))
    }))
}

fn equilibrium() -> Matrix {
    matrix(|i, j| I[i][j] / S[i] - 1.0 / 6.0)
}

fn forcing() -> Matrix {
    let mut q = [[0.0; 3]; 3];
    for (i, j, g) in [(0, 1, 3.0), (1, 2, 2.0)] {
        let mut b = [0.0; 3];
        b[i] = 1.0 / S[i];
        b[j] = -1.0 / S[j];
        q = add_scaled(q, 2.0 * g, matrix(|r, s| b[r] * b[s]));
    }
    q
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "got {actual}, expected {expected}, error {error}"
    );
}

#[track_caller]
fn check_matrix(actual: Matrix, expected: Matrix) {
    for i in 0..3 {
        for j in 0..3 {
            check(actual[i][j], expected[i][j]);
        }
    }
}

#[test]
fn fixed_content_covariance_balances_thermal_forcing() {
    let a = generator();
    let c = equilibrium();
    for row in c {
        check((0..3).map(|j| row[j] * S[j]).sum(), 0.0);
    }
    let drift = add_scaled(mul(a, c), 1.0, mul(c, transpose(a)));
    check_matrix(add_scaled(drift, 1.0, forcing()), [[0.0; 3]; 3]);
}

#[test]
fn midpoint_preserves_covariance_and_lag_reciprocity_while_euler_inflates_trace() {
    let a = generator();
    let c = equilibrium();
    let q = forcing();
    let h = 1.0 / 8.0;
    let b = add_scaled(I, -h / 2.0, a);
    let d = add_scaled(I, h / 2.0, a);
    let b_inv = inverse(b);
    let r = mul(b_inv, d);
    check_matrix(add_scaled(propagate(r, c), h, propagate(b_inv, q)), c);
    check_matrix(mul(r, c), mul(c, transpose(r)));

    let euler = add_scaled(I, h, a);
    let next = add_scaled(propagate(euler, c), h, q);
    let increase = trace(next) - trace(c);
    let expected = h * h * trace(propagate(a, c));
    assert!(increase > 0.0 && expected > 0.0);
    check(increase, expected);
}
