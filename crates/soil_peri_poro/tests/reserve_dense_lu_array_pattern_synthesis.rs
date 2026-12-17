use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::PI;

fn cosine_row(u: f64) -> [f64; 4] {
    [
        1.0,
        2.0 * u.cos(),
        2.0 * (2.0 * u).cos(),
        2.0 * (3.0 * u).cos(),
    ]
}

fn synthesize(rows: [[f64; 4]; 4], rhs: [f64; 4]) -> [f64; 4] {
    let lu = DenseLu::factor(4, rows.concat());
    let mut weights = [0.0; 4];
    lu.solve_with_scratch(&rhs, &mut [0.0; 4], &mut weights);
    weights
}

fn pattern(w: &[f64; 4], u: f64) -> f64 {
    w[0] + 2.0 * (1..=3).map(|k| w[k] * (k as f64 * u).cos()).sum::<f64>()
}

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "actual={actual}, expected={expected}, error={error:e}"
    );
}

fn check_grid(w: &[f64; 4], expected: impl Fn(f64) -> f64) {
    for i in 0..=256 {
        let u = f64::from(i) * PI / 256.0;
        check(pattern(w, u), expected(u));
    }
}

#[test]
fn dolph_chebyshev_matches_sixth_degree_polynomial_and_nulls() {
    const RIPPLE: f64 = 128.0 / 4097.0;
    let mut rows = [cosine_row(0.0); 4];
    for (j, row) in rows.iter_mut().enumerate().skip(1) {
        let u = 2.0 * ((j as f64 * PI / 6.0).cos() / 1.25).acos();
        *row = cosine_row(u);
    }
    let w = synthesize(rows, [1.0, -RIPPLE, RIPPLE, -RIPPLE]);
    check_grid(&w, |u| {
        let x = 1.25 * (u / 2.0).cos();
        (32.0 * x.powi(6) - 48.0 * x.powi(4) + 18.0 * x.powi(2) - 1.0) * RIPPLE
    });
    for j in 1..=3 {
        let u = 2.0 * ((f64::from(2 * j - 1) * PI / 12.0).cos() / 1.25).acos();
        check(pattern(&w, u), 0.0);
    }
}

#[test]
fn sixth_order_null_at_pi_gives_binomial_weights_and_mean_square() {
    let at_pi = cosine_row(PI);
    let second = std::array::from_fn(|k| -(k as f64).powi(2) * at_pi[k]);
    let fourth = std::array::from_fn(|k| (k as f64).powi(4) * at_pi[k]);
    let w = synthesize(
        [cosine_row(0.0), at_pi, second, fourth],
        [1.0, 0.0, 0.0, 0.0],
    );
    for (weight, numerator) in w.iter().zip([20.0, 15.0, 6.0, 1.0]) {
        check(*weight, numerator / 64.0);
    }
    check_grid(&w, |u| (u / 2.0).cos().powi(6));
    let mean_square = (0..32)
        .map(|i| pattern(&w, 2.0 * PI * f64::from(i) / 32.0).powi(2))
        .sum::<f64>()
        / 32.0;
    check(mean_square, 924.0 / 4096.0);
}
