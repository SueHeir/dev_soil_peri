use soil_peri_poro::fixed_stress::DenseLu;

const RATES: [(f64, f64); 3] = [(1.0, 1.0), (2.0, 2.0), (3.0, 4.0)];

fn shifted_operator(s: f64, k: f64) -> Vec<f64> {
    let mut a = vec![0.0; 16];
    a[0] = s + k;
    for (i, (b, l)) in RATES.into_iter().enumerate() {
        let row = i + 1;
        a[0] += b;
        a[row] = -l;
        a[4 * row] = -b;
        a[4 * row + row] = s + l;
    }
    a
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "expected {expected}, got {actual}, absolute error {error}"
    );
}

#[test]
fn central_response_and_inventory_balance_with_clearance() {
    for (s, expected) in [(0.5, 30.0 / 107.0), (2.0, 3.0 / 20.0), (5.0, 14.0 / 153.0)] {
        let lu = DenseLu::factor(4, shifted_operator(s, 2.0));
        let mut u = [0.0; 4];
        lu.solve_with_scratch(&[1.0, 0.0, 0.0, 0.0], &mut [0.0; 4], &mut u);
        check(u[0], expected);
        check(s * u.iter().sum::<f64>() + 2.0 * u[0], 1.0);
    }
}

#[test]
fn closed_integrated_deviations_and_resolvent_finite_part() {
    let pi = [4.0, 4.0, 4.0, 3.0].map(|v| v / 15.0);
    let mut a = shifted_operator(0.0, 0.0);
    a[..4].fill(1.0);
    let rhs = [0.0, -pi[1], -pi[2], -pi[3]];
    let mut j = [0.0; 4];
    DenseLu::factor(4, a).solve_with_scratch(&rhs, &mut [0.0; 4], &mut j);

    let expected = [3.0 / 25.0, -11.0 / 75.0, -1.0 / 75.0, 1.0 / 25.0];
    for (value, target) in j.into_iter().zip(expected) {
        check(value, target);
    }
    check(j.iter().sum(), 0.0);
    check(6.0 * j[0] - j[1] - 2.0 * j[2] - 4.0 * j[3], 1.0 - pi[0]);

    let normalization = 1.0 + RATES.iter().map(|&(b, l)| b / l).sum::<f64>();
    let moment = RATES.iter().map(|&(b, l)| b / l.powi(2)).sum::<f64>();
    check(j[0], moment / normalization.powi(2));
}
