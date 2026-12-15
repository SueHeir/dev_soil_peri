use soil_peri_poro::darcy;
use std::f64::consts::LN_2;

type Field = [f64; 3];
const STORAGE: Field = [1.0, 2.0, 4.0];

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn weighted_sum(field: Field) -> f64 {
    (0..3).map(|i| STORAGE[i] * field[i]).sum()
}

fn checked_rates(field: Field, expected: Field) -> Field {
    let mut families = [Vec::new(), Vec::new(), Vec::new()];
    for (i, j, length, conductance) in [(0, 1, 1.0, 2.0), (1, 2, 2.0, 3.0), (0, 2, 3.0, 1.0)] {
        let mobility = length * conductance;
        families[i].push((mobility, field[j], length, 1.0));
        families[j].push((mobility, field[i], length, 1.0));
    }

    let rates = std::array::from_fn(|i| {
        let div = darcy::flux_divergence(field[i], &families[i]);
        let rate = darcy::pressure_rate(STORAGE[i], div, 1.0, 0.0);
        assert_close(rate, expected[i]);
        rate
    });
    assert_close(weighted_sum(rates), 0.0);
    rates
}

fn entropy_rate(p: Field, q: Field, dp: Field, dq: Field) -> (f64, f64) {
    assert_close(weighted_sum(p), weighted_sum(q));
    let mut dh = 0.0;
    let mut reference_term = 0.0;
    for i in 0..3 {
        assert!(p[i] > 0.0 && q[i] > 0.0);
        let ratio = p[i] / q[i];
        reference_term -= STORAGE[i] * ratio * dq[i];
        dh += STORAGE[i] * (dp[i] * ratio.ln() - ratio * dq[i]);
    }
    (dh, reference_term)
}

#[test]
fn relative_entropy_contracts_against_stationary_reference() {
    let p = [1.0, 4.0, 8.0];
    let q = [41.0 / 7.0; 3];
    let dp = checked_rates(p, [13.0, 3.0, -19.0 / 4.0]);
    let dq = checked_rates(q, [0.0; 3]);
    let (dh, reference_term) = entropy_rate(p, q, dp, dq);
    assert_close(reference_term, 0.0);
    assert_close(dh, -45.0 * LN_2);
}

#[test]
fn relative_entropy_contracts_against_moving_reference() {
    let p = [2.0, 1.0, 2.0];
    let q = [4.0, 2.0, 1.0];
    let dp = checked_rates(p, [-2.0, 5.0 / 2.0, -3.0 / 4.0]);
    let dq = checked_rates(q, [-7.0, 1.0 / 2.0, 3.0 / 2.0]);
    let (dh, reference_term) = entropy_rate(p, q, dp, dq);
    assert_close(reference_term, -9.0);
    assert_close(dh, -6.0 * LN_2 - 9.0);
}
