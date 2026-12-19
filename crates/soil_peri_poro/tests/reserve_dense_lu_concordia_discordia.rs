use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

fn bisect(mut lo: f64, mut hi: f64, residual: impl Fn(f64) -> f64) -> f64 {
    let left = residual(lo);
    let right = residual(hi);
    assert!(left.is_finite() && right.is_finite());
    assert!(
        (left < 0.0 && right > 0.0) || (left > 0.0 && right < 0.0),
        "not bracketed: f({lo}) = {left}, f({hi}) = {right}"
    );

    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        let value = residual(mid);
        assert!(value.is_finite());
        if value == 0.0 {
            return mid;
        }
        if value.is_sign_positive() == left.is_sign_positive() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

#[test]
fn pb_loss_discordia_recovers_event_ages_and_held_out_midpoint() {
    let lu = DenseLu::factor(2, vec![0.4375, 1.0, 0.8125, 1.0]);
    let mut line = [0.0; 2];
    lu.solve_with_scratch(&[2.46484375, 5.48828125], &mut [0.0; 2], &mut line);
    let [m, b] = line;
    assert!(m.is_finite() && b.is_finite());
    assert_close(m * 0.625 + b, 3.9765625);

    let residual = |x: f64| m * x + b - ((1.0 + x).powi(3) - 1.0);
    let young = bisect(0.0, 0.5, residual);
    let old = bisect(0.75, 1.25, residual);
    assert_close(young.ln_1p(), 1.25_f64.ln());
    assert_close(old.ln_1p(), 2.0_f64.ln());
}

#[test]
fn tera_wasserburg_recovers_common_pb_intercept_age_and_radiogenic_fractions() {
    let lu = DenseLu::factor(2, vec![0.5, 1.0, 1.5, 1.0]);
    let mut line = [0.0; 2];
    lu.solve_with_scratch(&[0.611875, 0.235625], &mut [0.0; 2], &mut line);
    let [m, b] = line;
    assert!(m.is_finite());
    assert_close(b, 0.8);

    let intersection = bisect(1.6, 2.4, |x| {
        let radiogenic = ((1.0 + 1.0 / x).powi(3) - 1.0) * x / 100.0;
        m * x + b - radiogenic
    });
    assert_close((1.0 / intersection).ln_1p(), 1.5_f64.ln());
    assert_close(0.5 / intersection, 0.25);
    assert_close(1.5 / intersection, 0.75);
}
