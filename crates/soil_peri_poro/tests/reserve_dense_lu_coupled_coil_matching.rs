use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve(r1: f64, r2: f64, load: f64, v: f64, g: f64, x: f64) -> (f64, f64) {
    let rows = [
        [r1, -x, 0.0, -g],
        [x, r1, g, 0.0],
        [0.0, -g, r2, -x],
        [g, 0.0, x, r2],
    ];
    let lu = DenseLu::factor(4, rows.concat());
    let mut currents = [0.0; 4];
    lu.solve_with_scratch(&[v, 0.0, 0.0, 0.0], &mut [0.0; 4], &mut currents);
    assert!(currents.iter().all(|i| i.is_finite()));
    let [re1, im1, re2, im2] = currents;
    let i1_sq = re1 * re1 + im1 * im1;
    let i2_sq = re2 * re2 + im2 * im2;
    check(v * re1, r1 * i1_sq + r2 * i2_sq);
    (load * i2_sq, re1)
}

#[test]
fn resonant_power_peaks_at_reflected_resistance_match() {
    let (r1, v) = (2.0, 8.0);
    for (g, expected) in [(2.0, 3.84), (4.0, 6.0), (8.0, 3.84)] {
        let (power, re1) = solve(r1, 8.0, 6.0, v, g, 0.0);
        check(power, expected);
        if g == 4.0 {
            check(v / re1, 2.0 * r1);
        }
    }
}

#[test]
fn common_reactance_splits_the_power_peak() {
    let peak = 3.0_f64.sqrt();
    for (x, expected) in [
        (-peak, 1.0 / 8.0),
        (peak, 1.0 / 8.0),
        (0.0, 2.0 / 25.0),
        (3.0, 1.0 / 26.0),
    ] {
        let (power, _) = solve(1.0, 1.0, 0.5, 1.0, 2.0, x);
        let denominator = (5.0 - x * x).powi(2) + 4.0 * x * x;
        check(power, 2.0 / denominator);
        check(power, expected);
    }
}
