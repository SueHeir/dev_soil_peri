use soil_peri_poro::fixed_stress::DenseLu;

fn check(x: f64, quantity: &str, actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "x={x}: {quantity} was {actual}, expected {expected}"
    );
}

fn solve(m: f64, x: f64, shift: f64, rhs: [f64; 2]) -> [f64; 2] {
    let detuning = (x + m) / 2.0;
    let coupling = (4.0 - m * m).sqrt() / 2.0;
    let h = [-0.25 + detuning, coupling, coupling, -0.25 - detuning];
    let a = [shift - h[0], -h[1], -h[2], shift - h[3]];
    let lu = DenseLu::factor(2, a.to_vec());
    let mut y = [0.0; 2];
    lu.solve_with_scratch(&rhs, &mut [0.0; 2], &mut y);
    assert!(y.iter().all(|z| z.is_finite()), "m={m}, x={x}: {y:?}");
    for (row, b) in a.as_chunks::<2>().0.iter().zip(rhs) {
        check(x, "residual", row[0] * y[0] + row[1] * y[1] - b, 0.0);
    }
    y
}

#[test]
fn minus_one_conversion_profile() {
    let width = 3.0_f64.sqrt();
    for x in [-1.0, 0.0, 1.0, 2.0, 3.0, 1.0 - width, 1.0 + width] {
        let [up, down] = solve(-1.0, x, -0.25, [1.0, 0.0]);
        let norm_sq = up * up + down * down;
        let intensity = down * down / norm_sq;
        let denominator = (x - 1.0).powi(2) + 3.0;
        check(x, "squared norm", norm_sq, 4.0 / denominator);
        check(x, "converted intensity", intensity, 3.0 / denominator);
        if x == 1.0 {
            assert_eq!(intensity, 1.0);
        } else if x == 1.0 - width || x == 1.0 + width {
            check(x, "half maximum", intensity, 0.5);
        }
    }
}

#[test]
fn plus_one_lowering_spectral_moments() {
    let v = [3.0_f64.sqrt() / 2.0, 0.5];
    for x in [0.0, -4.0, 2.0] {
        let y = solve(1.0, x, 3.0, v);
        let d = (4.0 + 2.0 * x + x * x).sqrt();
        let upper = -0.25 + d / 2.0;
        let lower = -0.25 - d / 2.0;
        let w = 0.5 + (4.0 + x) / (4.0 * d);
        if x == 0.0 {
            check(x, "dark lower branch", 1.0 - w, 0.0);
        } else if x == -4.0 {
            check(x, "equal weights", w, 0.5);
        }
        let moment = |k| w / (3.0 - upper).powi(k) + (1.0 - w) / (3.0 - lower).powi(k);
        check(x, "projection", v[0] * y[0] + v[1] * y[1], moment(1));
        check(x, "squared norm", y[0] * y[0] + y[1] * y[1], moment(2));
    }
}
