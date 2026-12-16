use soil_peri_poro::fixed_stress::DenseLu;

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-10,
        "actual={actual}, expected={expected}, absolute error={error}"
    );
}

#[test]
fn exceptional_point_resolvent_distinguishes_simple_and_double_poles() {
    for z in [-0.5, 0.125, 0.25, 2.0] {
        let lu = DenseLu::factor(2, vec![z - 1.0, 1.0, -1.0, z + 1.0]);
        let mut scratch = [0.0; 2];
        let mut first = [0.0; 2];
        let mut second = [0.0; 2];
        lu.solve_with_scratch(&[1.0, 0.0], &mut scratch, &mut first);
        lu.solve_with_scratch(&[0.0, 1.0], &mut scratch, &mut second);

        let z2 = z * z;
        check(z2 * first[0], z + 1.0);
        check(z2 * first[1], 1.0);
        check(z2 * second[0], -1.0);
        check(z2 * second[1], z - 1.0);

        check(first[0] + second[0], 1.0 / z);
        check(first[1] + second[1], 1.0 / z);
        check(first[0] - 1.0 / z, 1.0 / z2);
        check(first[1], 1.0 / z2);
    }
}

#[test]
fn midpoint_matches_closed_form_and_preserves_quadratic_form_across_transition() {
    for g in [0.6_f64, 1.25] {
        let h = 0.2;
        let lu = DenseLu::factor(2, vec![1.0 - h * g, h, -h, 1.0 + h * g]);
        let mut scratch = [0.0; 2];
        let mut x = [1.0, 0.0];
        let w = (g * g - 1.0).abs().sqrt();

        for n in 1..=8 {
            let rhs = [
                (1.0 + h * g) * x[0] - h * x[1],
                h * x[0] + (1.0 - h * g) * x[1],
            ];
            lu.solve_with_scratch(&rhs, &mut scratch, &mut x);

            let twice_n = 2.0 * f64::from(n);
            let (c, s) = if g < 1.0 {
                let theta = twice_n * (h * w).atan();
                (theta.cos(), theta.sin())
            } else {
                let theta = twice_n * (h * w).atanh();
                (theta.cosh(), theta.sinh())
            };
            let [x1, x2] = x;
            check(x1, c + g * s / w);
            check(x2, s / w);
            check(x1 * x1 - 2.0 * g * x1 * x2 + x2 * x2, 1.0);
        }
    }
}
