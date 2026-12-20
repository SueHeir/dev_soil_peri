use soil_peri_poro::DenseLu;

const H: f64 = 0.25;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "got {actual}, expected {expected}"
    );
}

fn midpoint_step(l: f64) -> impl FnMut([f64; 2]) -> [f64; 2] {
    let b = H / 2.0 * ((l - 1.0) / 2.0);
    let c = H / 2.0 * (-(1.0 + l) / 4.0);
    let lu = DenseLu::factor(2, vec![1.0, -b, -c, 1.0]);
    let mut scratch = [0.0; 2];
    move |[x, z]| {
        let mut next = [0.0; 2];
        lu.solve_with_scratch(&[x + b * z, z + c * x], &mut scratch, &mut next);
        assert!(next.iter().all(|v| v.is_finite()));
        next
    }
}

#[test]
fn multipliers_change_type_across_threshold_and_quadratic_form_is_preserved() {
    for l in [0.5, 1.5] {
        let mut step = midpoint_step(l);
        let [a, c] = step([1.0, 0.0]);
        let [b, d] = step([0.0, 1.0]);
        let half_trace = (a + d) / 2.0;
        let det = a * d - b * c;
        let delta = half_trace * half_trace - det;
        check(det, 1.0);

        let lambda_sq = (1.0 - l * l) / 8.0;
        assert!(delta * lambda_sq > 0.0);
        for sign in [-1.0, 1.0] {
            let root = sign * delta.abs().sqrt();
            let t = sign * H * lambda_sq.abs().sqrt() / 2.0;
            let (real, imag) = if delta > 0.0 {
                (half_trace + root, 0.0)
            } else {
                (half_trace, root)
            };
            if l < 1.0 {
                check(real, (1.0 + t) / (1.0 - t));
                check(imag, 0.0);
            } else {
                let denom = 1.0 + t * t;
                check(real, (1.0 - t * t) / denom);
                check(imag, 2.0 * t / denom);
                check(real * real + imag * imag, 1.0);
            }
        }

        let invariant = |[x, z]: [f64; 2]| (1.0 + l) / 4.0 * x * x + (l - 1.0) / 2.0 * z * z;
        let mut u = [1.0, 0.25];
        let initial = invariant(u);
        for _ in 0..16 {
            u = step(u);
            check(invariant(u), initial);
        }
    }
}

#[test]
fn critical_double_unit_multiplier_produces_jordan_shear() {
    let mut step = midpoint_step(1.0);
    for [x0, z0] in [[1.0, 0.0], [0.0, 1.0]] {
        let mut u = [x0, z0];
        for n in 1..=16 {
            u = step(u);
            check(u[0], x0);
            check(u[1], z0 - f64::from(n) * x0 / 8.0);
        }
    }
}
