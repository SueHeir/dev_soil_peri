use soil_peri_poro::fixed_stress::DenseLu;

fn weights<const N: usize>(nodes: [f64; N]) -> [f64; N] {
    let mut matrix = Vec::with_capacity(N * N);
    for k in 0..N {
        matrix.extend(nodes.map(|x| x.powi(k as i32)));
    }
    let mut rhs = [0.0; N];
    rhs[1] = 1.0;
    let mut a = [0.0; N];
    DenseLu::factor(N, matrix).solve_with_scratch(&rhs, &mut [0.0; N], &mut a);
    a
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    let left = f(lo);
    let right = f(hi);
    assert!(left.is_finite() && right.is_finite());
    assert!((left < 0.0 && right > 0.0) || (left > 0.0 && right < 0.0));
    for _ in 0..55 {
        let mid = (lo + hi) / 2.0;
        let value = f(mid);
        assert!(value.is_finite());
        if value == 0.0 {
            lo = mid;
            hi = mid;
        } else if value.signum() == left.signum() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

#[test]
fn variable_step_bdf2_parasitic_root_and_cubic_moment() {
    let nodes = |r: f64| [0.0, -1.0, -1.0 - 1.0 / r];
    for (r, root, moment) in [
        (0.5, 1.0 / 8.0, -3.0),
        (2.0, 4.0 / 5.0, -1.5),
        (3.0, 9.0 / 7.0, -4.0 / 3.0),
    ] {
        let x = nodes(r);
        let a = weights(x);
        check(a[2] / a[0], root);
        check(a.iter().zip(x).map(|(w, t)| w * t.powi(3)).sum(), moment);
    }
    let threshold = bisect(2.0, 3.0, |r| {
        let a = weights(nodes(r));
        a[2] / a[0] - 1.0
    });
    check(threshold, 1.0 + 2.0_f64.sqrt());
}

#[test]
fn bdf3_stability_wedge_tangency() {
    let a = weights([0.0, -1.0, -2.0, -3.0]);
    let boundary = |c: f64| {
        let theta = c.acos();
        let (mut re, mut im, mut dre, mut dim) = (0.0, 0.0, 0.0, 0.0);
        for (j, &w) in a.iter().enumerate() {
            let j = j as f64;
            let (sin, cos) = (j * theta).sin_cos();
            re += w * cos;
            im -= w * sin;
            dre -= j * w * sin;
            dim -= j * w * cos;
        }
        (re, im, re * dim - im * dre)
    };
    let c = bisect(0.3, 0.9, |c| boundary(c).2);
    let exact: f64 = 13.0 / 22.0;
    check(c, exact);
    let (re, im, residual) = boundary(c);
    check(residual, 0.0);
    assert!(re < 0.0 && im > 0.0);
    check(3.0 * re, (1.0 - exact).powi(2) * (1.0 - 4.0 * exact));
    check(
        3.0 * im,
        (1.0 - exact * exact).sqrt() * (8.0 - 9.0 * exact + 4.0 * exact * exact),
    );
    check(im.atan2(-re).to_degrees(), 86.03236686021164);
}
