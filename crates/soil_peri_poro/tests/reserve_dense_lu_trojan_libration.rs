use soil_peri_poro::DenseLu;

fn check(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-10, "{actual} vs {expected}");
}

fn solve<const N: usize>(lu: &DenseLu, matrix: &[f64], rhs: [f64; N]) -> [f64; N] {
    let mut x = [f64::NAN; N];
    lu.solve_with_scratch(&rhs, &mut [0.0; N], &mut x);
    assert!(x.iter().all(|v| v.is_finite()));
    for (row, b) in matrix.as_chunks::<N>().0.iter().zip(rhs) {
        check(row.iter().zip(x).map(|(a, v)| a * v).sum(), b);
    }
    x
}

// Spatial Jacobian and fixed-position mass derivative of the rotating force.
fn force_derivatives(x: f64, y: f64, mu: f64) -> ([[f64; 2]; 2], [f64; 2]) {
    let mut jac = [[1.0, 0.0], [0.0, 1.0]];
    let mut d_mu = [0.0; 2];
    for (mass, dm, primary) in [(1.0 - mu, -1.0, -mu), (mu, 1.0, 1.0 - mu)] {
        let r = [x - primary, y];
        let r2 = r[0] * r[0] + y * y;
        let inv_cube = 1.0 / (r2 * r2.sqrt());
        for i in 0..2 {
            for j in 0..2 {
                let delta = if i == j { 1.0 } else { 0.0 };
                let h = mass * inv_cube * (3.0 * r[i] * r[j] / r2 - delta);
                jac[i][j] += h;
                // Both primaries move left at unit speed as mu increases.
                if j == 0 {
                    d_mu[i] += h - dm * r[i] * inv_cube;
                }
            }
        }
    }
    (jac, d_mu)
}

#[test]
fn l4_resolvent_trace_and_routh_sign() {
    for (mu, sign) in [(0.02, 1.0), (0.06, -1.0)] {
        let ([[xx, xy], [yx, yy]], _) = force_derivatives(0.5 - mu, 3.0_f64.sqrt() / 2.0, mu);
        let a = [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [xx, xy, 0.0, 2.0],
            [yx, yy, -2.0, 0.0],
        ];
        for s in [1.0_f64, 2.0] {
            let mut shifted = a.into_iter().flatten().map(|v| -v).collect::<Vec<_>>();
            for i in 0..4 {
                shifted[4 * i + i] += s;
            }
            let lu = DenseLu::factor(4, shifted.clone());
            let mut trace = 0.0;
            for j in 0..4 {
                let mut e = [0.0; 4];
                e[j] = 1.0;
                trace += solve(&lu, &shifted, e)[j];
            }
            let constant = 27.0 * mu * (1.0 - mu) / 4.0;
            let base = s.powi(4) + s.powi(2);
            let numerator = 4.0 * s.powi(3) + 2.0 * s;
            check(trace, numerator / (base + constant));
            let recovered = numerator / trace - base;
            check(recovered, constant);
            let discriminant = 1.0 - 4.0 * recovered;
            check(discriminant, 1.0 - 27.0 * mu * (1.0 - mu));
            assert!(
                sign * discriminant > 0.0,
                "mu={mu}, s={s}, D={discriminant}"
            );
        }
    }
}

fn inner_root(mu: f64) -> f64 {
    let force = |x: f64| x - (1.0 - mu) / (x + mu).powi(2) + mu / (1.0 - mu - x).powi(2);
    let (mut lo, mut hi) = (0.25 - mu, 0.75 - mu);
    assert!(force(lo) < 0.0 && force(hi) > 0.0);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        let f = force(mid);
        assert!(f.is_finite());
        if f < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = (lo + hi) / 2.0;
    check(force(root), 0.0);
    root
}

#[test]
fn equal_mass_inner_equilibrium_sensitivity() {
    let (jac, d_mu) = force_derivatives(0.0, 0.0, 0.5);
    let matrix = jac.concat();
    let lu = DenseLu::factor(2, matrix.clone());
    let [dx, dy] = solve(&lu, &matrix, d_mu.map(|v| -v));
    let expected = -24.0 / 17.0;
    check(dx, expected);
    check(dy, 0.0);

    let errors = [0.02, 0.01, 0.005].map(|h| {
        let centered = (inner_root(0.5 + h) - inner_root(0.5 - h)) / (2.0 * h);
        (centered - expected).abs()
    });
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            (3.9..=4.1).contains(&ratio),
            "ratio={ratio}, errors={errors:?}"
        );
    }
}
