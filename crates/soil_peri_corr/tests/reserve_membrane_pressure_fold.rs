use soil_peri_corr::NeoHookean;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 1.0,
    mu: 1.0,
};
const PRESSURE: f64 = 0.8;
const THIN: f64 = 0.3929043602383001;
const THICK: f64 = 0.8696637022361913;

fn membrane(t: f64) -> (f64, [[f64; 3]; 3]) {
    assert!(t.is_finite() && t > 0.0);
    let r = ((1.0 - t * t).exp() / t).sqrt();
    assert!(r.is_finite() && r > 0.0);
    (r, [[r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, t]])
}

fn check_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance,
        "expected {expected} within {tolerance}, got {actual}"
    );
}

#[test]
fn two_traction_free_equilibria_at_same_pressure() {
    let residual = |t| {
        let (r, f) = membrane(t);
        let p = MATERIAL.pk1(&f).expect("PK1 on membrane path");
        assert!(p.iter().flatten().all(|x| x.is_finite()));
        check_close(p[2][2], 0.0, 1e-12);
        check_close(p[0][0], p[1][1], 1e-12);
        let value = 2.0 * p[0][0] / (r * r) - PRESSURE;
        assert!(value.is_finite());
        value
    };

    for (mut lo, mut hi, expected_t, expected_r) in [
        (0.3, 0.5, THIN, 2.4349046783585244),
        (0.8, 1.0, THICK, 1.2112669381075283),
    ] {
        let left = residual(lo);
        assert!(left * residual(hi) < 0.0, "no sign change on [{lo}, {hi}]");
        for _ in 0..55 {
            let mid = (lo + hi) / 2.0;
            if left * residual(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t = (lo + hi) / 2.0;
        let (r, f) = membrane(t);
        check_close(t, expected_t, 1e-12);
        check_close(r, expected_r, 1e-12);
        check_close(residual(t), 0.0, 1e-12);
        let sigma = MATERIAL.cauchy(&f).expect("Cauchy stress at equilibrium");
        assert!(sigma.iter().flatten().all(|x| x.is_finite()));
        check_close(2.0 * t * sigma[0][0] / r, PRESSURE, 1e-12);
    }
}

#[test]
fn reduced_potential_has_opposite_curvatures() {
    let potential = |t| {
        let (r, f) = membrane(t);
        let energy = MATERIAL.energy(&f).expect("energy on membrane path");
        let value = energy - PRESSURE * r.powi(3) / 3.0;
        assert!(value.is_finite());
        value
    };

    // At equilibrium the reduced curvature is r² r' d/dt (2/r - 2t²/r³).
    for (t, expected) in [(THIN, -27.703895489034036), (THICK, 8.371661785527317)] {
        let center = potential(t);
        let second = |h: f64| (potential(t + h) - 2.0 * center + potential(t - h)) / (h * h);
        let h = 0.001;
        let full = second(h);
        let half = second(h / 2.0);
        assert!(full.is_finite() && half.is_finite());
        let curvature = (4.0 * half - full) / 3.0;
        check_close(curvature, expected, 1e-6);
        assert!(curvature * expected > 0.0);
    }
}
