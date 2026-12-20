use soil_peri_corr::NeoHookean;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 1.0,
};

fn deformation(s: f64, t: f64) -> [[f64; 3]; 3] {
    [[s, 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, 1.0 / (s * t)]]
}

#[test]
fn fixed_voltage_has_two_opposite_crossings() {
    let residual = |s: f64| {
        let p = MATERIAL
            .pk1(&deformation(s, s))
            .expect("PK1 at equibiaxial stretch");
        assert!(p.iter().flatten().all(|v| v.is_finite()), "PK1 at s={s}");
        let r = p[0][0] + p[1][1] - 2.0 * p[2][2] / s.powi(3) - 0.8 * s.powi(3);
        assert!(r.is_finite(), "R({s})={r}");
        r
    };

    for (mut lo, mut hi, expected, direction) in [
        (1.0, 1.25, 1.1247231543392262, 1.0),
        (1.3, 2.0, 1.5141017196658781, -1.0),
    ] {
        assert!(direction * residual(lo) < 0.0);
        assert!(direction * residual(hi) > 0.0);
        for _ in 0..64 {
            let mid = (lo + hi) / 2.0;
            if direction * residual(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let s = (lo + hi) / 2.0;
        assert!(
            (s - expected).abs() < 1e-12,
            "root {s}, expected {expected}"
        );
        assert!((s.powi(-2) - s.powi(-8) - 0.4).abs() < 1e-12, "s={s}");
        assert!(direction * residual(s - 0.001) < 0.0);
        assert!(direction * residual(s + 0.001) > 0.0);
    }
}

#[test]
fn fixed_charge_energy_gap_matches_factored_expression() {
    let q2 = 2.25_f64.powi(3) - 1.0;
    let potential = |s: f64, t: f64| {
        let w = MATERIAL
            .energy(&deformation(s, t))
            .expect("energy at positive stretches");
        assert!(w.is_finite(), "W({s}, {t})={w}");
        let capacitance = (s * t).powi(2);
        w + q2 / (2.0 * capacitance)
    };

    let minimum = potential(1.5, 1.5);
    for (i, (s, t)) in [(1.5, 1.5), (1.0, 2.25), (2.0, 1.5), (0.8, 1.25)]
        .into_iter()
        .enumerate()
    {
        let gap = potential(s, t) - minimum;
        let x = s * t / 2.25;
        let expected =
            (s - t).powi(2) / 2.0 + 2.25 * (x - 1.0).powi(2) * (2.0 * x + 1.0) / (2.0 * x * x);
        assert!(
            (gap - expected).abs() < 1e-12,
            "({s}, {t}): gap {gap}, expected {expected}"
        );
        if i != 0 {
            assert!(gap > 0.0, "({s}, {t}): gap {gap}");
        }
    }
}
