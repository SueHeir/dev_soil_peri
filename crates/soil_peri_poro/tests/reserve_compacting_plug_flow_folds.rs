use soil_peri_poro::PermeabilityLaw;

// Unit area, viscosity and reference length; imposed strain -p shortens the plug to 1-p.
fn flow(law: &PermeabilityLaw, p: f64) -> f64 {
    let q = p * law.eval(-p) / (1.0 - p);
    assert!(q.is_finite(), "nonfinite flow at p={p}");
    q
}

#[test]
fn kozeny_carman_flow_peaks_then_falls_to_zero_at_closure() {
    let phi0 = 5.0 / 12.0;
    let law = PermeabilityLaw::KozenyCarman { k0: 1.0, phi0 };
    let q = |p| flow(&law, p);
    let (mut lo, mut hi) = (0.0, phi0);
    for _ in 0..64 {
        let third = (hi - lo) / 3.0;
        let (left, right) = (lo + third, hi - third);
        if q(left) < q(right) {
            lo = left;
        } else {
            hi = right;
        }
    }
    let peak = (lo + hi) / 2.0;
    let height = q(peak);
    assert!((peak - 1.0 / 8.0).abs() <= 1e-8, "peak at {peak}");
    assert!((height - 7.0 / 125.0).abs() <= 1e-12, "height={height}");

    let mut previous = q(0.0);
    for i in 1..=50 {
        let current = q(f64::from(i) / 120.0);
        if i <= 15 {
            assert!(current > previous, "expected increasing flow at i={i}");
        } else {
            assert!(current < previous, "expected decreasing flow at i={i}");
        }
        previous = current;
    }
    assert_eq!(previous, 0.0);
}

#[test]
fn exponential_flow_has_two_restoring_equilibria_and_one_repelling() {
    let law = PermeabilityLaw::Exponential {
        k0: 1.0,
        beta: 16.0 / 3.0,
    };
    let residual = |p| 0.07 - flow(&law, p);
    for (mut lo, mut hi, expected, restoring) in [
        (0.0, 0.25, 0.1138378593948356, true),
        (0.25, 0.75, 0.4944443417396733, false),
        (0.75, 0.95, 0.889312953064411, true),
    ] {
        let left = residual(lo);
        assert!(left * residual(hi) < 0.0, "no sign change on [{lo}, {hi}]");
        for _ in 0..64 {
            let mid = (lo + hi) / 2.0;
            if left * residual(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let root = (lo + hi) / 2.0;
        assert!(
            (root - expected).abs() <= 1e-12,
            "root={root}, expected={expected}"
        );
        let below = residual(root - 0.001);
        let above = residual(root + 0.001);
        if restoring {
            assert!(below > 0.0 && above < 0.0, "expected restoring at {root}");
        } else {
            assert!(below < 0.0 && above > 0.0, "expected repelling at {root}");
        }
    }
}
