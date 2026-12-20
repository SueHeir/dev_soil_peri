//! Manufactured nonmixing unit-length tubes, uniform in current width u.
//! Unit pressure gradient and viscosity make permeability the flux density.

use soil_peri_poro::permeability::{porosity_from_volumetric_strain, PermeabilityLaw};

fn flux(u: f64) -> f64 {
    PermeabilityLaw::KozenyCarman { k0: 0.5, phi0: 0.5 }.eval((u - 1.0) / 2.0)
}

fn transit(u: f64) -> f64 {
    assert!(u > 0.0);
    let phi = porosity_from_volumetric_strain(0.5, (u - 1.0) / 2.0);
    let time = phi / flux(u);
    assert!(time.is_finite() && time > 0.0, "u={u}, time={time}");
    time
}

fn simpson_to_one(a: f64, f: impl Fn(f64) -> f64) -> f64 {
    const PANELS: usize = 8192;
    let h = (1.0 - a) / PANELS as f64;
    let mut sum = f(a) + f(1.0);
    for i in 1..PANELS {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "actual={actual}, expected={expected}, error={error:e}"
    );
}

#[test]
fn step_breakthrough_matches_arrival_root_and_outlet_flux_fraction() {
    fn primitive(x: f64) -> f64 {
        x.powi(3) / 3.0 - x * x / 2.0 + x - x.ln_1p()
    }

    let total = simpson_to_one(0.0, flux);
    for t in [3.0_f64, 7.0, 20.0] {
        let (mut lo, mut hi) = (1.0 / 16.0, 1.0);
        assert!(transit(lo) > t && transit(hi) < t);
        for _ in 0..60 {
            let mid = (lo + hi) / 2.0;
            if transit(mid) > t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let root = (lo + hi) / 2.0;
        let r = 1.0 / t.sqrt();
        check(root, r);
        check(
            simpson_to_one(root, flux) / total,
            1.0 - primitive(r) / primitive(1.0),
        );
    }
}

#[test]
fn pulse_unnormalized_moments_match_cutoffs_and_second_increases() {
    let mut previous = None;
    for a in [0.5_f64, 0.25, 0.125] {
        let first = simpson_to_one(a, |u| flux(u) * transit(u));
        let second = simpson_to_one(a, |u| flux(u) * transit(u).powi(2));
        check(first, 1.0 - a - (2.0 / (1.0 + a)).ln());
        check(second, ((1.0 + a) / (2.0 * a)).ln());
        if let Some(last) = previous {
            assert!(second > last, "a={a}, second={second}, previous={last}");
        }
        previous = Some(second);
    }
}
