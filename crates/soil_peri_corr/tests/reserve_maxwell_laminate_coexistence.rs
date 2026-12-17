use soil_peri_corr::NeoHookean;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 10.0,
    mu: 1.0,
};
const T: f64 = 11.517013225431604;
const A: f64 = 0.4589763272166547;
const B: f64 = 6.812209459175678;

fn deformation(s: f64) -> [[f64; 3]; 3] {
    [[s, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
}

fn check(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} within {tolerance:e}, got {actual}"
    );
}

fn residual(s: f64) -> f64 {
    let p = MATERIAL.pk1(&deformation(s)).expect("expected PK1 stress");
    assert!(
        p.iter().flatten().all(|x| x.is_finite()),
        "nonfinite PK1 at s={s}"
    );
    p[0][0] - T
}

fn bisect(mut lo: f64, mut hi: f64) -> f64 {
    let left = residual(lo);
    let right = residual(hi);
    assert!(
        left * right < 0.0,
        "not bracketed on [{lo}, {hi}]: {left}, {right}"
    );
    for _ in 0..55 {
        let mid = 0.5 * (lo + hi);
        let value = residual(mid);
        if value == 0.0 {
            lo = mid;
            hi = mid;
        } else if value.is_sign_positive() == left.is_sign_positive() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn signed_area(lo: f64, hi: f64) -> f64 {
    const PANELS: usize = 8192;
    let h = (hi - lo) / PANELS as f64;
    let mut sum = residual(lo) + residual(hi);
    for i in 1..PANELS {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * residual(lo + i as f64 * h);
    }
    sum * h / 3.0
}

#[test]
fn maxwell_equal_areas_at_fixed_transverse_stretches() {
    let a = bisect(0.25, 0.8);
    let m = bisect(0.8, 4.0);
    let b = bisect(5.0, 15.0);
    check(a, A, 2e-12);
    check(m, 2.297238361691897, 2e-12);
    check(b, B, 2e-12);
    check(signed_area(a, m), 2.503725006854605, 2e-11);
    check(signed_area(m, b), -2.503725006854605, 2e-11);
}

#[test]
fn rank_one_laminate_energy_savings_at_fixed_transverse_stretches() {
    let energy = |s| {
        let w = MATERIAL
            .energy(&deformation(s))
            .expect("expected strain energy");
        assert!(w.is_finite(), "nonfinite energy at s={s}");
        w
    };
    let wa = energy(A);
    let wb = energy(B);
    check(wa - T * A, -1.442734129531301, 2e-12);
    check(wb - T * B, -1.442734129531301, 2e-12);

    for (q, expected) in [
        (0.25, 2.4660306960385014),
        (0.5, 1.8366909564736886),
        (0.75, 0.5780097756817852),
    ] {
        let homogeneous = energy((1.0 - q) * A + q * B);
        let laminate = (1.0 - q) * wa + q * wb;
        check(homogeneous - laminate, expected, 2e-12);
    }
}
