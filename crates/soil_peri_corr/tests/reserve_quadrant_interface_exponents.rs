use soil_peri_corr::NeoHookean;
use std::f64::consts::{FRAC_PI_2, PI};

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

fn field(s: f64, start: f64, a: f64, b: f64, r: f64, t: f64) -> (f64, [[f64; 3]; 3]) {
    let (sin, cos) = (s * t).sin_cos();
    let u = a * cos + b * sin;
    let scale = s * r.powf(s - 1.0);
    let radial = scale * u;
    let tangential = scale * (b * cos - a * sin);
    let (sy, cx) = (start + t).sin_cos();
    let dx = radial * cx - tangential * sy;
    let dy = radial * sy + tangential * cx;
    assert!(u.is_finite() && dx.is_finite() && dy.is_finite());
    (u, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [dx, dy, 1.0]])
}

fn transfer(s: f64, mut state: (f64, f64)) -> (f64, f64) {
    for (start, mu) in [(0.0, 1.0), (FRAC_PI_2, 3.0)] {
        let material = NeoHookean { lambda: 5.0, mu };
        let (a, target) = state;
        let sample = |b, t| {
            let (u, f) = field(s, start, a, b, 1.0, t);
            let p = material.pk1(&f).expect("PK1 for anti-plane shear");
            assert!(p.iter().flatten().all(|x| x.is_finite()));
            let (sin, cos) = (start + t).sin_cos();
            let traction = (p[2][1] * cos - p[2][0] * sin) / s;
            assert!(traction.is_finite());
            (u, traction)
        };
        let offset = sample(0.0, 0.0).1;
        let slope = sample(1.0, 0.0).1 - offset;
        assert!(slope.is_finite() && slope > 0.0);
        let b = (target - offset) / slope;
        check(sample(b, 0.0).1, target);
        state = sample(b, FRAC_PI_2);
    }
    state
}

#[test]
fn two_quadrant_transfer_has_antiperiodic_exponents() {
    let residual = |s| {
        let value = transfer(s, (1.0, 0.0)).0 + transfer(s, (0.0, 1.0)).1 + 2.0;
        assert!(value.is_finite());
        value
    };
    for (mut lo, mut hi, expected) in [(0.5, 0.9, 2.0 / 3.0), (1.1, 1.5, 4.0 / 3.0)] {
        let left = residual(lo);
        assert!(left * residual(hi) < 0.0);
        for _ in 0..48 {
            let mid = (lo + hi) * 0.5;
            if left * residual(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let root = (lo + hi) * 0.5;
        check(root, expected);
        check(residual(root), 0.0);
    }
}

#[test]
fn prescribed_mode_disk_energy_scales_with_radius() {
    let s = 2.0 / 3.0;
    let h = 3.0_f64.sqrt();
    let sectors = [
        (1.0, 1.0, -h),
        (3.0, -1.0, -1.0 / h),
        (1.0, -1.0, h),
        (3.0, 1.0, 1.0 / h),
    ];
    let disk = |radius: f64| {
        let dq = radius.powf(2.0 * s);
        let r = (0.5 * dq).powf(1.0 / (2.0 * s));
        let dt = FRAC_PI_2 / 16.0;
        let area = dt * dq * r.powf(2.0 - 2.0 * s) / (2.0 * s);
        let mut total = 0.0;
        for (k, (mu, a, b)) in sectors.into_iter().enumerate() {
            let material = NeoHookean { lambda: 5.0, mu };
            let start = k as f64 * FRAC_PI_2;
            for j in 0..16 {
                let t = (f64::from(j) + 0.5) * dt;
                let (_, f) = field(s, start, a, b, r, t);
                let density = material.energy(&f).expect("energy for anti-plane shear");
                assert!(density.is_finite());
                total += density * area;
            }
        }
        check(total, 2.0 * PI * s * radius.powf(2.0 * s));
        total
    };
    check(disk(1.0) / disk(0.125), 16.0);
}
