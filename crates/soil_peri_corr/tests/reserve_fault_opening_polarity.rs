use soil_peri_corr::tensor::{dot, mul_vec, norm, Mat3, Vec3};
use soil_peri_corr::Orthotropic;
use std::array::from_fn;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3};

const N: Vec3 = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
const T: Vec3 = [2.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0];
const N_CROSS_T: Vec3 = [-2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0];

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn moment(b: Vec3) -> Mat3 {
    let stiffness =
        Orthotropic::from_engineering(10.0, 10.0, 10.0, 0.25, 0.25, 0.25, 4.0, 4.0, 4.0)
            .expect("valid isotropic stiffness");
    let e = from_fn(|i| from_fn(|j| (b[i] * N[j] + N[i] * b[j]) / 2.0));
    let m = stiffness
        .pk2_from_strain(&e, N, T)
        .expect("valid fault frame");
    assert!(m.iter().flatten().all(|x| x.is_finite()));
    m
}

fn longitudinal(m: &Mat3, q: Vec3) -> f64 {
    let p = dot(&q, &mul_vec(m, &q));
    assert!(p.is_finite());
    p
}

fn minimum_p(c: f64) -> f64 {
    let m = moment(from_fn(|i| T[i] + c * N[i]));
    let p = |a: f64| longitudinal(&m, from_fn(|i| N[i] * a.cos() + T[i] * a.sin()));
    let (mut lo, mut hi) = (-FRAC_PI_2, 0.0);
    for _ in 0..100 {
        let third = (hi - lo) / 3.0;
        let (left, right) = (lo + third, hi - third);
        if p(left) < p(right) {
            hi = right;
        } else {
            lo = left;
        }
    }
    p((lo + hi) / 2.0)
}

#[test]
fn mixed_jump_loses_negative_p_at_singular_moment() {
    let (mut lo, mut hi) = (0.25, 1.0);
    assert!(minimum_p(lo) < 0.0);
    assert!(minimum_p(hi) > 0.0);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if minimum_p(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c = (lo + hi) / 2.0;
    // In the (n,t) plane, det(M/4) = 3c² - 1.
    let root = 3.0_f64.sqrt();
    close(c, 1.0 / root);
    close(minimum_p(c), 0.0);
    let m = moment(from_fn(|i| T[i] + c * N[i]));
    let q = from_fn(|i| (N[i] - root * T[i]) / 2.0);
    for component in mul_vec(&m, &q) {
        close(component, 0.0);
    }
    close(longitudinal(&m, N_CROSS_T), 4.0 / root);
}

#[test]
fn pure_opening_maximizes_transverse_to_longitudinal_ratio() {
    let m = moment(N);
    let evaluate = |a: f64| {
        let (sin, cos) = a.sin_cos();
        let q = from_fn(|i| N[i] * cos + N_CROSS_T[i] * sin);
        let dq = from_fn(|i| -N[i] * sin + N_CROSS_T[i] * cos);
        let mq = mul_vec(&m, &q);
        let dmq = mul_vec(&m, &dq);
        let p = dot(&q, &mq);
        assert!(p.is_finite() && p > 0.0);
        let dp = dot(&dq, &mq) + dot(&q, &dmq);
        let s = from_fn(|i| mq[i] - p * q[i]);
        let ds = from_fn(|i| dmq[i] - dp * q[i] - p * dq[i]);
        let slope = 2.0 * (p * dot(&s, &ds) - dp * dot(&s, &s)) / p.powi(3);
        let ratio = norm(&s) / p;
        assert!(slope.is_finite() && ratio.is_finite());
        (slope, ratio, p)
    };

    let (mut lo, mut hi) = (0.0, FRAC_PI_2);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if evaluate(mid).0 > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a = (lo + hi) / 2.0;
    let (_, ratio, p) = evaluate(a);
    // The tensile pattern 2u/(3+u²), u = tan(a), peaks at u = √3.
    close(a, FRAC_PI_3);
    close(ratio, 1.0 / 3.0_f64.sqrt());
    close(p, 6.0);
}
