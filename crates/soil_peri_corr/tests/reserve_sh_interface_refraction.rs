use soil_peri_corr::NeoHookean;
use std::f64::consts::{FRAC_PI_2, TAU};

const BELOW: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 1.0,
};
const ABOVE: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 4.0,
};
const N: usize = 32;
type Pair = (f64, f64);

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
}

struct Sample {
    u: f64,
    v: f64,
    dz: f64,
}

// Real displacement and velocity for A exp(i(px + qz - t)), at unit frequency.
fn sample(a: Pair, q: Pair, phase: f64, z: f64) -> Sample {
    let (s, c) = (phase + q.0 * z).sin_cos();
    let decay = (-q.1 * z).exp();
    let u = decay * (a.0 * c - a.1 * s);
    let v = decay * (a.0 * s + a.1 * c);
    Sample {
        u,
        v,
        dz: -q.0 * v - q.1 * u,
    }
}

fn stress(law: NeoHookean, p: f64, field: &Sample) -> [[f64; 3]; 3] {
    let f = [[1., 0., 0.], [-p * field.v, 1., field.dz], [0., 0., 1.]];
    let pk = law.pk1(&f).expect("isochoric shear");
    assert!(pk.iter().flatten().all(|x| x.is_finite()));
    pk
}

fn check_interface(p: f64) -> Pair {
    let q1 = (1. - p * p).sqrt();
    let d = 0.25 - p * p;
    let q2 = if d >= 0. {
        (d.sqrt(), 0.)
    } else {
        (0., (-d).sqrt())
    };
    let fields = |r: Pair, phase: f64| {
        let i = sample((1., 0.), (q1, 0.), phase, 0.);
        let b = sample(r, (-q1, 0.), phase, 0.);
        let lower = Sample {
            u: i.u + b.u,
            v: i.v + b.v,
            dz: i.dz + b.dz,
        };
        let upper = sample((1. + r.0, r.1), q2, phase, 0.);
        (lower, upper)
    };

    // Eliminate T by displacement continuity, then solve the two traction quadratures.
    let row = |phase| {
        let residual = |r| {
            let (lo, hi) = fields(r, phase);
            stress(BELOW, p, &lo)[1][2] - stress(ABOVE, p, &hi)[1][2]
        };
        let base = residual((0., 0.));
        (residual((1., 0.)) - base, residual((0., 1.)) - base, -base)
    };
    let (a, b, c) = row(0.);
    let (e, f, g) = row(FRAC_PI_2);
    let det = a * f - b * e;
    assert!(det.is_finite() && det != 0.);
    let r = ((c * f - b * g) / det, (a * g - c * e) / det);
    let t = (1. + r.0, r.1);

    // Closed-form (q1 - 4 q2)/(q1 + 4 q2), independent of the stress solve.
    let den = (q1 + 4. * q2.0).powi(2) + (4. * q2.1).powi(2);
    let re = (q1 * q1 - 16. * d.abs()) / den;
    let im = -8. * q1 * q2.1 / den;
    close((r.0 - re).hypot(r.1 - im), 0.);

    let mut lower_power = 0.;
    let mut normal = [0.; 2];
    let mut tangent = [0.; 2];
    let mut amplitude_sq = [0.; 2];
    for k in 0..N {
        let phase = TAU * k as f64 / N as f64;
        let (lo, hi) = fields(r, phase);
        close(lo.u, hi.u);
        let below = stress(BELOW, p, &lo);
        let above = stress(ABOVE, p, &hi);
        for j in 0..3 {
            close(below[j][2], above[j][2]);
        }
        lower_power -= below[1][2] * lo.v;
        for j in 0..2 {
            let wave = sample(t, q2, phase, j as f64);
            let pk = stress(ABOVE, p, &wave);
            normal[j] -= pk[1][2] * wave.v;
            tangent[j] -= pk[1][0] * wave.v;
            amplitude_sq[j] += 2. * wave.u * wave.u;
        }
    }
    let n = N as f64;
    close(lower_power / n, normal[0] / n);
    close(lower_power / n, 0.5 * q1 * (1. - re * re - im * im));
    let transmitted = (1. + re).hypot(im);
    for j in 0..2 {
        let attenuation = if p == 0.8 {
            (-0.39_f64.sqrt() * j as f64).exp()
        } else {
            1.
        };
        let magnitude = transmitted * attenuation;
        close((amplitude_sq[j] / n).sqrt(), magnitude);
        close(normal[j] / n, 2. * q2.0 * magnitude.powi(2));
        close(tangent[j] / n, 2. * p * magnitude.powi(2));
        assert!(tangent[j] / n > 0.);
    }
    r
}

#[test]
fn propagating_reflection_crosses_zero_and_conserves_normal_power() {
    assert!(check_interface(0.4).0 < 0.);
    let r = check_interface(0.2_f64.sqrt());
    close(r.0.hypot(r.1), 0.);
    assert!(check_interface(0.48).0 > 0.);
}

#[test]
fn total_reflection_with_phase_shift_and_evanescent_tangential_transport() {
    let r = check_interface(0.8);
    close(r.0.hypot(r.1), 1.);
    assert!(r.1 < 0.);
}
