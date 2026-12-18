use soil_peri_corr::NeoHookean;
use std::f64::consts::SQRT_2;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 4.0,
};
const POINTS: [(f64, f64, f64); 3] = [(0.3, -0.7, 0.2), (-0.8, 0.4, 0.6), (1.2, 0.9, -0.1)];

fn slopes(x: f64, y: f64, t: f64) -> (f64, f64) {
    ((x - 2.0 * t).cos(), -0.5 * (x + y - 2.0 * SQRT_2 * t).sin())
}

fn mixed(a: f64, b: f64, observable: impl Fn(&[[f64; 3]; 3], f64) -> f64) -> f64 {
    let sample = |p: f64, q: f64| {
        let f = [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [p + q, q, 1.0]];
        let velocity = -2.0 * p - 2.0 * SQRT_2 * q;
        observable(&f, velocity)
    };
    sample(a, b) - sample(a, 0.0) - sample(0.0, b) + sample(0.0, 0.0)
}

#[test]
fn crossing_waves_interact_in_energy_and_normal_stress_but_not_pk1() {
    for point @ (x, y, t) in POINTS {
        let (a, b) = slopes(x, y, t);
        let expected = 4.0 * a * b;
        assert!(expected.abs() > 0.1, "weak interaction at {point:?}");
        for i in 0..3 {
            for j in 0..3 {
                let dp = mixed(a, b, |f, _| MATERIAL.pk1(f).unwrap()[i][j]);
                assert!(dp.abs() < 1e-12, "mixed pk1[{i}][{j}] at {point:?}: {dp}");
            }
        }
        let energy = mixed(a, b, |f, _| MATERIAL.energy(f).unwrap());
        let normal = mixed(a, b, |f, _| MATERIAL.cauchy(f).unwrap()[2][2]);
        assert!(
            (energy - expected).abs() < 1e-12,
            "mixed energy at {point:?}: {energy} vs {expected}"
        );
        assert!(
            (normal - expected).abs() < 1e-12,
            "mixed Cauchy zz at {point:?}: {normal} vs {expected}"
        );
    }
}

fn derivative(sample: impl Fn(f64) -> f64) -> f64 {
    let h = 0.001;
    (8.0 * (sample(h) - sample(-h)) - (sample(2.0 * h) - sample(-2.0 * h))) / (12.0 * h)
}

#[test]
fn mixed_energy_obeys_local_reference_balance() {
    let energy = |x, y, t| {
        let (a, b) = slopes(x, y, t);
        mixed(a, b, |f, v| MATERIAL.energy(f).unwrap() + 0.5 * v * v)
    };
    let current = |x, y, t, j: usize| {
        let (a, b) = slopes(x, y, t);
        mixed(a, b, |f, v| -v * MATERIAL.pk1(f).unwrap()[2][j])
    };
    let mut time_varying = false;
    for point @ (x, y, t) in POINTS {
        let dt = derivative(|s| energy(x, y, t + s));
        let dx = derivative(|s| current(x + s, y, t, 0));
        let dy = derivative(|s| current(x, y + s, t, 1));
        time_varying |= dt.abs() > 0.1;
        let residual = dt + dx + dy;
        assert!(
            residual.abs() < 1e-9,
            "mixed energy residual at {point:?}: {residual}"
        );
    }
    assert!(
        time_varying,
        "no mixed energy time derivative exceeded 0.1 in magnitude"
    );
}
