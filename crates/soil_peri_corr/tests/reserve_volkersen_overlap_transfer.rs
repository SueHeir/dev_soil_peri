//! Unit-width reduced shear-lag constitutive checks on prescribed fields.

use soil_peri_corr::{tensor::Mat3, Orthotropic};

const T1: f64 = 1.5;
const T2: f64 = 1.0;
const H: f64 = 0.2;
const E1: f64 = 120_000.0;
const E2: f64 = 70_000.0;
const G: f64 = 800.0;
const A: f64 = E1 * T1;
const B: f64 = E2 * T2;
const C: f64 = 1.0 / A + 1.0 / B;
const K: f64 = G / H;

fn materials() -> [Orthotropic; 3] {
    [
        Orthotropic::from_engineering(E1, 15000., 10000., 0.27, 0.21, 0.3, 6000., 5000., 4000.)
            .unwrap(),
        Orthotropic::from_engineering(E2, 22000., 16000., 0.23, 0.29, 0.25, 9000., 7000., 5000.)
            .unwrap(),
        Orthotropic::from_engineering(2400., 2100., 1900., 0.28, 0.26, 0.3, G, 720., 650.).unwrap(),
    ]
}

fn axial(m: &Orthotropic, e: f64) -> Mat3 {
    [[e, 0., 0.], [0., -m.nu12 * e, 0.], [0., 0., -m.nu13 * e]]
}

fn shear(w: f64) -> Mat3 {
    let s = w / (2.0 * H);
    [[0., s, 0.], [s, 0., 0.], [0.; 3]]
}

fn stress(m: &Orthotropic, e: &Mat3) -> Mat3 {
    m.pk2_from_strain(e, [1., 0., 0.], [0., 1., 0.]).unwrap()
}

fn close(actual: f64, expected: f64, scale: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * scale,
        "actual={actual:e}, expected={expected:e}, scale={scale:e}"
    );
}

fn simpson(lo: f64, hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    const N: u32 = 4096;
    let dx = (hi - lo) / f64::from(N);
    let mut sum = f(lo) + f(hi);
    for i in 1..N {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * f(lo + f64::from(i) * dx);
    }
    sum * dx / 3.0
}

#[test]
fn single_lap_shear_transfers_load_between_unequal_strips() {
    let [first, second, adhesive] = materials();
    let a = 6.0;
    let b = (K * C).sqrt();
    let load = 150.0;
    let p = load * C / (2.0 * b * (b * a).sinh());
    let q = load * (1.0 / A - 1.0 / B) / (2.0 * b * (b * a).cosh());
    let tau = |x: f64| {
        let w = p * (b * x).cosh() + q * (b * x).sinh();
        stress(&adhesive, &shear(w))[0][1]
    };
    let forces = |x: f64| {
        let slope = b * (p * (b * x).sinh() + q * (b * x).cosh());
        let f = (slope + load / B) / C;
        let n1 = T1 * stress(&first, &axial(&first, f / A))[0][0];
        let n2 = T2 * stress(&second, &axial(&second, (load - f) / B))[0][0];
        close(n1 + n2, load, load);
        (n1, n2)
    };
    let left = forces(-a);
    let right = forces(a);
    close(left.0, 0., load);
    close(left.1, load, load);
    close(right.0, load, load);
    close(right.1, 0., load);
    assert!(tau(-a) > tau(a) && tau(a) > 0.0);
    close(tau(-a) - tau(a), -2.0 * K * q * (b * a).sinh(), load / a);

    for (lo, hi) in [(-a, -2.3), (-3.1, 0.8), (0.4, 4.7), (2.6, a), (-a, a)] {
        let gain = forces(hi).0 - forces(lo).0;
        assert!(gain > 0.0);
        close(simpson(lo, hi, tau), gain, gain);
    }
}

#[test]
fn free_ends_balance_mismatch_and_store_elastic_energy() {
    let [first, second, adhesive] = materials();
    let a = 5.0;
    let b = (K * C).sqrt();
    let d = 0.0017;
    let denom = (b * a).cosh();
    let strains = |x: f64| {
        let slope = d * (b * x).cosh() / denom;
        (
            axial(&first, (slope - d) / (C * A)),
            axial(&second, -(slope - d) / (C * B)),
        )
    };
    let scale = d / C;
    for x in [-a, -0.6 * a, 0., 0.35 * a, a] {
        let (e1, e2) = strains(x);
        let n1 = T1 * stress(&first, &e1)[0][0];
        let n2 = T2 * stress(&second, &e2)[0][0];
        if x.abs() < a {
            assert!(n1 < -0.1 * scale && n2 > 0.1 * scale);
            close(n1 + n2, 0., scale);
        } else {
            close(n1, 0., scale);
            close(n2, 0., scale);
        }
    }

    let density = |m: &Orthotropic, e: Mat3| {
        let s = stress(m, &e);
        0.5 * s
            .iter()
            .flatten()
            .zip(e.iter().flatten())
            .map(|(s, e)| s * e)
            .sum::<f64>()
    };
    let energy = simpson(-a, a, |x| {
        let (e1, e2) = strains(x);
        let w = d * (b * x).sinh() / (b * denom);
        T1 * density(&first, e1) + T2 * density(&second, e2) + H * density(&adhesive, shear(w))
    });
    let expected = d * d * (a - (b * a).tanh() / b) / C;
    close(energy, expected, expected);
}
