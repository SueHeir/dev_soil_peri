use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::TAU;

const D: f64 = 1.0 / 64.0;

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

fn material() -> Orthotropic {
    Orthotropic::from_engineering(30.0, 30.0, 30.0, 0.25, 0.25, 0.25, 8.0, 8.0, 8.0)
        .expect("valid engineering constants")
}

fn energy(law: &Orthotropic, b: f64, m: [f64; 3]) -> f64 {
    close(m.iter().map(|x| x * x).sum(), 1.0);
    let clamp = D * (b - 1.0 / 3.0);
    let xx = clamp - D * (m[0] * m[0] - 1.0 / 3.0);
    let yy = clamp - D * (m[1] * m[1] - 1.0 / 3.0);
    let xy = -D * m[0] * m[1];
    let strain = |zz| [[xx, xy, 0.0], [xy, yy, 0.0], [0.0, 0.0, zz]];
    let stress = |e: &Mat3| {
        let s = law
            .pk2_from_strain(e, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .expect("Cartesian frame");
        assert!(s.iter().flatten().all(|x| x.is_finite()));
        s
    };

    let lo = stress(&strain(-D))[2][2];
    let hi = stress(&strain(D))[2][2];
    assert!(lo < 0.0 && hi > 0.0);
    let zz = -D - 2.0 * D * lo / (hi - lo);
    assert!(zz.is_finite());
    let e = strain(zz);
    let s = stress(&e);
    for row in &s {
        close(row[2], 0.0);
    }
    let contraction: f64 = e
        .iter()
        .flatten()
        .zip(s.iter().flatten())
        .map(|(a, b)| a * b)
        .sum();
    let u = contraction / (2.0 * D * D);
    assert!(u.is_finite());
    u
}

#[test]
fn in_plane_fourth_harmonic() {
    const N: usize = 32;
    let law = material();
    let mut samples = [0.0; N];
    let mut cosine = 0.0;
    let mut sine = 0.0;
    for (i, u) in samples.iter_mut().enumerate() {
        let phi = TAU * i as f64 / N as f64;
        *u = energy(&law, 1.0 / 3.0, [phi.cos(), phi.sin(), 0.0]);
        cosine += *u * (4.0 * phi).cos();
        sine += *u * (4.0 * phi).sin();
    }
    close(2.0 * cosine / N as f64, 1.0);
    close(2.0 * sine / N as f64, 0.0);
    close(samples[N / 8] - samples[0], -2.0);
}

#[test]
fn tilted_constrained_minima() {
    let law = material();
    for (b, expected_t, expected_u) in [(-0.2, 0.0, 1.6), (0.4, 0.5, 2.4), (1.0, 1.0, 16.0)] {
        let probe = |t: f64| energy(&law, b, [t.sqrt(), 0.0, (1.0 - t).sqrt()]);
        let [u0, mid, u1] = [0.0, 0.5, 1.0].map(probe);
        let quadratic = 2.0 * (u1 + u0 - 2.0 * mid);
        let linear = u1 - u0 - quadratic;
        close(quadratic, 16.0);
        close(linear, -40.0 * b);
        close(u0, 40.0 * b * b);

        let vertex = -linear / (2.0 * quadratic);
        assert!(vertex.is_finite());
        let t = vertex.clamp(0.0, 1.0);
        close(t, expected_t);
        close((quadratic * t + linear) * t + u0, expected_u);
        close(probe(t), expected_u);
    }
}
