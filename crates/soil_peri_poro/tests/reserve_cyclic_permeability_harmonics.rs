use soil_peri_poro::PermeabilityLaw;
use std::f64::consts::TAU;

const K0: f64 = 2e-12;
const A: f64 = 0.24;
const N: i32 = 128;

fn amplitudes(law: PermeabilityLaw, orders: [i32; 2]) -> [f64; 2] {
    let mut sums = [0.0; 2];
    for j in 0..N {
        let theta = TAU * f64::from(j) / f64::from(N);
        let k = law.eval(A * theta.cos());
        assert!(k.is_finite() && k > 0.0, "{law:?} at sample {j}: k={k}");
        for (sum, n) in sums.iter_mut().zip(orders) {
            *sum += (k / K0) * (f64::from(n) * theta).cos();
        }
    }
    sums.map(|sum| 2.0 * sum / f64::from(N))
}

fn check_amplitude(n: i32, actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "c_{n}={actual}, expected {expected}"
    );
}

#[test]
fn kozeny_carman_third_and_fourth_harmonics() {
    let phi0 = 0.4;
    let [c3, c4] = amplitudes(PermeabilityLaw::KozenyCarman { k0: K0, phi0 }, [3, 4]);
    assert!(c3 > 0.0 && c4 < 0.0, "c_3={c3}, c_4={c4}");

    // The quadratic quotient contributes only through order two.
    let s = (1.0 - A * A).sqrt();
    let q = -A / (1.0 + s);
    let remainder = ((phi0 - 1.0) / phi0).powi(3);
    for (n, actual) in [(3, c3), (4, c4)] {
        check_amplitude(n, actual, 2.0 * remainder * q.powi(n) / s);
    }
}

fn bessel_i(n: i32, z: f64) -> f64 {
    let half = z / 2.0;
    let mut term = (1..=n).fold(1.0, |t, j| t * half / f64::from(j));
    let mut sum = term;
    for m in 1..20 {
        term *= half * half / f64::from(m * (m + n));
        sum += term;
    }
    sum
}

#[test]
fn exponential_first_and_second_harmonics() {
    let beta = 5.0;
    let [c1, c2] = amplitudes(PermeabilityLaw::Exponential { k0: K0, beta }, [1, 2]);
    for (n, actual) in [(1, c1), (2, c2)] {
        check_amplitude(n, actual, 2.0 * bessel_i(n, beta * A));
    }
}
