use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::{FRAC_PI_2, TAU};

const WELLS: [(f64, f64); 4] = [(0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5)];
const FIRST: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

fn ring_matrix() -> Vec<f64> {
    let mut g = Vec::with_capacity(16);
    for (i, &(x, y)) in WELLS.iter().enumerate() {
        for (j, &(u, v)) in WELLS.iter().enumerate() {
            let image = (1.0 - u * x - v * y).hypot(u * y - v * x);
            let distance = if i == j { 0.02 } else { (x - u).hypot(y - v) };
            g.push((image / distance).ln());
        }
    }
    g
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn fourier_rate(i: usize, d: &[f64; 4]) -> f64 {
    let a = 37.5_f64.ln();
    let b = (17.0_f64 / 8.0).ln() / 2.0;
    let c = 1.25_f64.ln();
    // Pair the forward and inverse phases to keep only the real part.
    (0..4)
        .map(|k| {
            let theta = k as f64 * FRAC_PI_2;
            let lambda = a + 2.0 * b * theta.cos() + c * (-1.0_f64).powi(k);
            d.iter()
                .enumerate()
                .map(|(j, head)| head * (theta * (i as f64 - j as f64)).cos())
                .sum::<f64>()
                / lambda
        })
        .sum::<f64>()
        / 4.0
}

#[test]
fn reused_factor_matches_fourier_rates() {
    let lu = DenseLu::factor(4, ring_matrix());
    let mut scratch = [0.0; 4];
    let mut rates = [0.0; 4];
    for d in [[1.0; 4], FIRST] {
        lu.solve_with_scratch(&d, &mut scratch, &mut rates);
        for (i, &q) in rates.iter().enumerate() {
            check(q, fourier_rate(i, &d));
            if d[i] == 0.0 {
                assert!(q < 0.0, "zero-head well {i} has rate {q}");
            }
        }
    }
}

#[test]
fn boundary_recharge_matches_harmonic_measure() {
    let lu = DenseLu::factor(4, ring_matrix());
    let mut rates = [0.0; 4];
    lu.solve_with_scratch(&FIRST, &mut [0.0; 4], &mut rates);
    assert!(rates.iter().all(|q| q.is_finite()));

    const N: usize = 256;
    let mut moments = [0.0; 5];
    let r = 1.0;
    for n in 0..N {
        let t = TAU * n as f64 / N as f64;
        let (sin, cos) = t.sin_cos();
        let mut field = 0.0;
        let mut recharge = 0.0;
        for (&(x, y), &q) in WELLS.iter().zip(&rates) {
            let projection = x * cos + y * sin;
            let rho2 = x * x + y * y;
            let image2 = 1.0 - 2.0 * r * projection + r * r * rho2;
            let distance2 = r * r - 2.0 * r * projection + rho2;
            field += 0.5 * q * (image2.ln() - distance2.ln());
            let d_log_image = (r * rho2 - projection) / image2;
            let d_log_distance = (r - projection) / distance2;
            recharge += q * (d_log_distance - d_log_image);
        }
        check(field, 0.0);
        assert!(recharge.is_finite());
        let (sin2, cos2) = (2.0 * t).sin_cos();
        for (sum, weight) in moments.iter_mut().zip([1.0, cos, cos2, sin, sin2]) {
            *sum += recharge * weight;
        }
    }
    let targets = [
        0.21733194973244516,
        0.14700705189760302,
        0.08080905556016785,
        0.0,
        0.0,
    ];
    for (sum, target) in moments.iter().zip(targets) {
        check(sum / N as f64, target);
    }
}
