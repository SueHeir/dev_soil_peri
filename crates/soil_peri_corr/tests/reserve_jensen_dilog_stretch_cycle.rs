use soil_peri_corr::NeoHookean;
use std::f64::consts::TAU;

const RADII: [f64; 4] = [0.5, 0.75, 4.0 / 3.0, 2.0];
const N: i32 = 256;
const TOL: f64 = 1e-12;

fn stretch(r: f64, t: f64) -> [[f64; 3]; 3] {
    let a = 1.0 - r * t.cos();
    let b = r * t.sin();
    [[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn mean_energy_matches_parseval_dilogarithm() {
    let material = NeoHookean {
        lambda: 5.0,
        mu: 3.0,
    };
    for r in RADII {
        let mut sum = 0.0;
        for i in 0..N {
            let t = TAU * f64::from(i) / f64::from(N);
            let energy = material
                .energy(&stretch(r, t))
                .expect("positive determinant");
            assert!(energy.is_finite(), "r={r}, i={i}");
            sum += energy;
        }

        let q = r.min(1.0 / r);
        let l = 2.0 * r.max(1.0).ln();
        let dilog: f64 = (1..=100).map(|k| q.powi(2 * k) / f64::from(k * k)).sum();
        let expected = 3.0 * r * r - 3.0 * l + 2.5 * l * l + 5.0 * dilog;
        let mean = sum / f64::from(N);
        assert!(
            (mean - expected).abs() <= TOL,
            "r={r}, mean={mean}, expected={expected}"
        );
    }
}

#[test]
fn axial_pk1_matches_jensen_mean_and_fourier_moments() {
    let material = NeoHookean {
        lambda: 5.0,
        mu: 3.0,
    };
    for r in RADII {
        let mut sum = 0.0;
        let mut moments = [(0.0, 0.0); 10];
        for i in 0..N {
            let t = TAU * f64::from(i) / f64::from(N);
            let p = material
                .pk1(&stretch(r, t))
                .expect("invertible stretch with positive determinant");
            assert!(p.iter().flatten().all(|x| x.is_finite()), "r={r}, i={i}");
            let stress = p[2][2];
            sum += stress;
            for (k, (cos_sum, sin_sum)) in (1..=10).zip(&mut moments) {
                let phase = f64::from(k) * t;
                *cos_sum += stress * phase.cos();
                *sin_sum += stress * phase.sin();
            }
        }

        let q = r.min(1.0 / r);
        let l = 2.0 * r.max(1.0).ln();
        let mean = sum / f64::from(N);
        assert!(
            (mean - 5.0 * l).abs() <= TOL,
            "r={r}, mean={mean}, expected={}",
            5.0 * l
        );
        for (k, (cos_sum, sin_sum)) in (1..=10).zip(moments) {
            let expected = -5.0 * q.powi(k) / f64::from(k);
            let cosine = cos_sum / f64::from(N);
            let sine = sin_sum / f64::from(N);
            assert!(
                (cosine - expected).abs() <= TOL,
                "r={r}, k={k}, cosine={cosine}, expected={expected}"
            );
            assert!(sine.abs() <= TOL, "r={r}, k={k}, sine={sine}");
        }
    }
}
