use soil_peri_corr::{
    tensor::{det, frob, identity, sub, Mat3},
    NeoHookean,
};
use std::f64::consts::TAU;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 4.0,
};
const N: usize = 16;
const COUNT: f64 = (N * N * N) as f64;
const TOL: f64 = 1e-12;

fn grid(sign: f64) -> impl Iterator<Item = Mat3> {
    let (a, b, c) = (0.25, 0.375, 0.125);
    let angle = |i: usize| TAU * i as f64 / N as f64;
    (0..N * N * N).map(move |index| {
        let x = angle(index / (N * N));
        let y = angle(index / N % N);
        let z = angle(index % N);
        let cc = x.cos() * y.cos();
        let ss = x.sin() * y.sin();
        [
            [1.0 + a * cc, -a * ss, 0.0],
            [-sign * b * ss, 1.0 + b * cc, 0.0],
            [0.0, 0.0, 1.0 + c * z.cos()],
        ]
    })
}

#[test]
fn mean_determinant_and_pk1_cofactor_distinguish_compatibility() {
    for (sign, expected_j) in [(1.0, 1.0), (-1.0, 67.0 / 64.0)] {
        let mut mean_j = 0.0;
        let mut mean_cof = [[0.0; 3]; 3];
        for f in grid(sign) {
            let j = det(&f);
            assert!(j > 0.0 && j < 2.0, "sign={sign}, J={j}");
            mean_j += j / COUNT;
            let p = MATERIAL.pk1(&f).expect("PK1 on periodic grid");
            let denominator = 5.0 * j.ln() - 4.0;
            for i in 0..3 {
                for k in 0..3 {
                    assert!(p[i][k].is_finite());
                    let cof = j * (p[i][k] - 4.0 * f[i][k]) / denominator;
                    assert!(cof.is_finite());
                    mean_cof[i][k] += cof / COUNT;
                }
            }
        }
        assert!(
            (mean_j - expected_j).abs() <= TOL,
            "sign={sign}, mean J={mean_j}"
        );
        let mut expected = identity();
        expected[2][2] = expected_j;
        for i in 0..3 {
            for k in 0..3 {
                assert!(
                    (mean_cof[i][k] - expected[i][k]).abs() <= TOL,
                    "sign={sign}, mean cofactor[{i}][{k}]={}",
                    mean_cof[i][k]
                );
            }
        }
    }
}

#[test]
fn discrete_mean_energies_and_compatible_lower_bound() {
    for (compatible, expected) in [(true, 0.7246925026470445), (false, 0.5242443457637351)] {
        let mut mean_w = 0.0;
        let mut lower_bound = 0.0;
        for f in grid(if compatible { 1.0 } else { -1.0 }) {
            let w = MATERIAL.energy(&f).expect("energy on periodic grid");
            assert!(w.is_finite());
            mean_w += w / COUNT;
            if compatible {
                let j = det(&f);
                assert!(j > 0.0 && j < 2.0, "J={j}");
                // Volumetric curvature (9 - 5 ln J)/J² exceeds 1 here; the linear terms average to zero.
                let norm = frob(&sub(&f, &identity()));
                lower_bound += (2.0 * norm.powi(2) + 0.5 * (j - 1.0).powi(2)) / COUNT;
            }
        }
        assert!(
            (mean_w - expected).abs() <= TOL,
            "compatible={compatible}, mean W={mean_w}"
        );
        if compatible {
            assert!(
                mean_w >= lower_bound,
                "mean W={mean_w}, bound={lower_bound}"
            );
        }
    }
}
