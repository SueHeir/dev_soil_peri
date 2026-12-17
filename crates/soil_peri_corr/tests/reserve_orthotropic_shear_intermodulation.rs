use soil_peri_corr::Orthotropic;
use std::f64::consts::TAU;

const N: usize = 128;
const A: f64 = 1.0 / 4.0;
const B: f64 = 1.0 / 8.0;

fn phase(i: usize) -> f64 {
    TAU * i as f64 / N as f64
}

fn first_column(shear: impl Fn(f64) -> (f64, f64)) -> [[f64; 3]; N] {
    let material = Orthotropic::from_engineering(24.0, 16.0, 12.0, 0.0, 0.0, 0.0, 5.0, 7.0, 3.0)
        .expect("valid engineering constants");
    std::array::from_fn(|i| {
        let (b, c) = shear(phase(i));
        let f = [[1.0, 0.0, 0.0], [b, 1.0, 0.0], [c, 0.0, 1.0]];
        let p = material
            .pk1(&f, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .expect("unit determinant and Cartesian axes");
        assert!(
            p.iter().flatten().all(|x| x.is_finite()),
            "nonfinite stress at sample {i}"
        );
        [p[0][0], p[1][0], p[2][0]]
    })
}

fn check_modes(samples: &[[f64; 3]; N], row: usize, modes: &[(usize, f64)]) {
    for &(mode, expected) in modes {
        let mut cosine = 0.0;
        let mut sine = 0.0;
        for (i, p) in samples.iter().enumerate() {
            let angle = mode as f64 * phase(i);
            cosine += p[row] * angle.cos();
            sine += p[row] * angle.sin();
        }
        cosine *= if mode == 0 { 1.0 } else { 2.0 } / N as f64;
        assert!(
            cosine.is_finite() && (cosine - expected).abs() <= 1e-12,
            "P{}1 cosine mode {mode}: got {cosine}, expected {expected}",
            row + 1
        );
        if mode != 0 {
            sine *= 2.0 / N as f64;
            assert!(
                sine.is_finite() && sine.abs() <= 1e-12,
                "P{}1 sine mode {mode}: got {sine}, expected zero",
                row + 1
            );
        }
    }
}

#[test]
fn same_axis_shear_mixes_quadratically_in_p11() {
    let samples = first_column(|t| (A * (3.0 * t).cos() + B * (7.0 * t).cos(), 0.0));
    check_modes(
        &samples,
        0,
        &[
            (0, 6.0 * (A * A + B * B)),
            (3, 0.0),
            (4, 12.0 * A * B),
            (6, 6.0 * A * A),
            (7, 0.0),
            (10, 12.0 * A * B),
            (14, 6.0 * B * B),
        ],
    );
}

#[test]
fn cross_polarized_shear_mixes_cubically_in_p21_and_p31() {
    let samples = first_column(|t| (A * (3.0 * t).cos(), B * (7.0 * t).cos()));
    check_modes(
        &samples,
        1,
        &[
            (3, 5.0 * A + 9.0 * A.powi(3) + 6.0 * A * B * B),
            (9, 3.0 * A.powi(3)),
            (11, 3.0 * A * B * B),
            (17, 3.0 * A * B * B),
        ],
    );
    check_modes(
        &samples,
        2,
        &[
            (1, 3.0 * B * A * A),
            (7, 7.0 * B + 9.0 * B.powi(3) + 6.0 * B * A * A),
            (13, 3.0 * B * A * A),
            (21, 3.0 * B.powi(3)),
        ],
    );
}
