use soil_peri_corr::NeoHookean;
use std::f64::consts::{PI, TAU};

const A: f64 = 0.5;
const MU: f64 = 4.0;
const N: usize = 128;
const TOL: f64 = 1e-10;

type Pair = (f64, f64);

fn product((x, y): Pair, (u, v): Pair) -> Pair {
    (x * u - y * v, x * v + y * u)
}

fn blaschke_and_derivative(x: f64, y: f64) -> (Pair, Pair) {
    let (u, v) = (1.0 - A * x, A * y);
    let norm_sq = u * u + v * v;
    let reciprocal = (u / norm_sq, v / norm_sq);
    let b = product((x - A, y), reciprocal);
    let (re, im) = product(reciprocal, reciprocal);
    let scale = 1.0 - A * A;
    (b, (scale * re, scale * im))
}

fn shear((re, im): Pair) -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [re, -im, 1.0]]
}

#[test]
fn blaschke_axial_traction_has_zero_mean_and_expected_cosine_modes() {
    let material = NeoHookean {
        lambda: 5.0,
        mu: MU,
    };
    let mut sum = 0.0;
    let mut modes = [(1, 0.0), (2, 0.0), (5, 0.0), (8, 0.0)];
    for j in 0..N {
        let theta = TAU * j as f64 / N as f64;
        let (ny, nx) = theta.sin_cos();
        let (_, db) = blaschke_and_derivative(nx, ny);
        let p = material.pk1(&shear(db)).expect("unit determinant shear");
        assert!(p.iter().flatten().all(|v| v.is_finite()));
        let axial = p[2][0] * nx + p[2][1] * ny;
        sum += axial;
        for (k, projection) in &mut modes {
            *projection += axial * (*k as f64 * theta).cos();
        }
    }
    let mean = sum / N as f64;
    assert!(mean.abs() <= TOL, "mean traction: {mean}");
    for (k, projection) in modes {
        let actual = 2.0 * projection / N as f64;
        let expected = MU * k as f64 * (1.0 - A * A) * A.powi(k - 1);
        assert!(
            (actual - expected).abs() <= TOL,
            "mode {k}: {actual} vs {expected}"
        );
    }
}

#[test]
fn squared_blaschke_disk_energy_matches_double_coverage() {
    const PANELS: usize = 4096;
    let material = NeoHookean {
        lambda: 5.0,
        mu: MU,
    };
    let dr = 1.0 / PANELS as f64;
    let dtheta = TAU / N as f64;
    let mut integral = 0.0;
    for j in 0..N {
        let (sin, cos) = (j as f64 * dtheta).sin_cos();
        let mut radial = 0.0;
        for i in 0..=PANELS {
            let r = i as f64 * dr;
            let (b, db) = blaschke_and_derivative(r * cos, r * sin);
            let (re, im) = product(b, db);
            let f = shear((2.0 * re, 2.0 * im));
            let density = material.energy(&f).expect("unit determinant shear");
            assert!(density.is_finite(), "angle {j}, panel {i}");
            let weight = match i {
                0 | PANELS => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            radial += weight * r * density;
        }
        integral += radial * dr / 3.0 * dtheta;
    }
    // |(B²)'|² is the area Jacobian, counting the disk twice.
    let expected = PI * MU;
    assert!(
        (integral - expected).abs() <= TOL,
        "disk energy: {integral} vs {expected}"
    );
}
