use soil_peri_corr::tensor::{add, dot, mul_vec, outer, scale, Vec3};
use soil_peri_corr::Orthotropic;
use std::array::from_fn;
use std::f64::consts::TAU;

const E1: Vec3 = [1.0, 0.0, 0.0];
const E2: Vec3 = [0.0, 1.0, 0.0];
const R: f64 = 1.0 / 16.0;
const DEN: f64 = 1.0 + R * R;
const SAMPLES: usize = 128;
const TOL: f64 = 1e-12;

fn projected_anisotropy(material: &Orthotropic, m: Vec3, u: Vec3, v: Vec3) -> [f64; 2] {
    let q = |p: Vec3| {
        let strain = scale(&add(&outer(&p, &m), &outer(&m, &p)), 0.5);
        let stress = material
            .pk2_from_strain(&strain, E1, E2)
            .expect("Cartesian frame");
        mul_vec(&stress, &m)
    };
    let qu = q(u);
    let qv = q(v);
    [dot(&u, &qu) - dot(&v, &qv), 2.0 * dot(&u, &qv)]
}

fn check_loop(
    n: Vec3,
    u: Vec3,
    v: Vec3,
    expected: fn(f64, f64) -> [f64; 2],
    min_norm: f64,
    turns: f64,
) {
    let material = Orthotropic::from_engineering(15.0, 15.0, 15.0, 0.25, 0.25, 0.25, 4.0, 4.0, 4.0)
        .expect("stable cubic material");
    let samples: [_; SAMPLES] = from_fn(|k| {
        let t = TAU * k as f64 / SAMPLES as f64;
        let (x, y) = (R * t.cos(), R * t.sin());
        let m = from_fn(|i| (n[i] + x * u[i] + y * v[i]) / DEN.sqrt());
        let d = projected_anisotropy(&material, m, u, v);
        let target = expected(x, y);
        for (actual, reference) in d.into_iter().zip(target) {
            assert!(
                actual.is_finite() && (actual - reference).abs() <= TOL,
                "sample {k}: D={d:?}, expected {target:?}"
            );
        }
        assert!(d[0].hypot(d[1]) > min_norm, "sample {k}: D={d:?}");
        d
    });

    let mut angle = 0.0;
    for k in 0..SAMPLES {
        let [a, b] = samples[k];
        let [c, d] = samples[(k + 1) % SAMPLES];
        angle += (a * d - b * c).atan2(a * c + b * d);
    }
    let winding = angle / TAU;
    assert!(
        winding.is_finite() && (winding - turns).abs() <= TOL,
        "winding {winding}, expected {turns}"
    );
}

#[test]
fn projected_anisotropy_winding_111() {
    let n = [1.0 / 3.0_f64.sqrt(); 3];
    let u = [1.0, -1.0, 0.0].map(|a| a / 2.0_f64.sqrt());
    let v = [1.0, 1.0, -2.0].map(|a| a / 6.0_f64.sqrt());
    check_loop(
        n,
        u,
        v,
        |x, y| {
            let linear = 16.0 / 18.0_f64.sqrt();
            let quadratic = 34.0 / 3.0;
            [
                (linear * y + quadratic * (x * x - y * y)) / DEN,
                (linear * x + quadratic * 2.0 * x * y) / DEN,
            ]
        },
        0.18,
        -1.0,
    );
}

#[test]
fn projected_anisotropy_winding_001() {
    check_loop(
        [0.0, 0.0, 1.0],
        E1,
        E2,
        |x, y| [14.0 * (x * x - y * y) / DEN, 20.0 * x * y / DEN],
        0.038,
        2.0,
    );
}
