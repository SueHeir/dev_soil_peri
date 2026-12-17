use soil_peri_corr::{
    tensor::{dot, Mat3, Vec3},
    Orthotropic,
};
use std::array::from_fn;

const D: f64 = 1.0 / 128.0;
const I: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn cubic() -> Orthotropic {
    Orthotropic::from_engineering(30.0, 30.0, 30.0, 0.25, 0.25, 0.25, 8.0, 8.0, 8.0).unwrap()
}

fn response(material: &Orthotropic, n: Vec3, a: Vec3) -> (Mat3, Mat3) {
    let e = from_fn(|i| from_fn(|j| D * (I[i][j] + 0.5 * (a[i] * n[j] + n[i] * a[j]))));
    let s = material.pk2_from_strain(&e, I[0], I[1]).unwrap();
    assert!(s.iter().flatten().all(|x| x.is_finite()));
    (e, s)
}

fn traction(s: Mat3, n: Vec3) -> Vec3 {
    s.map(|row| dot(&row, &n) / D)
}

#[test]
fn symmetric_cuts_relax_to_equibiaxial_stress() {
    let material = cubic();
    for (n, expected_q, modulus) in [
        (I[2], -5.0 / 3.0, 40.0),
        ([1.0 / 3.0_f64.sqrt(); 3], -45.0 / 23.0, 720.0 / 23.0),
    ] {
        let stress = |q: f64| response(&material, n, n.map(|x| q * x)).1;
        let normal = |q| dot(&n, &traction(stress(q), n));
        let t0 = normal(0.0);
        let q = -2.0 * t0 / (t0 - normal(-2.0));
        check(q, expected_q);
        let s = stress(q);
        for i in 0..3 {
            for j in 0..3 {
                check(s[i][j] / D, modulus * (I[i][j] - n[i] * n[j]));
            }
        }
    }
}

fn solve(mut matrix: Mat3, mut rhs: Vec3) -> Vec3 {
    for k in 0..3 {
        let pivot = (k..3)
            .max_by(|&i, &j| matrix[i][k].abs().total_cmp(&matrix[j][k].abs()))
            .unwrap();
        matrix.swap(k, pivot);
        rhs.swap(k, pivot);
        let scale = matrix[k][k];
        assert!(scale.is_finite() && scale != 0.0);
        matrix[k] = matrix[k].map(|x| x / scale);
        rhs[k] /= scale;
        let row = matrix[k];
        for i in 0..3 {
            if i != k {
                let factor = matrix[i][k];
                matrix[i] = from_fn(|j| matrix[i][j] - factor * row[j]);
                rhs[i] -= factor * rhs[k];
            }
        }
    }
    rhs
}

#[test]
fn cut_236_requires_tangential_relaxation() {
    let material = cubic();
    let n = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
    let probe = |a| traction(response(&material, n, a).1, n);
    let base = probe([0.0; 3]);
    let probes = I.map(probe);
    let acoustic: Mat3 = from_fn(|i| from_fn(|j| probes[j][i] - base[i]));

    // Inverting the normal compliance gives C11=36, C12=12; C44=8.
    // Contracting C with n twice gives C44 I + (C12+C44) nn^T
    // + (C11-C12-2 C44) diag(n_i^2). The identity strain contributes 60 n.
    for i in 0..3 {
        check(base[i], 60.0 * n[i]);
        for j in 0..3 {
            check(
                acoustic[i][j],
                8.0 * I[i][j] + 20.0 * n[i] * n[j] + 8.0 * I[i][j] * n[i] * n[i],
            );
        }
    }
    let a = solve(acoustic, base.map(|x| -x));
    let expected = [-13804.0 / 18363.0, -6307.0 / 6121.0, -43036.0 / 30605.0];
    for i in 0..3 {
        check(a[i], expected[i]);
    }
    let normal = dot(&a, &n);
    let tangent = from_fn(|i| a[i] - normal * n[i]);
    let norm = dot(&tangent, &tangent).sqrt();
    assert!(norm.is_finite() && norm > 0.1);

    let (e, s) = response(&material, n, a);
    for t in traction(s, n) {
        check(t, 0.0);
    }
    let work: f64 = e.iter().zip(&s).map(|(er, sr)| dot(er, sr)).sum();
    check(work / (2.0 * D * D), 209032.0 / 6121.0);
}
