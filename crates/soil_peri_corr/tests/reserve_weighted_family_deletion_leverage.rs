use soil_peri_corr::shape::{deformation_gradient, shape_tensor};
use soil_peri_corr::tensor::{det, mul_vec, Vec3};

const TOL: f64 = 1e-11;
const XI: [Vec3; 6] = [
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 1., 0.],
    [0., 1., 1.],
    [1., 0., 1.],
];
const Y: [Vec3; 6] = [
    XI[0],
    XI[1],
    XI[2],
    [2., 1., 0.],
    [0., 2., 1.],
    [1., 0., 2.],
];
const OMEGA: [f64; 6] = [1., 2., 3., 4., 5., 6.];
const VOL: [f64; 6] = [1., 2., 3., 4., 5., 6.];

fn without<T: Copy>(values: &[T], i: usize) -> Vec<T> {
    let mut kept = values.to_vec();
    kept.remove(i);
    kept
}

fn triple_weights() -> (f64, [f64; 6]) {
    let weight = |i: usize| OMEGA[i] * VOL[i];
    let mut total = 0.;
    let mut containing = [0.; 6];
    for (i, a) in XI.iter().enumerate() {
        for (j, b) in XI.iter().enumerate().skip(i + 1) {
            for (k, c) in XI.iter().enumerate().skip(j + 1) {
                let triple = a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]);
                let term = weight(i) * weight(j) * weight(k) * triple * triple;
                total += term;
                for index in [i, j, k] {
                    containing[index] += term;
                }
            }
        }
    }
    (total, containing)
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "actual={actual}, expected={expected}"
    );
}

#[test]
fn shape_determinant_matches_surviving_triple_weights() {
    let (total, containing) = triple_weights();
    close(det(&shape_tensor(&XI, &OMEGA, &VOL)), total);
    for (i, removed) in containing.into_iter().enumerate() {
        let reduced = shape_tensor(&without(&XI, i), &without(&OMEGA, i), &without(&VOL, i));
        assert!(total - removed > 0.);
        close(det(&reduced), total - removed);
    }
}

#[test]
fn deletion_residuals_match_triple_weight_leverage() {
    let (total, containing) = triple_weights();
    let all = deformation_gradient(&XI, &Y, &OMEGA, &VOL).expect("full family spans R3");
    let mut sum = 0.;
    for (i, mass) in containing.into_iter().enumerate() {
        let h = mass / total;
        assert!(h > 0. && h < 1., "bond {i}: leverage={h}");
        sum += h;
        let reduced = deformation_gradient(
            &without(&XI, i),
            &without(&Y, i),
            &without(&OMEGA, i),
            &without(&VOL, i),
        )
        .expect("remaining bonds span R3");
        let fitted = mul_vec(&all, &XI[i]);
        let held_out = mul_vec(&reduced, &XI[i]);
        for (d, &observed) in Y[i].iter().enumerate() {
            let residual = observed - fitted[d];
            let deleted = observed - held_out[d];
            assert!(
                residual.abs() > TOL && deleted.abs() > TOL,
                "bond {i}, component {d}"
            );
            close(deleted, residual / (1. - h));
        }
    }
    close(sum, 3.);
}
