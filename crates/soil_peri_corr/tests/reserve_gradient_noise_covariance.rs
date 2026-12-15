use soil_peri_corr::{
    shape,
    tensor::{Mat3, Vec3},
};
use std::array::from_fn;

const E1: Vec3 = [1.0, 0.0, 0.0];
const E2: Vec3 = [0.0, 1.0, 0.0];
const E3: Vec3 = [0.0, 0.0, 1.0];

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn sign(pattern: u32, bit: usize) -> f64 {
    if pattern & (1 << bit) == 0 {
        -1.0
    } else {
        1.0
    }
}

fn covariance(bits: usize, row_error: impl Fn(u32) -> Vec3) -> Mat3 {
    let count = 1_u32 << bits;
    let errors: Vec<_> = (0..count).map(row_error).collect();
    let mean: Vec3 = from_fn(|i| errors.iter().map(|e| e[i]).sum::<f64>() / f64::from(count));
    for component in mean {
        check(component, 0.0);
    }
    from_fn(|i| {
        from_fn(|j| {
            errors
                .iter()
                .map(|e| (e[i] - mean[i]) * (e[j] - mean[j]))
                .sum::<f64>()
                / f64::from(count)
        })
    })
}

fn check_covariance(actual: Mat3, numerator: Mat3, denominator: f64) {
    for (row, expected) in actual.into_iter().zip(numerator) {
        for (value, n) in row.into_iter().zip(expected) {
            check(value, n / denominator);
        }
    }
}

fn trace(c: Mat3) -> f64 {
    c[0][0] + c[1][1] + c[2][2]
}

#[test]
fn inverse_variance_weighting_reduces_deformation_row_noise() {
    let xi = [E1, E2, E3, [1.0, 1.0, 0.0], [0.0, 1.0, -1.0]];
    let sd = [1.0, 0.5, 1.0, 0.5, 1.0];
    let recover = |weights: [f64; 5]| {
        covariance(xi.len(), |pattern| {
            let mut y = xi;
            for (i, bond) in y.iter_mut().enumerate() {
                bond[0] += sign(pattern, i) * sd[i];
            }
            let f =
                shape::deformation_gradient(&xi, &y, &weights, &weights).expect("full-rank family");
            from_fn(|j| f[0][j] - E1[j])
        })
    };

    let weighted = recover([1.0, 2.0, 1.0, 2.0, 1.0]);
    check_covariance(
        weighted,
        [[17.0, -8.0, -4.0], [-8.0, 10.0, 5.0], [-4.0, 5.0, 29.0]],
        53.0,
    );
    let unit = recover([1.0; 5]);
    check(trace(weighted), 56.0 / 53.0);
    check(trace(unit), 167.0 / 128.0);
    assert!(trace(unit) > trace(weighted));
}

#[test]
fn antipodal_bonds_cancel_shared_center_velocity_noise() {
    let recover = |xi: &[Vec3]| {
        let unit = vec![1.0; xi.len()];
        covariance(xi.len() + 1, |pattern| {
            let center = sign(pattern, xi.len());
            let velocity: Vec<_> = (0..xi.len())
                .map(|i| [sign(pattern, i) - center, 0.0, 0.0])
                .collect();
            shape::velocity_gradient(xi, &velocity, &unit, &unit).expect("full-rank family")[0]
        })
    };

    let xi = [E1, E2, E3, [1.0, 1.0, -1.0]];
    check_covariance(
        recover(&xi),
        [[7.0, 3.0, 5.0], [3.0, 7.0, 5.0], [5.0, 5.0, 7.0]],
        4.0,
    );
    let mut paired = xi.to_vec();
    paired.extend(xi.map(|bond| bond.map(|x| -x)));
    check_covariance(
        recover(&paired),
        [[3.0, -1.0, 1.0], [-1.0, 3.0, 1.0], [1.0, 1.0, 3.0]],
        8.0,
    );
}
