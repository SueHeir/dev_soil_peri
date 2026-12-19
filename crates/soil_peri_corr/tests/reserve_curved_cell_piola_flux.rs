use soil_peri_corr::tensor::{det, dot, inverse, mul, mul_vec, scale, transpose, Mat3, Vec3};

const B: Mat3 = [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]];

fn cofactor([x, y, z]: Vec3) -> Mat3 {
    let f = mul(
        &B,
        &[
            [1.0, z / 4.0, y / 4.0],
            [z / 4.0, 1.0, x / 4.0],
            [y / 4.0, x / 4.0, 1.0],
        ],
    );
    let jac = det(&f);
    assert!(
        jac.is_finite() && jac > 0.0,
        "det F = {jac} at ({x}, {y}, {z})"
    );
    let c = scale(
        &transpose(&inverse(&f).expect("invertible cell Jacobian")),
        jac,
    );
    assert!(c.iter().flatten().all(|v| v.is_finite()));
    c
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn cofactor_rows_have_zero_divergence() {
    let point = [0.25, 0.5, 0.75];
    let h = 1.0 / 16.0;
    let mut divergence = [0.0; 3];
    let first_row = [-1.0 / 32.0, 1.0 / 64.0, 1.0 / 64.0];
    for (j, expected) in first_row.into_iter().enumerate() {
        let mut plus = point;
        let mut minus = point;
        plus[j] += h;
        minus[j] -= h;
        let cp = cofactor(plus);
        let cm = cofactor(minus);
        for (i, sum) in divergence.iter_mut().enumerate() {
            let derivative = (cp[i][j] - cm[i][j]) / (2.0 * h);
            if i == 0 {
                assert_close(derivative, expected);
            }
            *sum += derivative;
        }
    }
    for sum in divergence {
        assert_close(sum, 0.0);
    }
}

#[test]
fn outward_position_flux_equals_three_times_analytic_volume() {
    let offset = 0.5 / 3.0_f64.sqrt();
    let nodes = [0.5 - offset, 0.5 + offset];
    let mut flux = 0.0;
    for axis in 0..3 {
        for (side, sign) in [(0.0, -1.0), (1.0, 1.0)] {
            let mut normal = [0.0; 3];
            normal[axis] = sign;
            for u in nodes {
                for v in nodes {
                    let mut point = [0.0; 3];
                    point[axis] = side;
                    point[(axis + 1) % 3] = u;
                    point[(axis + 2) % 3] = v;
                    let [x, y, z] = point;
                    let r = mul_vec(&B, &[x + y * z / 4.0, y + z * x / 4.0, z + x * y / 4.0]);
                    let area = mul_vec(&cofactor(point), &normal);
                    let integrand = dot(&r, &area);
                    assert!(integrand.is_finite());
                    flux += 0.25 * integrand;
                }
            }
        }
    }
    assert_close(flux, 723.0 / 256.0);
}
