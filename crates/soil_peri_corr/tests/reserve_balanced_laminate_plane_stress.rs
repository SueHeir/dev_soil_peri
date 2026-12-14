use soil_peri_corr::{
    tensor::{inverse, transpose, Mat3},
    Orthotropic,
};

#[track_caller]
fn check(actual: f64, expected: f64) {
    let tolerance = (1e-12 * expected.abs().max(1.0)).min(1e-10);
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance,
        "actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

fn reduced(degrees: f64) -> Mat3 {
    let material = Orthotropic::from_engineering(120.0, 30.0, 20.0, 0.2, 0.15, 0.1, 12.0, 9.0, 7.0)
        .expect("positive definite material");
    let (s, c) = degrees.to_radians().sin_cos();
    let k = material
        .stiffness_voigt([c, s, 0.0], [-s, c, 0.0])
        .expect("valid frame");
    assert!(k.iter().flatten().all(|v| v.is_finite()));
    assert!(k[2][2] > 0.0);
    for i in [0, 1, 2, 5] {
        for j in [3, 4] {
            check(k[i][j], 0.0);
            check(k[j][i], 0.0);
        }
    }
    let plane = [0, 1, 5];
    let q = plane.map(|i| plane.map(|j| k[i][j] - k[i][2] * k[2][j] / k[2][2]));
    assert!(q.iter().flatten().all(|v| v.is_finite()));
    q
}

fn compliance_reference(degrees: f64) -> Mat3 {
    let (s, c) = degrees.to_radians().sin_cos();
    let (cc, ss, cs) = (c * c, s * s, c * s);
    let unit_stresses = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let columns = unit_stresses.map(|[xx, yy, xy]| {
        let sigma1 = cc * xx + ss * yy + 2.0 * cs * xy;
        let sigma2 = ss * xx + cc * yy - 2.0 * cs * xy;
        let tau12 = cs * (yy - xx) + (cc - ss) * xy;

        let eps1 = sigma1 / 120.0 - (0.2 / 120.0) * sigma2;
        let eps2 = sigma2 / 30.0 - (0.2 / 120.0) * sigma1;
        let gamma12 = tau12 / 12.0;
        [
            cc * eps1 + ss * eps2 - cs * gamma12,
            ss * eps1 + cc * eps2 + cs * gamma12,
            2.0 * cs * (eps1 - eps2) + (cc - ss) * gamma12,
        ]
    });
    inverse(&transpose(&columns)).expect("invertible plane-stress compliance")
}

#[test]
fn off_axis_plane_stress_matches_rotated_compliance() {
    let [plus, minus] = [30.0, -30.0].map(|degrees| {
        let q = reduced(degrees);
        let expected = compliance_reference(degrees);
        for (row, reference) in q.iter().zip(expected) {
            for (&actual, target) in row.iter().zip(reference) {
                check(actual, target);
            }
        }
        q
    });
    for i in [0, 1] {
        assert!(plus[i][2].abs() > 1e-10 && plus[i][2] * minus[i][2] < 0.0);
        check(plus[i][2], -minus[i][2]);
    }
}

#[test]
fn equal_thickness_zero_and_plus_minus_sixty_have_isotropic_in_plane_stiffness() {
    let [zero, plus, minus] = [0.0, 60.0, -60.0].map(reduced);
    let q = [0, 1, 2].map(|i| [0, 1, 2].map(|j| (zero[i][j] + plus[i][j] + minus[i][j]) / 3.0));
    check(q[0][0], q[1][1]);
    check(q[0][1], q[1][0]);
    for i in [0, 1] {
        check(q[i][2], 0.0);
        check(q[2][i], 0.0);
    }
    check(2.0 * q[2][2], q[0][0] - q[0][1]);
    let expected_sum = (120.0 + 30.0 + 2.0 * 0.2 * 30.0) / (2.0 * (1.0 - 0.2 * 0.2 * 30.0 / 120.0));
    check(q[0][0] + q[0][1], expected_sum);
}
