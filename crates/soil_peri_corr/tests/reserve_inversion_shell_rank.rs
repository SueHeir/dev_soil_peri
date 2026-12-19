use soil_peri_corr::{
    shape::{deformation_gradient, shape_tensor},
    tensor::{det, Mat3, Vec3},
};

const TOL: f64 = 1e-12;

fn inverted_bond([x, y, z]: Vec3) -> Vec3 {
    // Inversion fixes c = (1, 0, 0).
    let u = 1.0 + x;
    let r2 = u * u + y * y + z * z;
    [u / r2 - 1.0, y / r2, z / r2]
}

fn assert_diagonal(matrix: &Mat3, diagonal: Vec3) {
    for (i, row) in matrix.iter().enumerate() {
        for (j, &actual) in row.iter().enumerate() {
            let expected = if i == j { diagonal[i] } else { 0.0 };
            assert!(
                actual.is_finite() && (actual - expected).abs() <= TOL,
                "entry ({i}, {j}): expected {expected}, got {actual}"
            );
        }
    }
}

#[test]
fn axial_shell_orientation_changes_across_the_pole() {
    let unit = [1.0; 6];
    for h in [0.25, 0.75, 1.25] {
        let xi = [
            [h, 0.0, 0.0],
            [-h, 0.0, 0.0],
            [0.0, h, 0.0],
            [0.0, -h, 0.0],
            [0.0, 0.0, h],
            [0.0, 0.0, -h],
        ];
        let y = xi.map(inverted_bond);
        let f = deformation_gradient(&xi, &y, &unit, &unit).expect("axial bonds span R³");
        let transverse = 1.0 / (1.0 + h * h);
        assert_diagonal(&f, [-1.0 / (1.0 - h * h), transverse, transverse]);
        let d = det(&f);
        assert!(
            (h < 1.0 && d < 0.0) || (h > 1.0 && d > 0.0),
            "h={h}, det={d}"
        );
    }
}

#[test]
fn cube_shell_maps_to_a_plane_with_rank_two_gradient() {
    let a = 1.0 / 3.0_f64.sqrt();
    let xi: [Vec3; 8] =
        std::array::from_fn(|i| [1, 2, 4].map(|bit| if i & bit == 0 { -a } else { a }));
    let unit = [1.0; 8];
    assert_diagonal(&shape_tensor(&xi, &unit, &unit), [8.0 / 3.0; 3]);
    let y = xi.map(inverted_bond);
    for bond in y {
        let mapped_x = 1.0 + bond[0];
        assert!((mapped_x - 0.5).abs() <= TOL, "mapped x={mapped_x}");
    }

    let f = deformation_gradient(&xi, &y, &unit, &unit).expect("cube bonds span R³");
    // Pairing xi_x = ±a averages the transverse scales to 1/(2(1-a²)) = 3/4.
    let transverse = 0.5 * (1.0 / (2.0 + 2.0 * a) + 1.0 / (2.0 - 2.0 * a));
    assert_diagonal(&f, [0.0, transverse, transverse]);
}
