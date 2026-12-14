use soil_peri_corr::shape::{deformation_gradient, velocity_gradient};
use soil_peri_corr::tensor::Mat3;
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

fn check_gradient(actual: Mat3, expected: Mat3) {
    for i in 0..3 {
        for j in 0..3 {
            let error = (actual[i][j] - expected[i][j]).abs();
            assert!(
                error.is_finite() && error <= TOL,
                "entry [{i},{j}]: got {}, expected {}",
                actual[i][j],
                expected[i][j]
            );
        }
    }
}

#[test]
fn quadratic_displacement_aliases_to_opposite_strains_on_tetrahedra() {
    let positive = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let negative = positive.map(|bond| bond.map(|v| -v));
    let union = [positive, negative].concat();

    for (xi, d) in [
        (&positive[..], 2.0),
        (&negative[..], 0.0),
        (&union[..], 1.0),
    ] {
        let deformed: Vec<_> = xi
            .iter()
            .map(|&[x, y, z]| [x + y * z, y + z * x, z + x * y])
            .collect();
        let ones = vec![1.0; xi.len()];
        let gradient = deformation_gradient(xi, &deformed, &ones, &ones)
            .expect("each tetrahedron and their union must be full rank");
        check_gradient(gradient, [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]]);
    }
}

#[test]
fn weighted_velocity_gradient_has_a_diagonal_but_not_axial_null_mode() {
    let mut xi = Vec::new();
    let mut omega = Vec::new();
    for s in [-1.0, 1.0] {
        xi.extend([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]]);
        omega.extend([2.0; 3]);
        for t in [-1.0, 1.0] {
            xi.extend([[s, t, 0.0], [s, 0.0, t], [0.0, s, t]]);
            omega.extend([1.0; 3]);
        }
    }

    let a = [2.0, -1.0, 3.0];
    let sample = |[kx, ky, kz]: [f64; 3]| {
        let velocities: Vec<_> = xi
            .iter()
            .map(|&[x, y, z]| {
                let wave = (kx * x + ky * y + kz * z).sin();
                a.map(|v| v * wave)
            })
            .collect();
        assert!(velocities.iter().flatten().any(|v| v.abs() > TOL));
        velocity_gradient(&xi, &velocities, &omega, &[1.0; 18])
            .expect("weighted axial and face-diagonal family must be full rank")
    };

    let k: [f64; 3] = [0.4, 0.8, -1.1];
    let q =
        [0, 1, 2].map(|i| k[i].sin() * (1.0 + k[(i + 1) % 3].cos() + k[(i + 2) % 3].cos()) / 3.0);
    check_gradient(sample(k), a.map(|v| q.map(|d| v * d)));

    let theta = 2.0 * PI / 3.0;
    check_gradient(sample([theta; 3]), [[0.0; 3]; 3]);
    check_gradient(
        sample([theta, 0.0, 0.0]),
        a.map(|v| [v * theta.sin(), 0.0, 0.0]),
    );
}
