use soil_peri_corr::{
    force_state::{correspondence_force_states, net_force_density},
    shape::shape_tensor,
    tensor::{inverse, Mat3, Vec3},
};

fn family(stress: Mat3, bonds: &[Vec3], weights: &[f64], volumes: &[f64]) -> Vec<Vec3> {
    let k_inv =
        inverse(&shape_tensor(bonds, weights, volumes)).expect("family spans three dimensions");
    correspondence_force_states(&stress, &k_inv, bonds, weights)
}

fn check(point: Vec3, actual: Vec3, expected: Vec3) {
    for component in 0..3 {
        let error = (actual[component] - expected[component]).abs();
        assert!(error.is_finite() && error <= 1e-10,
            "at {point:?}, component {component}: got {actual:?}, expected {expected:?}, error {error}");
    }
}

#[test]
fn tetrahedron_nodal_forces_match_barycentric_stress_assembly() {
    let points = [[0., 0., 0.], [2., 0., 0.], [1., 2., 0.], [0., 1., 2.]];
    let volumes = [1., 2., 3., 4.];
    let neighbors = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
    let gradients_times_eight = [[-4., -2., -3.], [4., -2., 1.], [0., 4., -2.], [0., 0., 4.]];
    let stresses = [0., 1., 2., 3.].map(|i| [[1., i, 2.], [-1., 3., i], [i, 1., 4.]]);

    let mut directed = [[[0.; 3]; 4]; 4];
    for (i, js) in neighbors.into_iter().enumerate() {
        let bonds = js.map(|j: usize| std::array::from_fn(|k| points[j][k] - points[i][k]));
        let weights = js.map(|j| (1 + 2 * i + j) as f64);
        let states = family(stresses[i], &bonds, &weights, &js.map(|j| volumes[j]));
        for (slot, j) in js.into_iter().enumerate() {
            directed[i][j] = states[slot];
        }
    }

    let weighted_stress: Mat3 = std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..4).map(|j| volumes[j] * stresses[j][r][c]).sum())
    });
    for (i, js) in neighbors.into_iter().enumerate() {
        let outgoing = js.map(|j| directed[i][j]);
        let incoming = js.map(|j| directed[j][i]);
        let density = net_force_density(&outgoing, &incoming, &js.map(|j| volumes[j]));
        let [a, b, c] = gradients_times_eight[i];
        let expected = weighted_stress.map(|[u, v, w]| -(u * a + v * b + w * c) / 8.);
        check(points[i], density.map(|d| volumes[i] * d), expected);
    }
}

#[test]
fn axial_lattice_density_includes_cubic_truncation_terms() {
    let center = [1., -2., 3.];
    let bonds = [
        [2., 0., 0.],
        [-2., 0., 0.],
        [0., 3., 0.],
        [0., -3., 0.],
        [0., 0., 4.],
        [0., 0., -4.],
    ];
    let weights = [3., 3., 2., 2., 1., 1.];
    let volumes = [1.; 6];
    let states_at = |[x, y, z]: Vec3| {
        let stress = [
            [x * x * x, x * y, z * z],
            [y * z, y * y * y, x * z],
            [x * z, y * z, z * z * z],
        ];
        family(stress, &bonds, &weights, &volumes)
    };
    let outgoing = states_at(center);
    let reverse = [1, 0, 3, 2, 5, 4];
    let incoming: [Vec3; 6] = std::array::from_fn(|j| {
        let neighbor = std::array::from_fn(|k| center[k] + bonds[j][k]);
        states_at(neighbor)[reverse[j]]
    });
    let density = net_force_density(&outgoing, &incoming, &volumes);
    let [x, y, z] = center;
    check(
        center,
        density,
        [
            3. * x * x + 4. + x + 2. * z,
            3. * y * y + 9. + x,
            2. * z + 3. * z * z + 16.,
        ],
    );
}
