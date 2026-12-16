use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "expected {expected}, got {actual}, error {error}"
    );
}

fn fit(image: [[f64; 2]; 4]) -> [f64; 8] {
    let square = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    let mut matrix = Vec::with_capacity(64);
    for ([x, y], [u, v]) in square.into_iter().zip(image) {
        matrix.extend([x, y, 1., 0., 0., 0., -u * x, -u * y]);
        matrix.extend([0., 0., 0., x, y, 1., -v * x, -v * y]);
    }
    let mut entries = [0.; 8];
    DenseLu::factor(8, matrix).solve_with_scratch(&image.concat(), &mut [0.; 8], &mut entries);
    entries
}

#[test]
fn projected_square_center_jacobian_and_area() {
    let image = [[0., 0.], [1., 0.], [0.5, 0.5], [0., 0.5]];
    let [a, b, c, d, e, f, g, h] = fit(image);
    let weight = |x: f64, y: f64| g * x + h * y + 1.;
    let center_weight = weight(0.5, 0.5);
    check((0.5 * (a + b) + c) / center_weight, 1. / 3.);
    check((0.5 * (d + e) + f) / center_weight, 1. / 3.);

    let det = a * (e - f * h) - b * (d - f * g) + c * (d * h - e * g);
    for (x, y) in [(0.25, 0.125), (0.75, 0.5), (0.375, 0.875)] {
        check(det / weight(x, y).powi(3), 1. / (1. + y).powi(3));
    }

    // With g = 0, integrate det(H)/(1 + h*y)^3 over the unit square.
    check(g, 0.);
    let area = det * (1. - (1. + h).powi(-2)) / (2. * h);
    let mut twice_area = 0.;
    for i in 0..image.len() {
        let [x, y] = image[i];
        let [next_x, next_y] = image[(i + 1) % image.len()];
        twice_area += x * next_y - y * next_x;
    }
    check(area, 3. / 8.);
    check(area, twice_area.abs() / 2.);
}

#[test]
fn orthogonal_vanishing_points_recover_camera_metric() {
    let [a, b, c, d, e, f, g, h] = fit([
        [0., 0.],
        [12. / 11., 6. / 11.],
        [2., 2.],
        [6. / 7., 12. / 7.],
    ]);
    let [u1, v1] = [a / g, d / g];
    let [u2, v2] = [b / h, e / h];
    check(u1, 6.);
    check(v1, 3.);
    check(u2, -3.);
    check(v2, -6.);

    let focal = (-(u1 * u2 + v1 * v2)).sqrt();
    check(focal, 6.);
    let inverse_intrinsics = |x: f64, y: f64, z: f64| [x / focal, y / focal, z];
    let first = inverse_intrinsics(a, d, g);
    let second = inverse_intrinsics(b, e, h);
    let translation = inverse_intrinsics(c, f, 1.);
    let norm = first.iter().map(|x| x * x).sum::<f64>().sqrt();
    for (column, expected) in [
        (first, [2. / 3., 1. / 3., 2. / 3.]),
        (second, [1. / 3., 2. / 3., -2. / 3.]),
        (translation, [0., 0., 3.]),
    ] {
        for (value, target) in column.into_iter().zip(expected) {
            check(value / norm, target);
        }
    }
}
