use soil_peri_corr::tensor::{det, inverse, mul_vec, transpose, Mat3, Vec3};

const H: Mat3 = [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]];
const TOL: f64 = 1e-12;

fn normalize(v: Vec3) -> Vec3 {
    assert!(
        v.iter().all(|x| x.is_finite()),
        "nonfinite coordinates: {v:?}"
    );
    let scale = v.map(f64::abs).into_iter().fold(0.0, f64::max);
    assert!(scale.is_finite() && scale > 0.0, "invalid scale: {scale}");
    v.map(|x| x / scale)
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    normalize([
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ])
}

fn assert_direction(actual: Vec3, expected: Vec3) {
    let expected = normalize(expected);
    let matches = [1.0, -1.0]
        .into_iter()
        .any(|sign| (0..3).all(|i| (actual[i] - sign * expected[i]).abs() <= TOL));
    assert!(matches, "got {actual:?}, expected ±{expected:?}");
}

#[test]
fn pascal_opposite_side_intersections_are_collinear() {
    let points = [-3.0, -1.0, 0.0, 1.0, 2.0, 4.0].map(|t| mul_vec(&H, &[1.0, t, t * t]));
    let sides: [Vec3; 6] = std::array::from_fn(|i| cross(points[i], points[(i + 1) % 6]));
    let intersections = std::array::from_fn(|i| cross(sides[i], sides[i + 3]));

    let residual = det(&transpose(&intersections));
    assert!(residual.abs() <= TOL, "Pascal determinant: {residual}");
    assert_direction(
        cross(intersections[0], intersections[1]),
        [6.0, -13.0, 10.0],
    );
}

#[test]
fn brianchon_opposite_vertex_diagonals_are_concurrent() {
    let dual = transpose(&inverse(&H).expect("H must be invertible"));
    let tangents = [-2.0, 0.0, 1.0, 2.0, 3.0, 5.0].map(|t| mul_vec(&dual, &[t * t, -2.0 * t, 1.0]));
    let vertices: [Vec3; 6] = std::array::from_fn(|i| cross(tangents[i], tangents[(i + 1) % 6]));
    let diagonals = std::array::from_fn(|i| cross(vertices[i], vertices[i + 3]));

    let residual = det(&transpose(&diagonals));
    assert!(residual.abs() <= TOL, "Brianchon determinant: {residual}");
    assert_direction(cross(diagonals[0], diagonals[1]), [35.0, 81.0, 134.0]);
}
