use soil_peri_poro::fixed_stress::DenseLu;
use std::array::from_fn;

type Point = [f64; 3];

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

fn sub(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross([x, y, z]: Point, [u, v, w]: Point) -> Point {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

#[test]
fn bordered_distances_preserve_exterior_circumcenter() {
    let points = [[0., 0., 0.], [2., 0., 0.], [0., 4., 0.], [0., 0., 6.]];
    let mut matrix = vec![1.; 25];
    matrix[24] = 0.;
    for (i, p) in points.iter().enumerate() {
        for (j, q) in points.iter().enumerate() {
            let edge = sub(*p, *q);
            matrix[5 * i + j] = dot(edge, edge);
        }
    }
    let mut solution = [0.; 5];
    DenseLu::factor(5, matrix).solve_with_scratch(
        &[0., 0., 0., 0., 1.],
        &mut [0.; 5],
        &mut solution,
    );
    let weights = &solution[..4];
    for (&weight, expected) in weights.iter().zip([-0.5, 0.5, 0.5, 0.5]) {
        check(weight, expected);
    }
    check(weights.iter().sum(), 1.);
    check(solution[4], -28.);

    let center: Point = from_fn(|axis| points.iter().zip(weights).map(|(p, w)| p[axis] * w).sum());
    // Each axis edge fixes one coordinate by its perpendicular bisector.
    for (coordinate, expected) in center.into_iter().zip([1., 2., 3.]) {
        check(coordinate, expected);
    }
    for p in points {
        let offset = sub(p, center);
        check(dot(offset, offset), 14.);
    }
}

#[test]
fn translated_disphenoid_has_four_interior_tangencies() {
    let translation = [4., -3., 7.];
    let points: [Point; 4] = [[1., 2., 3.], [1., -2., -3.], [-1., 2., -3.], [-1., -2., 3.]]
        .map(|p| from_fn(|i| p[i] + translation[i]));
    let mut matrix = Vec::with_capacity(16);
    let mut rhs = [0.; 4];
    let mut faces = Vec::with_capacity(4);
    for i in 0..4 {
        let [a, b, c] = [1, 2, 3].map(|k| points[(i + k) % 4]);
        let u = sub(b, a);
        let v = sub(c, a);
        let raw = cross(u, v);
        let length = dot(raw, raw).sqrt();
        let mut n = raw.map(|x| x / length);
        if dot(n, sub(points[i], a)) > 0. {
            n = n.map(|x| -x);
        }
        matrix.extend(n);
        matrix.push(1.);
        rhs[i] = dot(n, a);
        faces.push((a, u, v, n));
    }
    let mut solution = [0.; 4];
    DenseLu::factor(4, matrix).solve_with_scratch(&rhs, &mut [0.; 4], &mut solution);
    let [x, y, z, radius] = solution;
    let center = [x, y, z];
    // The three half-turn axes intersect at the translation.
    for (coordinate, expected) in center.into_iter().zip(translation) {
        check(coordinate, expected);
    }
    let (volume, area) = (16., 56.);
    check(radius, 3. * volume / area);

    for (a, u, v, n) in faces {
        let foot = from_fn(|i| center[i] + radius * n[i]);
        let d = sub(foot, a);
        check(dot(n, d), 0.);
        let uu = dot(u, u);
        let uv = dot(u, v);
        let vv = dot(v, v);
        let du = dot(d, u);
        let dv = dot(d, v);
        let det = uu * vv - uv * uv;
        let beta = (du * vv - dv * uv) / det;
        let gamma = (dv * uu - du * uv) / det;
        for weight in [1. - beta - gamma, beta, gamma] {
            assert!(
                weight.is_finite() && weight > 0.,
                "non-interior foot: {foot:?}"
            );
        }
    }
}
