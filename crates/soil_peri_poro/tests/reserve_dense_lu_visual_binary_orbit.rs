use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::{FRAC_PI_2, PI};

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

fn position(e: f64) -> [f64; 2] {
    [e.cos() - 0.6, 0.8 * e.sin()]
}

fn velocity(e: f64) -> [f64; 2] {
    let radius = 1.0 - 0.6 * e.cos();
    [-e.sin() / radius, 0.8 * e.cos() / radius]
}

#[test]
fn sky_positions_recover_focus_geometry_and_held_out_point() {
    let rows = [0.0, FRAC_PI_2, PI].map(|e| {
        let [x, y] = position(e);
        [1.0, x, y]
    });
    let lu = DenseLu::factor(3, rows.concat());
    let mut scratch = [0.0; 3];
    let mut east = [0.0; 3];
    let mut north = [0.0; 3];
    lu.solve_with_scratch(&[3.2, -1.4, -2.8], &mut scratch, &mut east);
    lu.solve_with_scratch(&[0.6, -2.2, -7.4], &mut scratch, &mut north);
    let [x0, a, b] = east;
    let [y0, c, d] = north;
    check(x0, 2.0);
    check(y0, -1.0);

    let det = a * d - b * c;
    let gram_trace = a * a + b * b + c * c + d * d;
    let discriminant = gram_trace * gram_trace - 4.0 * det * det;
    let semimajor = ((gram_trace + discriminant.sqrt()) / 2.0).sqrt();
    check(semimajor, 5.0);
    check(det / semimajor.powi(2), 0.5);

    let [x, y] = position(3.0 * FRAC_PI_2);
    check(x0 + a * x + b * y, 1.8);
    check(y0 + c * x + d * y, -4.6);
}

#[test]
fn sky_velocities_recover_projected_area_rate_and_acceleration() {
    let lu = DenseLu::factor(2, [0.0, FRAC_PI_2].map(velocity).concat());
    let mut scratch = [0.0; 2];
    let mut east = [0.0; 2];
    let mut north = [0.0; 2];
    lu.solve_with_scratch(&[-4.0, -3.0], &mut scratch, &mut east);
    lu.solve_with_scratch(&[3.0, -4.0], &mut scratch, &mut north);
    let project = |[x, y]: [f64; 2]| [east[0] * x + east[1] * y, north[0] * x + north[1] * y];

    for e in [0.37, 1.9, 4.2] {
        let [x, y] = project(position(e));
        let [vx, vy] = project(velocity(e));
        check(x * vy - y * vx, 10.0);

        let (sin, cos) = e.sin_cos();
        let radius = 1.0 - 0.6 * cos;
        let e_dot = 1.0 / radius;
        let e_ddot = -0.6 * sin * e_dot.powi(3);
        let [ax, ay] = project([
            -cos * e_dot.powi(2) - sin * e_ddot,
            0.8 * (-sin * e_dot.powi(2) + cos * e_ddot),
        ]);
        check(ax, -x / radius.powi(3));
        check(ay, -y / radius.powi(3));
    }
}
