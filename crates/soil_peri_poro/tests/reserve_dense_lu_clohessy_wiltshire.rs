use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

type Row = [f64; 6];

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn position_rows(t: f64) -> [Row; 3] {
    let (sin, cos) = t.sin_cos();
    [
        [cos, sin, 1.0, 0.0, 0.0, 0.0],
        [-2.0 * sin, 2.0 * cos, -1.5 * t, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, cos, sin],
    ]
}

fn velocity([a, b, c, _, e, f]: Row, t: f64) -> [f64; 3] {
    let (sin, cos) = t.sin_cos();
    [
        -a * sin + b * cos,
        -2.0 * a * cos - 2.0 * b * sin - 1.5 * c,
        -e * sin + f * cos,
    ]
}

fn dot<const N: usize>(u: [f64; N], v: [f64; N]) -> f64 {
    u.iter().zip(v).map(|(x, y)| x * y).sum()
}

fn solve(rows: [Row; 6], rhs: Row) -> Row {
    let lu = DenseLu::factor(6, rows.concat());
    let mut coeffs = [0.0; 6];
    let mut scratch = [0.0; 6];
    lu.solve_with_scratch(&rhs, &mut scratch, &mut coeffs);
    assert!(coeffs.iter().chain(&scratch).all(|x| x.is_finite()));
    for (row, target) in rows.iter().zip(rhs) {
        check(dot(*row, coeffs), target);
    }
    coeffs
}

#[test]
fn quarter_period_rendezvous_velocities() {
    let [x0, y0, z0] = position_rows(0.0);
    let [x1, y1, z1] = position_rows(FRAC_PI_2);
    let coeffs = solve([x0, y0, z0, x1, y1, z1], [1.0, -2.0, 3.0, 0.0, 0.0, 0.0]);

    let k = 4.0 / (4.0 - 3.0 * PI / 4.0);
    let [vx, vy, vz] = velocity(coeffs, 0.0);
    check(vx, -k);
    check(vy, -2.0 + k / 2.0);
    check(vz, 0.0);
    let [vx, vy, vz] = velocity(coeffs, FRAC_PI_2);
    check(vx, k - 1.0);
    check(vy, k / 2.0);
    check(vz, -3.0);
}

#[test]
fn mixed_constraints_give_drift_free_circular_formation() {
    let [x0, y0, z0] = position_rows(0.0);
    let [_, y1, z1] = position_rows(FRAC_PI_2);
    let [_, y2, _] = position_rows(TAU);
    let coeffs = solve(
        [x0, y0, z0, y1, z1, y2],
        [2.0, 0.0, 12.0_f64.sqrt(), -4.0, 0.0, 0.0],
    );

    check(coeffs[2], 0.0);
    let [vx, vy, vz] = velocity(coeffs, 0.0);
    check(vx, 0.0);
    check(vy, -4.0);
    check(vz, 0.0);

    for i in 0..=16 {
        let t = TAU * f64::from(i) / 16.0;
        let position = position_rows(t).map(|row| dot(row, coeffs));
        let [x, y, z] = position;
        check(x * x + y * y + z * z, 16.0);
        check(z, 3.0_f64.sqrt() * x);
        check(dot(position, velocity(coeffs, t)), 0.0);
    }
}
