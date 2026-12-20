use soil_peri_poro::DenseLu;
use std::f64::consts::TAU;

const TOL: f64 = 1e-10;

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{actual} differs from {expected} by more than {tol}"
    );
}

fn solve(a: [f64; 4], b: [f64; 2]) -> [f64; 2] {
    let mut x = [0.0; 2];
    DenseLu::factor(2, a.to_vec()).solve_with_scratch(&b, &mut [0.0; 2], &mut x);
    let r = a[0] * x[0] + a[1] * x[1] - b[0];
    let i = a[2] * x[0] + a[3] * x[1] - b[1];
    close(r.hypot(i), 0.0, TOL);
    x
}

fn characteristic((x, y): (f64, f64), k: f64, c: f64, t: f64) -> (f64, f64) {
    let amplitude = (-x * t).exp();
    (
        x * x - y * y + c * x + 1.0 + k * (1.0 - amplitude * (y * t).cos()),
        2.0 * x * y + c * y + k * amplitude * (y * t).sin(),
    )
}

#[test]
fn neutral_branches_repeat_depth_after_one_period() {
    for w in [1.2_f64, 1.5] {
        let d = w * w - 1.0;
        let expected_k = (d * d + (0.2 * w).powi(2)) / (2.0 * d);
        let [(t1, k1), (t2, k2)] = [1.0, 2.0].map(|n| {
            let t = (TAU * n - 2.0 * (d / (0.2 * w)).atan()) / w;
            let (sin, cos) = (w * t).sin_cos();
            let [k, c] = solve([1.0 - cos, 0.0, sin, w], [d, 0.0]);
            close(c, 0.2, TOL);
            close(k, expected_k, TOL);
            let (r, i) = characteristic((0.0, w), k, c, t);
            close(r.hypot(i), 0.0, TOL);
            (t, k)
        });
        close(k2, k1, TOL);
        close(t2 - t1, TAU / w, TOL);
    }
}

fn nearby_root(k: f64, t: f64) -> (f64, f64) {
    let (mut x, mut y) = (0.0, 1.5);
    for _ in 0..5 {
        let (r, i) = characteristic((x, y), k, 0.2, t);
        let scale = k * t * (-x * t).exp();
        let a = 2.0 * x + 0.2 + scale * (y * t).cos();
        let b = 2.0 * y - scale * (y * t).sin();
        let norm_sq = a * a + b * b;
        assert!(norm_sq.is_finite() && norm_sq > 0.0);
        x -= (r * a + i * b) / norm_sq;
        y -= (i * a - r * b) / norm_sq;
    }
    let (r, i) = characteristic((x, y), k, 0.2, t);
    close(r.hypot(i), 0.0, TOL);
    (x, y)
}

#[test]
fn local_crossing_speed_matches_centered_root_differences() {
    let (w, k, c, h) = (1.5, 0.661, 0.2, 1e-5);
    for t in [2.4084550766876798, 6.597245281474071] {
        let (r, i) = characteristic((0.0, w), k, c, t);
        close(r.hypot(i), 0.0, TOL);
        let (sin, cos) = (w * t).sin_cos();
        let a = c + k * t * cos;
        let b = 2.0 * w - k * t * sin;
        let [dx, dy] = solve([a, -b, b, a], [cos - 1.0, -sin]);

        let (xm, ym) = nearby_root(k - h, t);
        let (xp, yp) = nearby_root(k + h, t);
        close(dx, (xp - xm) / (2.0 * h), 1e-8);
        close(dy, (yp - ym) / (2.0 * h), 1e-8);
        assert!(
            dx > 0.0 && xm < 0.0 && xp > 0.0,
            "T={t}: dx={dx}, xm={xm}, xp={xp}"
        );
    }
}
