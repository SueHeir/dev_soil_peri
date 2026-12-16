use soil_peri_corr::Orthotropic;
use std::f64::consts::PI;

const TOL: f64 = 1e-11;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0).unwrap()
}

fn stress(law: &Orthotropic, xx: f64, xy: f64, yy: f64) -> [[f64; 3]; 3] {
    let p = 0.25 * (xx + yy);
    let shear = 1.25 * xy / 5.0;
    let strain = [
        [(1.25 * xx - p) / 5.0, shear, 0.0],
        [shear, (1.25 * yy - p) / 5.0, 0.0],
        [0.0, 0.0, -p / 5.0],
    ];
    let s = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .unwrap();
    assert!(s.iter().flatten().all(|v| v.is_finite()));
    s
}

fn simpson<const N: usize>(half_width: f64, sample: impl Fn(f64) -> [f64; N]) -> [f64; N] {
    const PANELS: usize = 2048;
    let h = 2.0 * half_width / PANELS as f64;
    let mut sum = [0.0; N];
    for i in 0..=PANELS {
        let weight = match i {
            0 | PANELS => 1.0,
            _ if i % 2 == 0 => 2.0,
            _ => 4.0,
        };
        let values = sample(i as f64 * h - half_width);
        for (total, value) in sum.iter_mut().zip(values) {
            *total += weight * value;
        }
    }
    sum.map(|v| v * h / 3.0)
}

#[test]
fn oblique_cut_balances_upper_point_load() {
    let law = material();
    let (nx, ny) = (0.6, 0.8);
    let [fx, fy] = simpson(15.0_f64.sqrt() / 4.0, |q| {
        let x = 0.25 * nx - q * ny;
        let y = 0.25 * ny + q * nx;
        let (mut xx, mut xy, mut yy) = (1.0, 0.0, 1.0);
        for k in [1.0, -1.0] {
            let dy = y - k;
            let r2 = x * x + dy * dy;
            let factor = 2.0 * (1.0 - k * y) / (r2 * r2);
            xx -= factor * x * x;
            xy -= factor * x * dy;
            yy -= factor * dy * dy;
        }
        let s = stress(&law, xx, xy, yy);
        [s[0][0] * nx + s[0][1] * ny, s[1][0] * nx + s[1][1] * ny]
    });
    assert!(fx.is_finite() && fx.abs() <= TOL, "fx = {fx}");
    assert!(fy.is_finite() && (fy + PI).abs() <= TOL, "fy = {fy}");
}

#[test]
fn radial_arcs_reverse_center_stress_at_critical_half_angle() {
    let law = material();
    let center_xx = |a: f64| {
        let [integral] = simpson(a, |theta| {
            let (x, y) = theta.sin_cos();
            [stress(&law, 1.0 - 4.0 * x * x, -4.0 * x * y, 1.0 - 4.0 * y * y)[0][0]]
        });
        let mean = integral / (2.0 * a);
        assert!(mean.is_finite(), "a = {a}, mean = {mean}");
        mean
    };
    let (mut lo, mut hi) = (0.6, 1.2);
    assert!(center_xx(lo) > 0.0);
    assert!(center_xx(hi) < 0.0);
    for _ in 0..50 {
        let mid = (lo + hi) * 0.5;
        if center_xx(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let angle = (lo + hi) * 0.5;
    // The analytic average vanishes at the nonzero root of sin(2a) = a.
    let expected = 0.9477471335169905;
    assert!(
        angle.is_finite() && (angle - expected).abs() <= TOL,
        "angle = {angle}"
    );
}
