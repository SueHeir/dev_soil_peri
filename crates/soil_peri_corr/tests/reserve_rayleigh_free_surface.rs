use soil_peri_corr::{tensor::Mat3, NeoHookean};
use std::array::from_fn;

type Complex = (f64, f64);
type Vector = [Complex; 3];

const I: Complex = (0.0, 1.0);
const ZERO: Complex = (0.0, 0.0);
const TOL: f64 = 2e-9;

fn product((r, s): Complex, (u, v): Complex) -> Complex {
    (r * u - s * v, r * v + s * u)
}

fn linear_stress(h: Mat3) -> Mat3 {
    let material = NeoHookean {
        lambda: 1.0,
        mu: 1.0,
    };
    let stress = |step: f64| {
        let f = from_fn(|i| {
            from_fn(|j| {
                let identity = if i == j { 1.0 } else { 0.0 };
                identity + step * h[i][j]
            })
        });
        let p = material.pk1(&f).expect("valid perturbation of identity");
        assert!(p.iter().flatten().all(|s| s.is_finite()));
        p
    };
    let plus = stress(1e-5);
    let minus = stress(-1e-5);
    let tangent: Mat3 = from_fn(|i| from_fn(|j| (plus[i][j] - minus[i][j]) / 2e-5));
    assert!(tangent.iter().flatten().all(|s| s.is_finite()));
    tangent
}

fn traction(v: Vector, d: Vector) -> Vector {
    let real = linear_stress(from_fn(|i| from_fn(|j| product(v[i], d[j]).0)));
    let imag = linear_stress(from_fn(|i| from_fn(|j| product(v[i], d[j]).1)));
    from_fn(|i| (real[i][1], imag[i][1]))
}

fn tractions(a: f64, b: f64) -> (Vector, Vector) {
    let dp = [I, (-a, 0.0), ZERO];
    let ds = [I, (-b, 0.0), ZERO];
    (traction(dp, dp), traction([(b, 0.0), I, ZERO], ds))
}

#[test]
fn rayleigh_determinant_crosses_zero_at_the_analytic_speed() {
    let root = 2.0 - 2.0 / 3.0_f64.sqrt();
    for (x, sign) in [(0.8, -1), (root, 0), (0.9, 1)] {
        let a = (1.0 - x / 3.0).sqrt();
        let b = (1.0 - x).sqrt();
        let (p, s) = tractions(a, b);
        let diagonal = product(p[0], s[1]);
        let off = product(p[1], s[0]);
        let det = (diagonal.0 - off.0, diagonal.1 - off.1);
        let expected = (2.0 - x).powi(2) - 4.0 * a * b;
        assert!(
            (det.0 - expected).hypot(det.1) <= TOL,
            "x={x}, det={det:?}, expected={expected}"
        );
        match sign {
            -1 => assert!(det.0 < 0.0),
            0 => assert!(det.0.hypot(det.1) <= TOL),
            _ => assert!(det.0 > 0.0),
        }
    }
}

#[test]
fn traction_free_mode_reverses_horizontal_motion_with_depth() {
    let x = 2.0 - 2.0 / 3.0_f64.sqrt();
    let a = (1.0 - x / 3.0).sqrt();
    let b = (1.0 - x).sqrt();
    let (p, s) = tractions(a, b);
    let (u, v) = s[0];
    let norm_sq = u * u + v * v;
    assert!(norm_sq.is_finite() && norm_sq > 0.0);
    let amplitude = product(p[0], (-u / norm_sq, v / norm_sq));
    assert!(amplitude.0.is_finite() && amplitude.1.is_finite());
    let shear_y = product(amplitude, s[1]);
    let residual = (p[1].0 + shear_y.0).hypot(p[1].1 + shear_y.1);
    assert!(residual <= TOL, "normal traction residual={residual}");

    let horizontal_imag = |y: f64| {
        let value = (-a * y).exp() + amplitude.1 * b * (-b * y).exp();
        assert!(value.is_finite());
        value
    };
    assert!(horizontal_imag(0.0) > 0.0);
    assert!(horizontal_imag(2.0) < 0.0);
    let transition = horizontal_imag(1.2094813501283395);
    assert!(transition.abs() <= TOL, "transition residual={transition}");
}
