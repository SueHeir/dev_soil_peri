use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::FRAC_PI_3 as HALF_ANGLE;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0)
        .expect("admissible isotropic constants")
}

fn sample(law: &Orthotropic, [a, b]: [f64; 2], r: f64, t: f64) -> ([f64; 2], Mat3, Mat3) {
    let (y, x) = t.sin_cos();
    let scale = -(a * x + b * y) / (4.0 * r);
    let shear = scale * x * y;
    let strain = [
        [scale * (x * x - 0.25), shear, 0.0],
        [shear, scale * (y * y - 0.25), 0.0],
        [0.0; 3],
    ];
    let stress = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("Cartesian frame");
    assert!(stress.iter().flatten().all(|s| s.is_finite()));
    ([x, y], strain, stress)
}

fn simpson<const N: usize>(f: impl Fn(f64) -> [f64; N]) -> [f64; N] {
    const PANELS: usize = 2048;
    let step = 2.0 * HALF_ANGLE / PANELS as f64;
    let mut sums = [0.0; N];
    for i in 0..=PANELS {
        let weight = match i {
            0 | PANELS => 1.0,
            _ if i % 2 == 0 => 2.0,
            _ => 4.0,
        };
        for (sum, value) in sums.iter_mut().zip(f(-HALF_ANGLE + step * i as f64)) {
            *sum += weight * value;
        }
    }
    sums.map(|sum| sum * step / 3.0)
}

#[test]
fn lower_edge_loses_compression_at_critical_resultant_ratio() {
    let law = material();
    let r = 2.0;
    let traction = |coeffs, t| {
        let ([x, y], _, s) = sample(&law, coeffs, r, t);
        [s[0][0] * x + s[0][1] * y, s[1][0] * x + s[1][1] * y]
    };
    let column = |coeffs| simpson(|t| traction(coeffs, t).map(|v| -r * v));
    let [ax, ay] = column([1.0, 0.0]);
    let [bx, by] = column([0.0, 1.0]);
    let det = ax * by - ay * bx;
    assert!(det.is_finite() && det.abs() > 0.0);
    let radial = |m: f64, t: f64| {
        let coeffs = [(by - m * bx) / det, (m * ax - ay) / det];
        let [tx, ty] = traction(coeffs, t);
        let stress = t.cos() * tx + t.sin() * ty;
        assert!(stress.is_finite());
        stress
    };
    let a = HALF_ANGLE;
    let (mut lo, mut hi) = (0.0, 1.0);
    assert!(radial(lo, -a) < 0.0 && radial(hi, -a) > 0.0);
    for _ in 0..60 {
        let mid = (lo + hi) * 0.5;
        if radial(mid, -a) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let crossing = (lo + hi) * 0.5;
    let delta = (2.0 * a).sin() / 2.0;
    let expected = (a - delta) / ((a + delta) * a.tan());
    assert!(
        (crossing - expected).abs() <= 1e-11,
        "crossing={crossing}, expected={expected}"
    );
    let below = expected - 0.01;
    let above = expected + 0.01;
    assert!(radial(below, -a) < 0.0 && radial(below, a) < 0.0);
    assert!(radial(above, -a) > 0.0 && radial(above, a) < 0.0);
}

#[test]
fn annular_sector_energies_match_plane_strain_integral() {
    let law = material();
    let log_width = 3.0_f64.ln();
    for [a, b] in [[2.0, -1.0], [1.0, 2.0]] {
        let expected = 3.0 * log_width / 32.0
            * ((a * a + b * b) * HALF_ANGLE + (a * a - b * b) * (2.0 * HALF_ANGLE).sin() / 2.0);
        for inner in [1.0_f64, 3.0] {
            let r = (inner.ln() + 0.5 * log_width).exp();
            let [energy] = simpson(|t| {
                let (_, strain, stress) = sample(&law, [a, b], r, t);
                let contraction = stress
                    .iter()
                    .flatten()
                    .zip(strain.iter().flatten())
                    .map(|(s, e)| s * e)
                    .sum::<f64>();
                [0.5 * contraction * r * r * log_width]
            });
            assert!(
                energy.is_finite() && (energy - expected).abs() <= 1e-11,
                "A={a}, B={b}, inner={inner}: energy={energy}, expected={expected}"
            );
        }
    }
}
