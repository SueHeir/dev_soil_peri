use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::{FRAC_PI_2, PI};

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0).unwrap()
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn displacement(r: f64, t: f64, b: f64) -> [f64; 2] {
    let (s, c) = (t / 2.0).sin_cos();
    let a = t.cos();
    let scale = (r / (2.0 * PI)).sqrt() / 4.0;
    [
        scale * (2.0 * c * (2.0 - a) + b * s * (4.0 + a)),
        scale * (2.0 * s * (2.0 - a) - b * c * a),
    ]
}

fn stress(law: &Orthotropic, r: f64, t: f64, b: f64) -> Mat3 {
    let (s, c) = (t / 2.0).sin_cos();
    let (sin_t, a) = t.sin_cos();
    let dr = displacement(r, t, b).map(|u| u / (2.0 * r));
    let scale = (r / (2.0 * PI)).sqrt() / 4.0;
    let dt = [
        scale * (-s * (2.0 - a) + 2.0 * c * sin_t + b * (0.5 * c * (4.0 + a) - s * sin_t)),
        scale * (c * (2.0 - a) + 2.0 * s * sin_t + b * (0.5 * s * a + c * sin_t)),
    ];
    let dx = |i: usize| a * dr[i] - sin_t * dt[i] / r;
    let dy = |i: usize| sin_t * dr[i] + a * dt[i] / r;
    let xy = (dy(0) + dx(1)) / 2.0;
    let strain = [[dx(0), xy, 0.0], [xy, dy(1), 0.0], [0.0; 3]];
    let stress = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .unwrap();
    assert!(stress.iter().flatten().all(|x| x.is_finite()));
    stress
}

#[test]
fn mixed_mode_kink_and_traction_free_faces() {
    let law = material();
    for b in [1.0, -1.0] {
        let polar = |t: f64| {
            let sigma = stress(&law, 1.0, t, b);
            let (sin_t, cos_t) = t.sin_cos();
            let [tx, ty, tz] = sigma.map(|row| -sin_t * row[0] + cos_t * row[1]);
            let shear = cos_t * tx + sin_t * ty;
            let hoop = -sin_t * tx + cos_t * ty;
            assert!(shear.is_finite() && hoop.is_finite() && tz.is_finite());
            (shear, hoop, tz)
        };
        let (mut lo, mut hi) = if b > 0.0 { (-1.0, 0.0) } else { (0.0, 1.0) };
        assert!(polar(lo).0 < 0.0 && polar(hi).0 > 0.0);
        for _ in 0..52 {
            let mid = (lo + hi) / 2.0;
            if polar(mid).0 < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let root = (lo + hi) / 2.0;
        let (shear, hoop, _) = polar(root);
        check(shear, 0.0);
        check(root, 2.0 * ((2.0 - 12.0_f64.sqrt()) / (4.0 * b)).atan());
        check(hoop, 1.0235219828199886);
        for offset in [-0.1, 0.1] {
            assert!(polar(root + offset).1 < hoop);
        }
        for face in [-PI, PI] {
            let (shear, normal, transverse) = polar(face);
            check(shear, 0.0);
            check(normal, 0.0);
            check(transverse, 0.0);
        }
    }
}

#[test]
fn virtual_crack_closure_work() {
    let law = material();
    let dv = FRAC_PI_2 / 64.0;
    for b in [1.0, -1.0] {
        for d in [0.25, 2.0] {
            let mut work = 0.0;
            for i in 0..64 {
                let v = (f64::from(i) + 0.5) * dv;
                let (sin_v, cos_v) = v.sin_cos();
                let x = d * sin_v * sin_v;
                let dx = 2.0 * d * sin_v * cos_v * dv;
                let sigma = stress(&law, x, 0.0, b);
                let upper = displacement(d - x, PI, b);
                let lower = displacement(d - x, -PI, b);
                work += (sigma[0][1] * (upper[0] - lower[0]) + sigma[1][1] * (upper[1] - lower[1]))
                    * dx;
            }
            check(work / (2.0 * d), 15.0 / 16.0);
        }
    }
}
