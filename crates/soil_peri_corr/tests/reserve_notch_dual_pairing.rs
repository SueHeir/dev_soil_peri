use soil_peri_corr::Orthotropic;
use std::f64::consts::PI;

const A: f64 = 3.0 * PI / 4.0;
const P: f64 = 0.544_483_736_782_464;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0)
        .expect("valid isotropic constants")
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

struct PolarField {
    displacement: [f64; 2],
    rr: f64,
    rt: f64,
    tt: f64,
}

impl PolarField {
    fn work(&self, [ur, ut]: [f64; 2], [nr, nt]: [f64; 2]) -> f64 {
        ur * (self.rr * nr + self.rt * nt) + ut * (self.rt * nr + self.tt * nt)
    }
}

fn field(law: &Orthotropic, p: f64, r: f64, t: f64) -> PolarField {
    let h = p + 1.0;
    let l = p - 1.0;
    let b = -(h * A).cos() / (l * A).cos();
    let (sh, ch) = (h * t).sin_cos();
    let (sl, cl) = (l * t).sin_cos();
    let u = (-h * ch + (2.0 - p) * b * cl) / 4.0;
    let v = (h * sh + (p + 2.0) * b * sl) / 4.0;
    let du = (h * h * sh - (2.0 - p) * b * l * sl) / 4.0;
    let dv = (h * h * ch + (p + 2.0) * b * l * cl) / 4.0;

    let scale = r.powf(l);
    let err = scale * p * u;
    let ett = scale * (u + dv);
    let ert = scale * (du + l * v) / 2.0;
    let (s, c) = t.sin_cos();
    let xx = c * c * err + s * s * ett - 2.0 * s * c * ert;
    let yy = s * s * err + c * c * ett + 2.0 * s * c * ert;
    let xy = s * c * (err - ett) + (c * c - s * s) * ert;
    let strain = [[xx, xy, 0.0], [xy, yy, 0.0], [0.0; 3]];
    let stress = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("Cartesian axes");
    assert!(stress.iter().flatten().all(|x| x.is_finite()));
    let [[sx, tau, _], [_, sy, _], _] = stress;
    let rp = r.powf(p);
    PolarField {
        displacement: [rp * u, rp * v],
        rr: c * c * sx + s * s * sy + 2.0 * s * c * tau,
        rt: s * c * (sy - sx) + (c * c - s * s) * tau,
        tt: s * s * sx + c * c * sy - 2.0 * s * c * tau,
    }
}

#[test]
fn face_shear_root_gives_two_traction_free_modes() {
    let law = material();
    let shear = |p| field(&law, p, 1.0, A).rt;
    let (mut lo, mut hi) = (0.45, 0.65);
    let left = shear(lo);
    assert!(left * shear(hi) < 0.0);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        let value = shear(mid);
        assert!(value.is_finite());
        if left * value > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p = (lo + hi) / 2.0;
    check(p, P);
    check((2.0 * A * p).sin(), p);
    for exponent in [p, -p] {
        for r in [0.7, 2.0] {
            for t in [-A, A] {
                let mode = field(&law, exponent, r, t);
                check(mode.rt, 0.0);
                check(mode.tt, 0.0);
            }
        }
    }
}

#[test]
fn dual_pairing_on_circular_and_cosine_contours() {
    const PANELS: usize = 4096;
    let law = material();
    let dt = 2.0 * A / PANELS as f64;
    for amplitude in [0.0, 0.2] {
        let mut sum = 0.0;
        for i in 0..=PANELS {
            let t = -A + i as f64 * dt;
            let r = 1.0 + amplitude * t.cos();
            let normal = [r, amplitude * t.sin()];
            let plus = field(&law, P, r, t);
            let minus = field(&law, -P, r, t);
            let pairing =
                plus.work(minus.displacement, normal) - minus.work(plus.displacement, normal);
            assert!(pairing.is_finite());
            let weight = match i {
                0 | PANELS => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            sum += weight * pairing;
        }
        check(sum * dt / 3.0, -4.044_929_197_694_6);
    }
}
