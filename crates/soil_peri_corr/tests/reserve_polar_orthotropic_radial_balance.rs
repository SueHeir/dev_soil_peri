//! Manufactured radial balance for the linear strain-to-PK2 map only.

use soil_peri_corr::tensor::{dot, mul_vec};
use soil_peri_corr::Orthotropic;

const ER: f64 = 1024.0;
const AZIMUTHS: [f64; 2] = [0.37, 1.12];

fn material(et: f64) -> Orthotropic {
    Orthotropic::from_engineering(ER, et, 512.0, 0.0, 0.0, 0.0, 256.0, 320.0, 384.0)
        .expect("valid uncoupled orthotropic material")
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

fn polar_stress(law: &Orthotropic, angle: f64, du: f64, u_over_r: f64) -> (f64, f64) {
    let (s, c) = angle.sin_cos();
    let radial = [c, s, 0.0];
    let hoop = [-s, c, 0.0];
    let xy = (du - u_over_r) * s * c;
    let strain = [
        [du * c * c + u_over_r * s * s, xy, 0.0],
        [xy, du * s * s + u_over_r * c * c, 0.0],
        [0.0; 3],
    ];
    let stress = law
        .pk2_from_strain(&strain, radial, hoop)
        .expect("valid polar axes");
    let axes = [radial, hoop, [0.0, 0.0, 1.0]];
    let local = axes.map(|a| axes.map(|b| dot(&a, &mul_vec(&stress, &b))));
    for (i, row) in local.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if i != j || i == 2 {
                check(value, 0.0);
            } else {
                assert!(value.is_finite());
            }
        }
    }
    (local[0][0], local[1][1])
}

fn simpson(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    const N: usize = 4096;
    let h = (b - a) / N as f64;
    let mut sum = f(a) + f(b);
    for i in 1..N {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

#[test]
fn pressurized_annulus_radial_balance() {
    let law = material(4.0 * ER);
    for angle in AZIMUTHS {
        let stress = |r: f64| {
            let u = (r * r + 16.0 / (r * r)) / ER;
            let du = (2.0 * r - 32.0 / r.powi(3)) / ER;
            polar_stress(&law, angle, du, u / r)
        };
        check(stress(1.0).0, -30.0);
        check(stress(2.0).0, 0.0);
        // Without body force, integral(sigma_hoop dr) = [r sigma_r] = 2(0) - 1(-30).
        check(simpson(1.0, 2.0, |r| stress(r).1), 30.0);
    }
}

#[test]
fn rotating_disk_radial_balance() {
    let law = material(9.0 * ER);
    for angle in AZIMUTHS {
        let stress = |r: f64| {
            let profile = 1.0 / 3.0 - r.ln();
            let u = r.powi(3) * profile / (6.0 * ER);
            let du = r * r * (3.0 * profile - 1.0) / (6.0 * ER);
            polar_stress(&law, angle, du, u / r)
        };
        check(stress(1.0).0, 0.0);
        let resultant = simpson(0.0, 1.0, |t| {
            if t == 0.0 {
                return 0.0;
            }
            let r = t.powi(4);
            let (radial, hoop) = stress(r);
            check(radial, -r * r * r.ln() / 2.0);
            hoop * 4.0 * t.powi(3)
        });
        // At both ends r sigma_r vanishes, leaving integral(r * body_force dr) = integral(r^2 dr).
        check(resultant, 1.0 / 3.0);
    }
}
