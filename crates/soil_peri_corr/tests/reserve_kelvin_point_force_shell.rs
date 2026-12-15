use soil_peri_corr::{
    tensor::{Mat3, Vec3},
    Orthotropic,
};
use std::f64::consts::PI;

const P: Vec3 = [1.0, -2.0, 3.0];
const A: f64 = 1.0 / (24.0 * PI);
const TOL: f64 = 1e-12;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0)
        .expect("valid isotropic constants")
}

fn sphere() -> impl Iterator<Item = (Vec3, f64)> {
    let h = (3.0_f64 / 5.0).sqrt();
    let dphi = 2.0 * PI / 16.0;
    [(0.0, 8.0 / 9.0), (h, 5.0 / 9.0), (-h, 5.0 / 9.0)]
        .into_iter()
        .flat_map(move |(z, weight)| {
            let rho = (1.0 - z * z).sqrt();
            (0..16).map(move |k| {
                let (sin, cos) = (f64::from(k) * dphi).sin_cos();
                ([rho * cos, rho * sin, z], weight * dphi)
            })
        })
}

fn dot(x: Vec3, y: Vec3) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

fn kelvin_field(law: &Orthotropic, r: f64, n: Vec3) -> (Mat3, Mat3) {
    let q = dot(P, n);
    let e = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let diagonal = if i == j { q } else { 0.0 };
            A / (r * r) * (diagonal - 3.0 * q * n[i] * n[j] - (P[i] * n[j] + n[i] * P[j]) / 2.0)
        })
    });
    let s = law
        .pk2_from_strain(&e, [1.0, 2.0, 3.0], [2.0, -1.0, 0.0])
        .expect("valid material frame");
    assert!(e.iter().chain(&s).flatten().all(|x| x.is_finite()));
    (e, s)
}

#[test]
fn sphere_traction_balances_point_force() {
    let law = material();
    for r in [0.5, 2.0] {
        let mut force = [0.0; 3];
        for (n, weight) in sphere() {
            let (_, s) = kelvin_field(&law, r, n);
            for (component, row) in force.iter_mut().zip(s) {
                *component += r * r * dot(row, n) * weight;
            }
        }
        for (i, actual) in force.into_iter().enumerate() {
            let expected = -P[i];
            assert!(
                actual.is_finite() && (actual - expected).abs() <= TOL,
                "r={r}, component {i}: got {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn shell_strain_energy_matches_kelvin_integral() {
    let law = material();
    for (a, b) in [(0.5, 2.0), (1.0, 3.0)] {
        let du = (1.0 / a - 1.0 / b) / 8.0;
        let mut energy = 0.0;
        for k in 0..8 {
            let u: f64 = 1.0 / b + (f64::from(k) + 0.5) * du;
            let r = 1.0 / u;
            let radial_weight = du / u.powi(4);
            for (n, weight) in sphere() {
                let (e, s) = kelvin_field(&law, r, n);
                let density = 0.5 * e.into_iter().zip(s).map(|(x, y)| dot(x, y)).sum::<f64>();
                energy += density * radial_weight * weight;
            }
        }
        let expected = 100.0 * PI * A * A * dot(P, P) * (1.0 / a - 1.0 / b) / 3.0;
        assert!(
            energy.is_finite() && (energy - expected).abs() <= TOL,
            "shell [{a}, {b}]: got {energy}, expected {expected}"
        );
    }
}
