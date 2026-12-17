//! Manufactured steady filter cake at unit viscosity.
use soil_peri_poro::permeability::{porosity_from_volumetric_strain, PermeabilityLaw};

const LAW: PermeabilityLaw = PermeabilityLaw::KozenyCarman { k0: 1.0, phi0: 0.5 };

fn integrate_over_stress(terminal_u: f64, integrand: impl Fn(f64) -> f64) -> f64 {
    const PANELS: u32 = 1024;
    let h = (terminal_u - 0.5) / f64::from(PANELS);
    let mut sum = 0.0;
    for i in 0..=PANELS {
        let s = f64::from(i) * h;
        let u = 0.5 + s;
        let eps = 0.5 / u - 1.0;
        let weight = match i {
            0 | PANELS => 1.0,
            _ if i % 2 == 0 => 2.0,
            _ => 4.0,
        };
        sum += weight * integrand(eps);
    }
    h * sum / 3.0
}

fn f(u: f64) -> f64 {
    -1.0 / u - 3.0 * u.ln() + 3.0 * u - u * u / 2.0
}

fn g(u: f64) -> f64 {
    u.ln() - 3.0 * u + 1.5 * u * u - u * u * u / 3.0
}

fn assert_close(u: f64, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "U={u}: actual={actual}, expected={expected}, absolute error={error:e}"
    );
}

#[test]
fn unit_thickness_darcy_throughput() {
    for u in [0.60, 0.75] {
        let q = integrate_over_stress(u, |eps| LAW.eval(eps));
        assert_close(u, q, 2.0 * (f(u) - f(0.5)));
    }
}

#[test]
fn unit_solid_inventory_throughput_and_thickness() {
    for u in [0.60, 0.75] {
        let q = integrate_over_stress(u, |eps| {
            (1.0 - porosity_from_volumetric_strain(0.5, eps)) * LAW.eval(eps)
        });
        let expected_q = 2.0 * (g(u) - g(0.5));
        assert_close(u, q, expected_q);

        let thickness = integrate_over_stress(u, |eps| LAW.eval(eps)) / q;
        assert_close(u, thickness, 2.0 * (f(u) - f(0.5)) / expected_q);
        assert!(
            1.0 / u < thickness && thickness < 2.0,
            "U={u}: thickness={thickness}"
        );
    }
}
