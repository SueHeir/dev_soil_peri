use soil_peri_poro::permeability::{porosity_from_volumetric_strain, PermeabilityLaw};
use std::f64::consts::LN_2;

fn interface_conductance(k1: f64, k2: f64) -> f64 {
    1.0 / (0.5 / k1 + 0.5 / k2)
}

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn sealed_exchange_preserves_storage_mean_and_decays_pressure_difference() {
    let phi0 = 0.5;
    let law = PermeabilityLaw::KozenyCarman { k0: 1.0, phi0 };
    let (e1, e2) = (-0.25, 0.25);
    let s1 = porosity_from_volumetric_strain(phi0, e1);
    let s2 = porosity_from_volumetric_strain(phi0, e2);
    let g = interface_conductance(law.eval(e1), law.eval(e2));
    let rates = |p1: f64, p2: f64| {
        let flux = g * (p1 - p2);
        (-flux / s1, flux / s2)
    };

    let (mut p1, mut p2) = (4.0, 1.0);
    let steps = 1024;
    let dt = 1.0 / f64::from(steps);
    for _ in 0..steps {
        let a = rates(p1, p2);
        let b = rates(p1 + 0.5 * dt * a.0, p2 + 0.5 * dt * a.1);
        let c = rates(p1 + 0.5 * dt * b.0, p2 + 0.5 * dt * b.1);
        let d = rates(p1 + dt * c.0, p2 + dt * c.1);
        p1 += dt * (a.0 + 2.0 * b.0 + 2.0 * c.0 + d.0) / 6.0;
        p2 += dt * (a.1 + 2.0 * b.1 + 2.0 * c.1 + d.1) / 6.0;
    }

    assert_close((s1 * p1 + s2 * p2) / (s1 + s2), 29.0 / 14.0);
    assert_close(p1 - p2, 3.0 * (-63.0_f64 / 43.0).exp());
}

#[test]
fn cosine_driven_cells_match_pressure_phasors() {
    let law = PermeabilityLaw::Exponential {
        k0: 1.0,
        beta: 4.0 * LN_2,
    };
    let (k1, k2) = (law.eval(0.25), law.eval(-0.25));
    let g = interface_conductance(k1, k2);
    let drive = 2.0 * k1;
    let a = drive + g;
    let b = 2.0 * k2 + g;

    // For exp(i*t), the determinant is (a+i)(b+i) - g².
    let det_re = a * b - 1.0 - g * g;
    let det_im = a + b;
    let norm_sq = det_re * det_re + det_im * det_im;
    let scale = drive / norm_sq;
    let p1_re = scale * (b * det_re + det_im);
    let p1_im = scale * (det_re - b * det_im);
    let p2_re = scale * g * det_re;
    let p2_im = -scale * g * det_im;

    assert_close(p1_re, 0.8297320656871219);
    assert_close(p1_im, -0.21089023336214338);
    assert_close(p2_re, 0.24200518582541056);
    assert_close(p2_im, -0.2281763180639585);
}
