use soil_peri_poro::PermeabilityLaw;
use std::f64::consts::{FRAC_1_SQRT_2, LN_2};

#[track_caller]
fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

// At unit viscosity, layers share the tangential gradient and the normal flux.
fn conductivities([a, b]: [f64; 2], [wa, wb]: [f64; 2]) -> (f64, f64) {
    let width = wa + wb;
    let tangential = (wa * a + wb * b) / width;
    let normal = width / (wa / a + wb / b);
    (tangential, normal)
}

#[test]
fn tilted_kozeny_carman_flux_for_each_unit_gradient() {
    let law = PermeabilityLaw::KozenyCarman { k0: 1.0, phi0: 0.5 };
    let (kt, kn) = conductivities([law.eval(-0.25), law.eval(0.25)], [3.0, 5.0]);
    let (tx, ty) = (3.0 / 5.0, 4.0 / 5.0);
    let (nx, ny) = (-ty, tx);
    let flux = |gx: f64, gy: f64| {
        let qt = kt * (tx * gx + ty * gy);
        let qn = kn * (nx * gx + ny * gy);
        (tx * qt + nx * qn, ty * qt + ny * qn)
    };

    let (qx, qy) = flux(1.0, 0.0);
    assert_close(qx, 5949.0 / 6700.0);
    assert_close(qy, 1083.0 / 1675.0);

    let (qx, qy) = flux(0.0, 1.0);
    assert_close(qx, 1083.0 / 1675.0);
    assert_close(qy, 2119.0 / 1675.0);
}

#[test]
fn sealed_exponential_laminate_balances_transverse_flux() {
    let law = PermeabilityLaw::Exponential {
        k0: 1.0,
        beta: 4.0 * LN_2,
    };
    let (kt, kn) = conductivities([law.eval(0.25), law.eval(-0.25)], [1.0, 1.0]);

    // For g = -grad(p) at 45-degree layer tilt, qy = ((kt-kn) gx + (kt+kn) gy) / 2.
    let gx = 1.0;
    let gy = -(kt - kn) * gx / (kt + kn);
    assert_close(gy, -9.0 / 41.0);

    let qt = kt * (gx + gy) * FRAC_1_SQRT_2;
    let qn = kn * (gy - gx) * FRAC_1_SQRT_2;
    assert_close((qt - qn) * FRAC_1_SQRT_2, 40.0 / 41.0);
    assert_close((qt + qn) * FRAC_1_SQRT_2, 0.0);
}
