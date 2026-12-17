use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::{PI, SQRT_2, TAU};

const D: f64 = 4.0 / (3.0 * PI);

fn material() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0).unwrap()
}

fn edge_stress(law: &Orthotropic, x: f64, y: f64) -> Mat3 {
    let r2 = x * x + y * y;
    assert!(r2 > 0.0);
    let r4 = r2 * r2;

    // Gradient of 2πu for a positive unit edge, before symmetrization.
    let ux_x = -y / r2 + 2.0 * y * (y * y - x * x) / (3.0 * r4);
    let ux_y = x / r2 + 2.0 * x * (x * x - y * y) / (3.0 * r4);
    let uy_x = -x / (3.0 * r2) - 4.0 * x * y * y / (3.0 * r4);
    let uy_y = -y / (3.0 * r2) + 4.0 * x * x * y / (3.0 * r4);
    let xy = 0.5 * (ux_y + uy_x) / TAU;
    let strain = [[ux_x / TAU, xy, 0.0], [xy, uy_y / TAU, 0.0], [0.0; 3]];
    let stress = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .unwrap();
    assert!(
        stress.iter().flatten().all(|v| v.is_finite()),
        "offset ({x}, {y})"
    );
    stress
}

fn check(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

#[test]
fn edge_pileup_balances_mobile_defects_and_loads_pin() {
    let law = material();
    let mut roots = [0.0, 1.0, 2.0].map(|k| 4.0 + 4.0 * ((PI / 3.0 + k * TAU) / 3.0).cos());
    roots.sort_by(f64::total_cmp);
    let positions = [0.0, roots[0], roots[1], roots[2]];
    for (i, &x) in positions.iter().enumerate() {
        let mut net = -D / 2.0;
        for (j, &source) in positions.iter().enumerate() {
            if i != j {
                net += edge_stress(&law, x - source, 0.0)[0][1];
            }
        }
        check(net, if i == 0 { -2.0 * D } else { 0.0 });
    }
}

#[test]
fn opposite_sign_dipole_has_two_crossings_below_breakaway() {
    let law = material();
    let resistance = |x| edge_stress(&law, x, 1.0)[0][1];
    let residual = |x| resistance(x) - 0.24 * D;
    let peak_x = 1.0 + SQRT_2;
    let peak = resistance(peak_x);
    check(peak, D / 4.0);
    assert!(resistance(peak_x - 0.1) < peak);
    assert!(resistance(peak_x + 0.1) < peak);

    for (mut lo, mut hi, expected, direction) in [(1.0, peak_x, 2.0, 1.0), (peak_x, 4.0, 3.0, -1.0)]
    {
        assert!(direction * residual(lo) < 0.0);
        assert!(direction * residual(hi) > 0.0);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if direction * residual(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x = 0.5 * (lo + hi);
        check(x, expected);
        check(residual(x), 0.0);
        assert!(direction * residual(x - 0.01) < 0.0);
        assert!(direction * residual(x + 0.01) > 0.0);
        check(edge_stress(&law, x, 1.0)[2][2], -D / (2.0 * (x * x + 1.0)));
    }
}
