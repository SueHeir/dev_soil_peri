use soil_peri_corr::NeoHookean;
use std::f64::consts::{PI, TAU};

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 4.0,
};
const A: f64 = 0.5;
const D: [f64; 2] = [3.0, 4.0];

fn screw(s: f64, dx: f64, dy: f64) -> [f64; 2] {
    let scale = s / (dx * dx + dy * dy);
    [-scale * dy, scale * dx]
}

fn deformation([gx, gy]: [f64; 2]) -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [gx, gy, 1.0]]
}

fn energy(f: &[[f64; 3]; 3]) -> f64 {
    let w = MATERIAL.energy(f).expect("energy for unit determinant");
    assert!(w.is_finite());
    w
}

fn shear(f: &[[f64; 3]; 3]) -> [f64; 2] {
    let p = MATERIAL.pk1(f).expect("PK1 for unit determinant");
    assert!(p.iter().flatten().all(|v| v.is_finite()));
    [p[2][0], p[2][1]]
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn single_screw_annular_energy_and_ccw_circulations() {
    let dlog = 4.0_f64.ln() / 16.0;
    let dtheta = TAU / 64.0;
    let mut total = 0.0;
    for i in 0..16 {
        let r = 0.5 * ((i as f64 + 0.5) * dlog).exp();
        for j in 0..64 {
            let (sin, cos) = (j as f64 * dtheta).sin_cos();
            let f = deformation(screw(A, r * cos, r * sin));
            total += energy(&f) * r * r * dlog * dtheta;
        }
    }
    check(total, PI * 4.0_f64.ln());

    for r in [0.5, 2.0] {
        let mut circulation = 0.0;
        for j in 0..64 {
            let (sin, cos) = (j as f64 * dtheta).sin_cos();
            let f = deformation(screw(A, r * cos, r * sin));
            let [p31, p32] = shear(&f);
            circulation += (-p31 * sin + p32 * cos) * r * dtheta;
        }
        check(circulation, 4.0 * PI);
    }
}

fn pair_flux(center: [f64; 2], r: f64, b: f64) -> [f64; 2] {
    let ds = TAU * r / 128.0;
    let mut flux = [0.0; 2];
    for j in 0..128 {
        let (ny, nx) = (j as f64 * TAU / 128.0).sin_cos();
        let x = center[0] + r * nx;
        let y = center[1] + r * ny;
        let ga = screw(A, x, y);
        let gb = screw(b, x - D[0], y - D[1]);
        let g = [ga[0] + gb[0], ga[1] + gb[1]];
        let f = deformation(g);
        let w = energy(&f);
        let [p31, p32] = shear(&f);
        let traction = p31 * nx + p32 * ny;
        flux[0] += (w * nx - g[0] * traction) * ds;
        flux[1] += (w * ny - g[1] * traction) * ds;
    }
    flux
}

#[test]
fn screw_pair_eshelby_flux_is_equal_and_opposite_for_both_signs() {
    for b in [0.75, -0.75] {
        let expected = D.map(|d| -TAU * 4.0 * A * b * d / 25.0);
        for r in [1.0, 2.0] {
            let origin = pair_flux([0.0, 0.0], r, b);
            let other = pair_flux(D, r, b);
            for k in 0..2 {
                check(origin[k], expected[k]);
                check(other[k], -expected[k]);
            }
        }
        for component in pair_flux([0.0, 0.0], 10.0, b) {
            check(component, 0.0);
        }
    }
}
