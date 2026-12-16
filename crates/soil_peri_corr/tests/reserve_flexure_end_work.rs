use soil_peri_corr::{tensor::Mat3, Orthotropic};

fn material() -> Orthotropic {
    Orthotropic::from_engineering(30.0, 30.0, 30.0, 0.25, 0.25, 0.25, 12.0, 12.0, 12.0)
        .expect("valid isotropic constants")
}

fn gauss() -> [(f64, f64); 3] {
    let a = (3.0_f64 / 5.0).sqrt();
    [(-a, 5.0 / 9.0), (0.0, 8.0 / 9.0), (a, 5.0 / 9.0)]
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn state(law: &Orthotropic, x: f64, y: f64) -> (Mat3, Mat3) {
    let exx = x * y / 10.0;
    let eyy = -x * y / 40.0;
    let du_dy = x * x / 20.0 - 9.0 * y * y / 80.0;
    let dv_dx = -y * y / 80.0 - x * x / 20.0 + 1.0 / 8.0;
    let exy = (du_dy + dv_dx) / 2.0;
    let ezz = -(exx + eyy) / 3.0;
    let e = [[exx, exy, 0.0], [exy, eyy, 0.0], [0.0, 0.0, ezz]];
    let s = law
        .pk2_from_strain(&e, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("Cartesian material axes");
    assert!(s.iter().flatten().all(|v| v.is_finite()));
    check(s[2][2], 0.0);
    (e, s)
}

#[test]
fn free_edges_section_resultants_and_shear_factor() {
    let law = material();
    for x in [0.0, 0.75, 2.0] {
        for y in [-1.0, 1.0] {
            let (_, s) = state(&law, x, y);
            for row in s {
                check(row[1], 0.0);
            }
        }

        let mut axial = 0.0;
        let mut shear = 0.0;
        let mut moment = 0.0;
        let mut shear_energy = 0.0;
        for (y, w) in gauss() {
            let (e, s) = state(&law, x, y);
            axial += w * s[0][0];
            shear += w * s[0][1];
            moment += w * y * s[0][0];
            shear_energy += w * s[0][1] * e[0][1];
        }
        check(axial, 0.0);
        check(shear, 2.0);
        check(moment, 2.0 * x);
        check(shear_energy, 1.0 / 10.0);
        check(shear * shear / (2.0 * 12.0 * 2.0 * shear_energy), 5.0 / 6.0);
    }
}

#[test]
fn signed_end_work_equals_twice_strain_energy() {
    let law = material();
    let mut energy = 0.0;
    for (xi, wx) in gauss() {
        for (y, wy) in gauss() {
            let (e, s) = state(&law, 1.0 + xi, y);
            let contraction = s
                .iter()
                .flatten()
                .zip(e.iter().flatten())
                .map(|(stress, strain)| stress * strain)
                .sum::<f64>();
            energy += wx * wy * contraction / 2.0;
        }
    }
    check(energy, 7.0 / 15.0);

    let mut work = 0.0;
    for (x, normal) in [(2.0, 1.0), (0.0, -1.0)] {
        for (y, w) in gauss() {
            let (_, s) = state(&law, x, y);
            let u = x * x * y / 20.0 - 3.0 * y.powi(3) / 80.0;
            let v = -x * y * y / 80.0 - x.powi(3) / 60.0 + x / 8.0;
            work += normal * w * (u * s[0][0] + v * s[0][1]);
        }
    }
    check(work, 14.0 / 15.0);
    check(work, 2.0 * energy);
}
