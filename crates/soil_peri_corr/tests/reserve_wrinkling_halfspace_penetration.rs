use soil_peri_corr::{tensor::Mat3, TransverselyIsotropic};
use std::f64::consts::TAU;

const D: [f64; 3] = [0., 0., 1.];

fn check(label: &str, actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "{label}: got {actual}, expected {expected}"
    );
}

#[test]
fn surface_stiffness_and_neutral_film_modes() {
    fn displacement_strain(k: f64, z: f64, phase: f64) -> Mat3 {
        let t = k * z;
        let a = (2. / 3.) * k * (-t).exp();
        let (sin, cos) = phase.sin_cos();
        let ux_x = a * (t - 0.5) * cos;
        let ux_z = a * (1.5 - t) * sin;
        let uz_x = -a * (t + 1.5) * sin;
        let uz_z = -a * (t + 0.5) * cos;
        let shear = 0.5 * (ux_z + uz_x);
        [[ux_x, 0., shear], [0.; 3], [shear, 0., uz_z]]
    }

    let material = TransverselyIsotropic::from_engineering(5., 5., 0.25, 0.25, 2.).unwrap();
    let [n1, n2, n3] = [1., 2., 3.].map(|k| {
        let mut projection = 0.;
        let mut norm = 0.;
        for i in 0..32 {
            let phase = TAU * f64::from(i) / 32.;
            let strain = displacement_strain(k, 0., phase);
            let stress = material.pk2_from_strain(&strain, D);
            assert!(stress.iter().flatten().all(|s| s.is_finite()));
            check("Sxz", stress[0][2], 0.);
            check("Syz", stress[1][2], 0.);
            let cos = phase.cos();
            projection -= stress[2][2] * cos;
            norm += cos * cos;
        }
        let stiffness = projection / norm;
        check("surface stiffness", stiffness, 8. * k / 3.);
        let compression = k * k / 6. + stiffness / (k * k);
        assert!(compression.is_finite());
        compression
    });
    check("N(2)", n2, 2.);
    assert!(n1 > n2 && n3 > n2, "N(1..=3): {n1}, {n2}, {n3}");
}

#[test]
fn unit_pressure_work_and_first_depth_moment() {
    const PANELS: usize = 16_384;
    let material = TransverselyIsotropic::from_engineering(5., 5., 0.25, 0.25, 2.).unwrap();
    let h = 24. / PANELS as f64;
    let mut work = 0.;
    let mut moment = 0.;
    for i in 0..=PANELS {
        let t = i as f64 * h;
        let a = (-t).exp() / 4.;
        let mut energy = 0.;
        for j in 0..8 {
            let (sin, cos) = (TAU * f64::from(j) / 8.).sin_cos();
            let xx = a * (t - 0.5) * cos;
            let zz = -a * (t + 0.5) * cos;
            let xz = -a * t * sin;
            let strain = [[xx, 0., xz], [0.; 3], [xz, 0., zz]];
            let stress = material.pk2_from_strain(&strain, D);
            let w = 0.5
                * strain
                    .iter()
                    .flatten()
                    .zip(stress.iter().flatten())
                    .map(|(e, s)| e * s)
                    .sum::<f64>();
            assert!(w.is_finite(), "t={t}, phase index={j}");
            energy += w;
        }
        let weight = match i {
            0 | PANELS => 1.,
            _ if i % 2 == 0 => 2.,
            _ => 4.,
        };
        let weighted_mean = weight * (energy / 8.);
        work += weighted_mean;
        moment += t * weighted_mean;
    }
    check("work", work * h / 3., 3. / 32.);
    check("first depth moment", moment * h / 3., 7. / 64.);
}
