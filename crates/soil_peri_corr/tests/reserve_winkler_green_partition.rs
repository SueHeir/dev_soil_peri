use soil_peri_corr::Orthotropic;
use std::f64::consts::FRAC_PI_4;

const NU: f64 = 0.25;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(30.0, 30.0, 30.0, NU, NU, NU, 12.0, 12.0, 12.0)
        .expect("admissible isotropic constants")
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "got {actual:e}, expected {expected:e}"
    );
}

fn deflection(x: f64) -> f64 {
    let r = x.abs();
    (-r).exp() * (r.cos() + r.sin()) / 160.0
}

fn curvature(x: f64) -> f64 {
    let r = x.abs();
    (-r).exp() * (r.sin() - r.cos()) / 80.0
}

// Unit width and unit Gauss weights on [-1, 1] give EI = 30 * 2/3 = 20.
fn section(law: &Orthotropic, kappa: f64) -> (f64, f64) {
    let mut moment = 0.0;
    let mut energy = 0.0;
    let node = 1.0 / 3.0_f64.sqrt();
    for y in [-node, node] {
        let e = -y * kappa;
        let strain = [[e, 0.0, 0.0], [0.0, -NU * e, 0.0], [0.0, 0.0, -NU * e]];
        let stress = law
            .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .expect("Cartesian frame");
        assert!(stress.iter().flatten().all(|s| s.is_finite()));
        check(stress[1][1], 0.0);
        check(stress[2][2], 0.0);
        moment -= y * stress[0][0];
        energy += 0.5
            * stress
                .iter()
                .flatten()
                .zip(strain.iter().flatten())
                .map(|(s, eps)| s * eps)
                .sum::<f64>();
    }
    assert!(moment.is_finite() && energy.is_finite());
    (moment, energy)
}

#[test]
fn point_load_moment_zero_and_shear_jump() {
    let law = material();
    let moment = |x| section(&law, curvature(x)).0;
    check(moment(0.0), -0.25);

    let (mut lo, mut hi) = (0.0, 1.0);
    assert!(moment(hi) > 0.0);
    for _ in 0..48 {
        let mid = (lo + hi) * 0.5;
        if moment(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    check(hi, FRAC_PI_4);
    check(moment(FRAC_PI_4), 0.0);

    // Linearity maps w'''(0±) = ±2/80 to the one-sided M' values.
    let left = section(&law, -2.0 / 80.0).0;
    let right = section(&law, 2.0 / 80.0).0;
    check(right - left, 1.0);
}

#[test]
fn green_function_energy_partition() {
    const K: f64 = 80.0;
    const H: f64 = 1.0 / 32.0;
    const GAUSS: [(f64, f64); 4] = [
        (-0.8611363115940526, 0.3478548451374538),
        (-0.3399810435848563, 0.6521451548625461),
        (0.3399810435848563, 0.6521451548625461),
        (0.8611363115940526, 0.3478548451374538),
    ];
    let law = material();
    let mut bending = 0.0;
    let mut foundation = 0.0;
    for side in [-1.0, 1.0] {
        for panel in 0..1024 {
            for (node, weight) in GAUSS {
                let x = side * H * (f64::from(panel) + 0.5 * (1.0 + node));
                let dx = 0.5 * H * weight;
                let (_, density) = section(&law, curvature(x));
                bending += dx * density;
                foundation += dx * 0.5 * K * deflection(x).powi(2);
            }
        }
    }
    check(bending, 1.0 / 1280.0);
    check(foundation, 3.0 / 1280.0);
    check(bending + foundation, deflection(0.0) / 2.0);
}
