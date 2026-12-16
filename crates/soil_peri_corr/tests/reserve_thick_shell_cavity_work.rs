//! Imposed incompressible shell kinematics, not a compressible equilibrium solution.

use soil_peri_corr::NeoHookean;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 3.0,
    mu: 1.0,
};

fn simpson(integrand: impl Fn(f64) -> f64) -> f64 {
    const PANELS: u32 = 4096;
    let h = 1.0 / f64::from(PANELS);
    let mut sum = 0.0;
    for i in 0..=PANELS {
        let radius = 1.0 + f64::from(i) * h;
        let value = integrand(radius);
        assert!(value.is_finite(), "nonfinite integrand at R={radius}");
        let weight = match i {
            0 | PANELS => 1.0,
            _ if i % 2 == 1 => 4.0,
            _ => 2.0,
        };
        sum += weight * value;
    }
    sum * h / 3.0
}

fn deformation(t: f64) -> [[f64; 3]; 3] {
    [[t.powi(-2), 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, t]]
}

fn check(a: f64, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        actual.is_finite() && expected.is_finite() && error <= 2e-11,
        "a={a}: actual={actual}, expected={expected}, absolute error={error:e}"
    );
}

#[test]
fn cauchy_stress_difference_gives_shell_pressure() {
    fn pressure(x: f64) -> f64 {
        (5.0 - 4.0 / x - x.powi(-4)) / 2.0
    }

    for a in [1.5_f64, 2.0] {
        let b = (7.0 + a.powi(3)).cbrt() / 2.0;
        let actual = simpson(|reference| {
            let r = (reference.powi(3) + a.powi(3) - 1.0).cbrt();
            let t = r / reference;
            let sigma = MATERIAL
                .cauchy(&deformation(t))
                .expect("valid shell stress");
            // The isotropic constraint pressure cancels in the difference.
            2.0 * (sigma[1][1] - sigma[0][0]) / (r * t.powi(2))
        });
        check(a, actual, pressure(a) - pressure(b));
    }
}

#[test]
fn stored_energy_matches_cavity_work_per_four_pi() {
    fn work(x: f64) -> f64 {
        (5.0 * (x.powi(3) - 1.0) / 3.0 - 2.0 * (x.powi(2) - 1.0) + 1.0 / x - 1.0) / 2.0
    }

    for a in [1.5_f64, 2.0] {
        let b = (7.0 + a.powi(3)).cbrt() / 2.0;
        let actual = simpson(|reference| {
            let r = (reference.powi(3) + a.powi(3) - 1.0).cbrt();
            let t = r / reference;
            reference.powi(2)
                * MATERIAL
                    .energy(&deformation(t))
                    .expect("valid shell energy")
        });
        check(a, actual, work(a) - 8.0 * work(b));
    }
}
