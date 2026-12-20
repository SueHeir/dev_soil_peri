use soil_peri_poro::DenseLu;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "got {actual}, expected {expected}"
    );
}

#[test]
fn rayleigh_taylor_between_rigid_lids() {
    let (rho_lower, rho_upper, gravity, tension) = (1.0, 2.0, 4.0, 1.0);
    for k in [1.0_f64, 3.0] {
        let bottom = (-0.5 * k).exp();
        let top = k.exp();
        // Each layer uses phi(z) = A exp(kz) + B exp(-kz), with z = 0 at the interface.
        #[rustfmt::skip]
        let matrix = vec![
            k * bottom, -k / bottom, 0.0, 0.0,
            k, -k, 0.0, 0.0,
            0.0, 0.0, k, -k,
            0.0, 0.0, k * top, -k / top,
        ];
        let mut coefficients = [0.0; 4];
        DenseLu::factor(4, matrix).solve_with_scratch(
            &[0.0, 1.0, 1.0, 0.0],
            &mut [0.0; 4],
            &mut coefficients,
        );
        assert!(coefficients.iter().all(|x| x.is_finite()));
        let [a, b, c, d] = coefficients;
        let velocity = |a: f64, b: f64, z: f64| k * (a * (k * z).exp() - b * (-k * z).exp());
        check(velocity(a, b, -0.5), 0.0);
        check(velocity(a, b, 0.0), 1.0);
        check(velocity(c, d, 0.0), 1.0);
        check(velocity(c, d, 1.0), 0.0);

        let inertia = rho_lower * (a + b) - rho_upper * (c + d);
        assert!(inertia.is_finite() && inertia > 0.0);
        let growth_sq = ((rho_upper - rho_lower) * gravity - tension * k * k) / inertia;
        let expected = (4.0 * k - k.powi(3)) / ((0.5 * k).tanh().recip() + 2.0 / k.tanh());
        check(growth_sq, expected);
        assert!(if k < 2.0 {
            growth_sq > 0.0
        } else {
            growth_sq < 0.0
        });
    }
}

#[test]
fn kelvin_helmholtz_deep_water_onset() {
    let (rho_lower, rho_upper, gravity, tension) = (2.0, 1.0, 4.0, 1.0);
    let (k, upper_speed) = (2.0, 0.0);
    let lu = DenseLu::factor(2, vec![k, 0.0, 0.0, -k]);
    for speed_sq in [3.0_f64, 6.0, 9.0] {
        let lower_speed = speed_sq.sqrt();
        let mismatch = |c: f64| {
            let lower = k * (lower_speed - c);
            let upper = k * (upper_speed - c);
            let mut amplitudes = [0.0; 2];
            lu.solve_with_scratch(&[lower, upper], &mut [0.0; 2], &mut amplitudes);
            let [a, b] = amplitudes;
            check(k * a, lower);
            check(-k * b, upper);
            let pressure = rho_lower * lower * a
                - rho_upper * upper * b
                - (rho_lower - rho_upper) * gravity
                - tension * k * k;
            assert!(pressure.is_finite());
            pressure
        };
        let [minus, constant, plus] = [-1.0, 0.0, 1.0].map(mismatch);
        let linear = (plus - minus) / 2.0;
        let quadratic = (plus + minus) / 2.0 - constant;
        check(quadratic, 6.0);
        let midpoint = -linear / (2.0 * quadratic);
        let split_sq = midpoint * midpoint - constant / quadratic;
        check(midpoint, 2.0 * lower_speed / 3.0);
        // Completing the density-weighted square gives (c - 2U/3)^2 = 2(6 - U^2)/9.
        check(split_sq, 2.0 * (6.0 - speed_sq) / 9.0);
        if speed_sq < 6.0 {
            assert!(split_sq > 0.0);
            check(mismatch(midpoint - split_sq.sqrt()), 0.0);
            check(mismatch(midpoint + split_sq.sqrt()), 0.0);
        } else if speed_sq > 6.0 {
            assert!(split_sq < 0.0);
            let im = (-split_sq).sqrt();
            for y in [-im, im] {
                check(mismatch(midpoint) - quadratic * y * y, 0.0);
                check((2.0 * quadratic * midpoint + linear) * y, 0.0);
            }
        } else {
            check(mismatch(midpoint), 0.0);
            check(2.0 * quadratic * midpoint + linear, 0.0);
        }
    }
}
