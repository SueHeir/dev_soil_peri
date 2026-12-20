use soil_peri_poro::DenseLu;
use std::f64::consts::LN_2;

#[track_caller]
fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "expected {expected}, got {actual}, absolute error {error}"
    );
}

fn radial_factor(b: f64) -> (DenseLu, f64) {
    let x = [0.0, 1.0, 2.0, 3.0].map(|offset| (b * offset).exp());
    let matrix = x[..3].iter().flat_map(|&x| [1.0, x, 2.0 * x * x]).collect();
    (DenseLu::factor(3, matrix), x[3])
}

fn fit(lu: &DenseLu, x: f64, readings: [f64; 4]) -> [f64; 3] {
    let mut coefficients = [0.0; 3];
    lu.solve_with_scratch(&readings[..3], &mut [0.0; 3], &mut coefficients);
    let [baseline, c, d] = coefficients;
    check(baseline + c * x + 2.0 * d * x * x, readings[3]);
    coefficients
}

#[test]
fn positive_buoyancy_recovers_association_and_local_dimer_mass_fraction() {
    let (lu, x) = radial_factor(LN_2);
    let [baseline, c, d] = fit(&lu, x, [7.0, 15.0, 43.0, 147.0]);
    check(baseline, 3.0);
    check(c, 2.0);
    check(d, 1.0);
    check(d / (c * c), 0.25);

    let dimer_mass = 2.0 * d * x * x;
    check(dimer_mass / (c * x + dimer_mass), 8.0 / 9.0);
}

#[test]
fn negative_buoyancy_distinguishes_equilibrium_from_co_dilution_at_half_loading() {
    let (lu, x) = radial_factor(-LN_2);
    let equilibrium = [9.0 / 2.0, 29.0 / 8.0, 105.0 / 32.0, 401.0 / 128.0];
    let co_diluted = [5.0, 15.0 / 4.0, 53.0 / 16.0, 201.0 / 64.0];

    for (readings, expected_k) in [(equilibrium, 0.25), (co_diluted, 0.5)] {
        let [baseline, c, d] = fit(&lu, x, readings);
        check(baseline, 3.0);
        check(c, 1.0);
        check(d / (c * c), expected_k);
    }
}
