use soil_peri_poro::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "expected {expected}, got {actual} (absolute error {error})"
    );
}

#[test]
fn separates_shapiro_delay_from_dispersion_and_scattering() {
    let rows = [1.0, 0.25, 4.0].into_iter().flat_map(|x| [1.0, x, x * x]);
    let lu = DenseLu::factor(3, rows.collect());
    let mut scratch = [0.0; 3];
    let arrivals = [
        (
            -1.0,
            [10.119985483017057, 5.994985483017057, 49.11998548301706],
        ),
        (0.0, [12.0, 7.875, 51.0]),
        (
            1.0,
            [15.66516292749662, 11.54016292749662, 54.665162927496624],
        ),
    ];

    let [_, a_zero, a_one] = arrivals.map(|(z, times)| {
        let mut coefficients = [0.0; 3];
        lu.solve_with_scratch(&times, &mut scratch, &mut coefficients);
        let [achromatic, dispersion, scattering] = coefficients;
        assert_close(achromatic, 7.0 - 4.0 * (1.0_f64 - 0.6 * z).ln());
        assert_close(dispersion, 3.0);
        assert_close(scattering, 2.0);
        achromatic
    });

    let inclination_sine = 1.0 - (-(a_one - a_zero) / 4.0).exp();
    assert_close(inclination_sine, 0.6);
}

#[test]
fn separates_clock_dipole_and_background_in_distinct_pulsar_correlations() {
    fn hellings_downs(x: f64) -> f64 {
        0.5 + 1.5 * x * x.ln() - x / 4.0
    }

    let rows = [0.25, 0.5, 1.0]
        .into_iter()
        .flat_map(|x| [1.0, 1.0 - 2.0 * x, hellings_downs(x)]);
    let lu = DenseLu::factor(3, rows.collect());
    let correlations = [3.1705584583201643, 1.4205584583201643, 0.0];
    let mut amplitudes = [0.0; 3];
    lu.solve_with_scratch(&correlations, &mut [0.0; 3], &mut amplitudes);
    let [clock, ephemeris, background] = amplitudes;
    assert_close(clock, 2.0);
    assert_close(ephemeris, 3.0);
    assert_close(background, 4.0);

    let x = 0.75;
    let held_out = clock + ephemeris * (1.0 - 2.0 * x) + background * hellings_downs(x);
    assert_close(held_out, 0.455430673966986);
}
