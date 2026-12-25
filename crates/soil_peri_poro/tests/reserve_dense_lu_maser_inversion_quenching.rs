use soil_peri_poro::fixed_stress::DenseLu;

#[track_caller]
fn check_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn check_system<const N: usize>(matrix: &[f64], x: &[f64; N], rhs: &[f64; N]) {
    assert!(x.iter().all(|v| v.is_finite()));
    for (row, &b) in matrix.as_chunks::<N>().0.iter().zip(rhs) {
        let ax = row.iter().zip(x).map(|(a, v)| a * v).sum::<f64>();
        check_close(ax, b);
    }
}

#[test]
fn pumped_inversion_stays_positive_as_stimulated_emission_increases() {
    let mut previous = None;
    for w in [0.0, 1.0, 3.0, 9.0] {
        let balances = [4.0, 0.0, -8.0, w, -1.0 - w, 6.0, 1.0, 1.0, 1.0];
        let rhs = [0.0, 0.0, 1.0];
        let lu = DenseLu::factor(3, balances.to_vec());
        let mut populations = [0.0; 3];
        lu.solve_with_scratch(&rhs, &mut [0.0; 3], &mut populations);
        check_system(&balances, &populations, &rhs);

        let [n0, n1, n2] = populations;
        let d = 9.0 + 5.0 * w;
        check_close(n0, 2.0 * (1.0 + w) / d);
        check_close(n1, 2.0 * (3.0 + w) / d);
        check_close(n2, (1.0 + w) / d);

        let inversion = n1 - n0;
        check_close(inversion, 4.0 / d);
        assert!(inversion > 0.0);
        let emission = w * inversion;
        check_close(emission, 4.0 * w / d);
        assert!(emission < 4.0 / 5.0);
        if let Some(last) = previous {
            assert!(emission > last, "W={w}: {emission} did not exceed {last}");
        }
        previous = Some(emission);
    }
}

#[test]
fn quenched_pulse_matches_photon_branching_and_conditional_holding_times() {
    for (q, photon_yield, mean_time) in [
        (0.0, 3.0 / 4.0, 9.0 / 8.0),
        (1.0, 2.0 / 9.0, 4.0 / 9.0),
        (2.0, 3.0 / 25.0, 3.0 / 10.0),
        (4.0, 1.0 / 18.0, 7.0 / 36.0),
    ] {
        let k = [8.0 + q, 0.0, -6.0, 1.0 + 2.0 * q];
        let lu = DenseLu::factor(2, k.to_vec());
        let initial = [1.0, 0.0];
        let mut scratch = [0.0; 2];
        let mut u = [0.0; 2];
        let mut m = [0.0; 2];
        lu.solve_with_scratch(&initial, &mut scratch, &mut u);
        check_system(&k, &u, &initial);
        lu.solve_with_scratch(&u, &mut scratch, &mut m);
        check_system(&k, &m, &u);

        check_close(u[1], photon_yield);
        check_close(m[1] / u[1], mean_time);
    }
}
