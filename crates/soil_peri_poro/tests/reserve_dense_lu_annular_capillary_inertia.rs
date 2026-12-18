use soil_peri_poro::fixed_stress::DenseLu;

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-13,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn translating_boundaries_recover_annular_added_mass() {
    let lu = DenseLu::factor(2, vec![1.0, -1.0, 1.0, -0.25]);
    let mut mass_over_pi = [[0.0; 2]; 2];

    for (column, rhs) in [[1.0, 0.0], [0.0, 1.0]].into_iter().enumerate() {
        let mut solution = [0.0; 2];
        lu.solve_with_scratch(&rhs, &mut [0.0; 2], &mut solution);
        let [a, b] = solution;
        assert!(a.is_finite() && b.is_finite());
        let derivative = |r: f64| a - b / r.powi(2);
        check(derivative(1.0), rhs[0]);
        check(derivative(2.0), rhs[1]);

        let f = |r: f64| a * r + b / r;
        mass_over_pi[0][column] = -f(1.0);
        mass_over_pi[1][column] = 2.0 * f(2.0);
    }

    let [[m11, m12], [m21, m22]] = mass_over_pi;
    check(m11, 5.0 / 3.0);
    check(m12, -8.0 / 3.0);
    check(m21, -8.0 / 3.0);
    check(m22, 20.0 / 3.0);
    check(m12, m21);
    check(m11 + m12 + m21 + m22, 3.0);
}

#[test]
fn rigid_core_quadrupole_reverses_sign_across_capillary_resonance() {
    for (s, expected_h) in [(0.5, 60.0 / 11.0), (1.0, -60.0 / 23.0)] {
        let rows = [
            [2.0, -2.0, 0.0],
            [4.0, -0.25, -1.0],
            [-4.0 * s, -s / 4.0, 0.75],
        ];
        let lu = DenseLu::factor(3, rows.concat());
        let mut solution = [0.0; 3];
        lu.solve_with_scratch(&[0.0, 0.0, 1.0], &mut [0.0; 3], &mut solution);
        let [a, b, h] = solution;
        assert!(a.is_finite() && b.is_finite() && h.is_finite());

        let derivative = |r: f64| 2.0 * a * r - 2.0 * b / r.powi(3);
        let f_outer = 4.0 * a + b / 4.0;
        check(derivative(1.0), 0.0);
        check(derivative(2.0), h);
        check(0.75 * h - s * f_outer, 1.0);
        check(h, expected_h);
        check(f_outer / h, 17.0 / 15.0);
        check(0.75 * h / f_outer, 45.0 / 68.0);
    }
}
