use soil_peri_poro::fixed_stress::DenseLu;

type State = [f64; 5]; // E, A1, A2, B1, B2

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn check_equations(matrix: &[State; 5], x: State, rhs: State) {
    for (row, expected) in matrix.iter().zip(rhs) {
        check(row.iter().zip(x).map(|(a, b)| a * b).sum(), expected);
    }
}

#[test]
fn stationary_product_ratio_is_lower_than_binding_ratio() {
    let balance = [
        [-5., 1., 2., 3., 4.],
        [2., -2., 0., 0., 0.],
        [0., 1., -2., 0., 0.],
        [3., 0., 0., -4., 0.],
        [0., 0., 0., 1., -4.],
    ];
    let mut normalized = balance;
    normalized[0] = [1.; 5];
    let lu = DenseLu::factor(5, normalized.concat());
    let mut p = [0.; 5];
    lu.solve_with_scratch(&[1., 0., 0., 0., 0.], &mut [0.; 5], &mut p);

    check_equations(&balance, p, [0.; 5]);
    check(p.iter().sum(), 1.);
    for (population, weight) in p.into_iter().zip([16., 16., 8., 12., 3.]) {
        check(population, weight / 55.);
    }

    let [e, _, a2, _, b2] = p;
    let binding_ratio = (balance[3][0] * e) / (balance[1][0] * e);
    let product_ratio = b2 / a2; // Both product release rates are one.
    check(binding_ratio, 3. / 2.);
    check(product_ratio, 3. / 8.);
    assert!(product_ratio < binding_ratio);
}

#[test]
fn waiting_moments_until_first_product_allow_rebinding() {
    // Only dissociation returns to E; product exits still contribute to the diagonal.
    let q: [State; 5] = [
        [-5., 2., 0., 3., 0.],
        [1., -2., 1., 0., 0.],
        [1., 0., -2., 0., 0.],
        [3., 0., 0., -4., 1.],
        [3., 0., 0., 0., -4.],
    ];
    let minus_q = q.map(|row| row.map(|rate| -rate));
    let lu = DenseLu::factor(5, minus_q.concat());
    let mut scratch = [0.; 5];
    let mut m = [0.; 5];
    let mut s = [0.; 5];
    lu.solve_with_scratch(&[1.; 5], &mut scratch, &mut m);
    let twice_m = m.map(|mean| 2. * mean);
    lu.solve_with_scratch(&twice_m, &mut scratch, &mut s);

    check_equations(&minus_q, m, [1.; 5]);
    check_equations(&minus_q, s, twice_m);
    for (mean, expected) in m.into_iter().zip([5., 4.5, 3., 5., 4.]) {
        check(mean, expected);
    }
    for (second, numerator) in s.into_iter().zip([496., 438., 281., 498., 394.]) {
        check(second, numerator / 11.);
    }
    check(s[0] - m[0] * m[0], 221. / 11.);
}
