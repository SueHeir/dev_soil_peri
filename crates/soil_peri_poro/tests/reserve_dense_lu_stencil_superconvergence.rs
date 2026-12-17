use soil_peri_poro::fixed_stress::DenseLu;

fn weights(nodes: [f64; 4], rhs: [f64; 4]) -> [f64; 4] {
    let matrix = (0..4).flat_map(|k| nodes.map(|x| x.powi(k))).collect();
    let lu = DenseLu::factor(4, matrix);
    let mut result = [0.0; 4];
    lu.solve_with_scratch(&rhs, &mut [0.0; 4], &mut result);
    result
}

fn apply_monomial(nodes: [f64; 4], weights: [f64; 4], m: i32, degree: i32, h: f64) -> f64 {
    nodes
        .into_iter()
        .zip(weights)
        .map(|(x, w)| w / h.powi(m) * (h * x).powi(degree))
        .sum()
}

fn check(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn first_derivative_cancels_fourth_moment() {
    let special = [-6.0, -3.0, -2.0, 1.0];
    let control = [-6.0, -3.0, -2.0, 2.0];
    let rhs = [0.0, 1.0, 0.0, 0.0];
    let w = weights(special, rhs);
    let c = weights(control, rhs);

    for (actual, expected) in w
        .into_iter()
        .zip([-1.0 / 84.0, 1.0 / 3.0, -3.0 / 4.0, 3.0 / 7.0])
    {
        check(actual, expected);
    }
    for h in [1.0, 0.5, 0.25] {
        check(apply_monomial(special, w, 1, 4, h), 0.0);
        check(apply_monomial(special, w, 1, 5, h), 36.0 * h.powi(4));
        check(apply_monomial(control, c, 1, 4, h), 36.0 * h.powi(3));
    }
}

#[test]
fn second_derivative_cancels_fourth_moment() {
    let special = [-4.0, -2.0, -1.0, 2.0];
    let control = [-4.0, -2.0, -1.0, 3.0];
    let rhs = [0.0, 0.0, 2.0, 0.0];
    let w = weights(special, rhs);
    let c = weights(control, rhs);

    for (actual, expected) in w
        .into_iter()
        .zip([-1.0 / 18.0, 3.0 / 4.0, -8.0 / 9.0, 7.0 / 36.0])
    {
        check(actual, expected);
    }
    for h in [1.0, 0.5, 0.25] {
        check(apply_monomial(special, w, 2, 4, h), 0.0);
        check(apply_monomial(special, w, 2, 5, h), 40.0 * h.powi(3));
        check(apply_monomial(control, c, 2, 4, h), 14.0 * h.powi(2));
    }
}
