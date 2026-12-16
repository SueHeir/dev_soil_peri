use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "expected {expected}, got {actual}, absolute error {error}"
    );
}

#[test]
fn concentric_spheres_match_series_resistance() {
    let area = [1.0, 4.0];
    let f = [[0.0, 1.0], [0.25, 0.75]];
    let eps = [0.5, 0.25];
    let e = [12.0, 1.0];

    let mut matrix = vec![1.0, 0.0, 0.0, 1.0];
    let mut rhs = [0.0; 2];
    for i in 0..2 {
        for k in 0..2 {
            matrix[2 * i + k] -= (1.0 - eps[i]) * f[i][k];
        }
        rhs[i] = eps[i] * e[i];
    }
    let mut j = [0.0; 2];
    DenseLu::factor(2, matrix).solve_with_scratch(&rhs, &mut [0.0; 2], &mut j);

    let power = (e[0] - e[1]) / (1.0 + 1.0 + 0.75);
    check(j[0], 8.0);
    check(j[1], 4.0);
    for (i, expected) in [power, -power].into_iter().enumerate() {
        let g = f[i][0] * j[0] + f[i][1] * j[1];
        check(area[i] * (j[i] - g), expected);
    }
}

#[test]
fn floating_shield_balances_face_and_plate_powers() {
    let (hot, cold) = (13.0, 1.0);
    let (eps_hot, eps_cold) = (0.5, 0.25);

    // The last row imposes (J_hot - hot) + (J_cold - cold) = 0 per unit area.
    let matrix = [[1.0, 0.0, -eps_hot], [0.0, 1.0, -eps_cold], [1.0, 1.0, 0.0]];
    let rhs = [(1.0 - eps_hot) * hot, (1.0 - eps_cold) * cold, hot + cold];
    let mut solution = [0.0; 3];
    DenseLu::factor(3, matrix.concat()).solve_with_scratch(&rhs, &mut [0.0; 3], &mut solution);
    let [j_hot, j_cold, shield_e] = solution;

    let flux = (hot - cold) / (2.0 + 4.0);
    check(j_hot, 11.0);
    check(j_cold, 3.0);
    check(shield_e, 9.0);
    let faces = [j_hot - hot, j_cold - cold];
    check(faces[0], -flux);
    check(faces[1], flux);
    check(faces[0] + faces[1], 0.0);
    let plates = [hot - j_hot, cold - j_cold];
    check(plates[0], flux);
    check(plates[1], -flux);
    check(plates[0] + plates[1], 0.0);
}
