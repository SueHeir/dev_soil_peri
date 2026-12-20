use soil_peri_poro::fixed_stress::DenseLu;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn two_cells_follow_the_complementary_energy_minimum() {
    let mut previous = None;
    for w in [1.0, 3.0, 7.0] {
        let rows = [[3.0 + w, -w, -2.0], [-w, 4.0 + w, -4.0], [2.0, 4.0, 0.0]];
        let lu = DenseLu::factor(3, rows.concat());
        let mut solution = [0.0; 3];
        lu.solve_with_scratch(&[0.0, 0.0, 12.0], &mut [0.0; 3], &mut solution);
        let [q1, q2, theta] = solution;

        // With x = q2, twice the energy is 3(6-2x)^2 + 4x^2 + w(6-3x)^2.
        // Its derivative vanishes at (16+9w)x = 6(6+3w).
        let denominator = 16.0 + 9.0 * w;
        let expected_q2 = 6.0 * (6.0 + 3.0 * w) / denominator;
        close(q2, expected_q2);
        close(q1, 6.0 - 2.0 * expected_q2);
        close(theta, (36.0 + 21.0 * w) / denominator);

        let web_flow = (q1 - q2).abs();
        if let Some((last_theta, last_web_flow)) = previous {
            assert!(theta > last_theta, "twist did not increase at w={w}");
            assert!(
                web_flow < last_web_flow,
                "web flow magnitude did not decrease at w={w}"
            );
        }
        previous = Some((theta, web_flow));
    }
}

#[test]
fn three_cell_chain_balances_wall_energy_and_exceeds_unwebbed_rigidity() {
    let rows = [
        [3.0, -1.0, 0.0, -2.0],
        [-1.0, 7.0, -1.0, -2.0],
        [0.0, -1.0, 3.0, -2.0],
        [2.0, 2.0, 2.0, 0.0],
    ];
    let lu = DenseLu::factor(4, rows.concat());
    let mut solution = [0.0; 4];
    lu.solve_with_scratch(&[0.0, 0.0, 0.0, 12.0], &mut [0.0; 4], &mut solution);
    let [q1, q2, q3, theta] = solution;
    close(q1, 16.0 / 7.0);
    close(q2, 10.0 / 7.0);
    close(q3, 16.0 / 7.0);
    let left = q1 - q2;
    let right = q2 - q3;
    close(left, 6.0 / 7.0);
    close(right, -6.0 / 7.0);

    let exterior = 2.0 * q1 * q1 + 5.0 * q2 * q2 + 2.0 * q3 * q3;
    let twice_energy = exterior + left * left + right * right;
    close(twice_energy, 228.0 / 7.0);
    close(12.0 * theta, twice_energy);
    let unwebbed_rigidity = 4.0 * 3.0 * 3.0 / (2.0 + 5.0 + 2.0);
    close(unwebbed_rigidity, 4.0);
    assert!(12.0 / theta > unwebbed_rigidity);
}
