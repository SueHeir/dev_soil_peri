use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "actual={actual}, expected={expected}, absolute error={error}"
    );
}

#[test]
fn unequal_layers_preserve_weighted_and_interface_modes_and_energy() {
    for s in [0.25, 1.0, 3.0] {
        let lu = DenseLu::factor(2, vec![s + 2.0, -2.0, -1.0, s + 1.0]);
        let mut scratch = [0.0; 2];
        for [q1, q2] in [[3.0, -2.0], [-1.0, 4.0]] {
            let mut p = [0.0; 2];
            lu.solve_with_scratch(&[q1, q2], &mut scratch, &mut p);
            let [p1, p2] = p;
            assert_close(p1 + 2.0 * p2, (q1 + 2.0 * q2) / s);
            assert_close(p1 - p2, (q1 - q2) / (s + 3.0));
            assert_close(
                q1 * p1 + 2.0 * q2 * p2,
                s * (p1 * p1 + 2.0 * p2 * p2) + 2.0 * (p1 - p2).powi(2),
            );
        }
    }
}

#[test]
fn equal_layer_phillips_shear_matches_phase_speed_trace_and_discriminant() {
    for wave in [1, 3] {
        let s = f64::from(wave);
        let lu = DenseLu::factor(2, vec![s + 1.0, -1.0, -1.0, s + 1.0]);
        let mut scratch = [0.0; 2];
        let mut col1 = [0.0; 2];
        let mut col2 = [0.0; 2];
        lu.solve_with_scratch(&[1.0, 0.0], &mut scratch, &mut col1);
        lu.solve_with_scratch(&[0.0, 1.0], &mut scratch, &mut col2);

        for b in [0, 1, 2] {
            let beta = f64::from(b);
            let c11 = 1.0 - (beta + 2.0) * col1[0];
            let c12 = -(beta + 2.0) * col2[0];
            let c21 = -(beta - 2.0) * col1[1];
            let c22 = -1.0 - (beta - 2.0) * col2[1];
            let half_trace = (c11 + c22) / 2.0;
            let det = c11 * c22 - c12 * c21;
            let discriminant = half_trace * half_trace - det;

            assert_close(half_trace, -beta * (s + 1.0) / (s * (s + 2.0)));
            assert_close(
                discriminant,
                beta.powi(2) / (s.powi(2) * (s + 2.0).powi(2)) + (s - 2.0) / (s + 2.0),
            );
            match (wave, b) {
                (1, 1) => assert!(discriminant < 0.0, "expected unstable shear"),
                (1, 2) | (3, 0) => assert!(discriminant > 0.0, "expected stable shear"),
                _ => {}
            }
        }
    }
}
