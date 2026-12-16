use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(label: &str, degree: usize, actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "{label}[{degree}]: expected {expected}, got {actual}"
    );
}

fn check_contact(c: [f64; 8], expected_q: [f64; 4], expected_p: [f64; 4], expected_seventh: f64) {
    let degrees = [6, 5, 4];
    let mut matrix = Vec::with_capacity(9);
    for k in degrees {
        matrix.extend([c[k - 1], c[k - 2], c[k - 3]]);
    }
    let rhs = degrees.map(|k| -c[k]);
    let mut q = [1.0, 0.0, 0.0, 0.0];
    DenseLu::factor(3, matrix).solve_with_scratch(&rhs, &mut [0.0; 3], &mut q[1..]);

    let qf = |k: usize| (0..=k.min(3)).map(|j| q[j] * c[k - j]).sum::<f64>();
    let p = [0, 1, 2, 3].map(qf);
    for k in 0..=3 {
        assert_close("Q", k, q[k], expected_q[k]);
        assert_close("P", k, p[k], expected_p[k]);
    }
    for k in 4..=6 {
        assert_close("Qf-P", k, qf(k), 0.0);
    }
    assert_close("Qf-P", 7, qf(7), expected_seventh);
}

#[test]
fn exp_pade_3_3_contact() {
    check_contact(
        [
            1.0,
            1.0,
            1.0 / 2.0,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5040.0,
        ],
        [1.0, -1.0 / 2.0, 1.0 / 10.0, -1.0 / 120.0],
        [1.0, 1.0 / 2.0, 1.0 / 10.0, 1.0 / 120.0],
        -1.0 / 100_800.0,
    );
}

#[test]
fn log_one_plus_x_pade_3_3_contact() {
    check_contact(
        [
            0.0,
            1.0,
            -1.0 / 2.0,
            1.0 / 3.0,
            -1.0 / 4.0,
            1.0 / 5.0,
            -1.0 / 6.0,
            1.0 / 7.0,
        ],
        [1.0, 3.0 / 2.0, 3.0 / 5.0, 1.0 / 20.0],
        [0.0, 1.0, 1.0, 11.0 / 60.0],
        1.0 / 2800.0,
    );
}
