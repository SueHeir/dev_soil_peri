use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64, context: std::fmt::Arguments<'_>) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "{context}: got {actual}, expected {expected}, absolute error {error}"
    );
}

fn check_basis<const N: usize>(a: f64, b: f64, total_m: f64, cases: [(f64, [f64; N]); N]) {
    let dim = N + 1;
    let mut bordered = vec![0.0; dim * dim];
    for i in 0..N {
        let m = (-a).max(total_m - b) + i as f64;
        let n = total_m - m;
        bordered[i * dim + i] = a * (a + 1.0) + b * (b + 1.0) + 2.0 * m * n;
        if i + 1 < N {
            let coupling = ((a - m) * (a + m + 1.0) * (b + n) * (b - n + 1.0)).sqrt();
            bordered[i * dim + i + 1] = coupling;
            bordered[(i + 1) * dim + i] = coupling;
        }
    }
    bordered[N] = 1.0;
    bordered[N * dim] = 1.0;
    let mut rhs = vec![0.0; dim];
    rhs[N] = 1.0;

    let basis = cases.map(|(j, expected)| {
        let mut matrix = bordered.clone();
        for i in 0..N {
            matrix[i * dim + i] -= j * (j + 1.0);
        }
        let lu = DenseLu::factor(dim, matrix);
        let mut scratch = vec![0.0; dim];
        let mut solution = vec![0.0; dim];
        lu.solve_with_scratch(&rhs, &mut scratch, &mut solution);

        check(solution[N], 0.0, format_args!("J={j} border multiplier"));
        let coefficients = &mut solution[..N];
        for (i, &value) in coefficients.iter().enumerate() {
            check(value, expected[i], format_args!("J={j} component {i}"));
        }
        let norm = coefficients.iter().map(|x| x * x).sum::<f64>().sqrt();
        coefficients.iter().map(|x| x / norm).collect::<Vec<_>>()
    });

    for (i, u) in basis.iter().enumerate() {
        for (k, v) in basis.iter().enumerate() {
            let dot = u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
            check(
                dot,
                if i == k { 1.0 } else { 0.0 },
                format_args!("Gram[{i},{k}]"),
            );
        }
    }
}

#[test]
fn two_spin_three_halves_at_zero_projection() {
    check_basis(
        1.5,
        1.5,
        0.0,
        [
            (0.0, [1.0, -1.0, 1.0, -1.0]),
            (1.0, [1.0, -1.0 / 3.0, -1.0 / 3.0, 1.0]),
            (2.0, [1.0, 1.0, -1.0, -1.0]),
            (3.0, [1.0, 3.0, 3.0, 1.0]),
        ],
    );
}

#[test]
fn spin_one_and_three_halves_at_half_projection() {
    let sqrt3 = 3.0_f64.sqrt();
    let sqrt6 = 6.0_f64.sqrt();
    check_basis(
        1.0,
        1.5,
        0.5,
        [
            (0.5, [1.0, -(2.0_f64 / 3.0).sqrt(), 1.0 / sqrt3]),
            (1.5, [1.0, 1.0 / sqrt6, -2.0 / sqrt3]),
            (2.5, [1.0, sqrt6, sqrt3]),
        ],
    );
}
