use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "got {actual}, expected {expected}, error {error}"
    );
}

fn factor_saddle<const N: usize>(mass: &[f64; N], jacobian: &[[f64; N]]) -> DenseLu {
    let dim = N + jacobian.len();
    let mut matrix = vec![0.0; dim * dim];
    for (i, &m) in mass.iter().enumerate() {
        matrix[i * dim + i] = m;
    }
    for (k, row) in jacobian.iter().enumerate() {
        for (i, &entry) in row.iter().enumerate() {
            matrix[(N + k) * dim + i] = entry;
            matrix[i * dim + N + k] = -entry;
        }
    }
    DenseLu::factor(dim, matrix)
}

#[test]
fn simultaneous_impacts_reflect_relative_motion() {
    let mass = [1.0, 2.0, 3.0, 4.0];
    let u = [5.0, 2.0, 0.0, -1.0];
    let mut jacobian = [[0.0; 4]; 3];
    for (i, row) in jacobian.iter_mut().enumerate() {
        row[i] = -1.0;
        row[i + 1] = 1.0;
    }
    let lu = factor_saddle(&mass, &jacobian);
    let relative_energy = |v: &[f64]| {
        mass.iter()
            .zip(v)
            .map(|(m, speed)| 0.5 * m * (speed - 0.5).powi(2))
            .sum::<f64>()
    };
    for (e, impulses) in [(0.5, [6.75, 11.25, 9.0]), (1.0, [9.0, 15.0, 12.0])] {
        let mut rhs = [0.0; 7];
        for i in 0..4 {
            rhs[i] = mass[i] * u[i];
        }
        for i in 0..3 {
            rhs[4 + i] = -e * (u[i + 1] - u[i]);
        }
        let mut solution = [0.0; 7];
        lu.solve_with_scratch(&rhs, &mut [0.0; 7], &mut solution);
        let (v, lambda) = solution.split_at(4);
        for i in 0..4 {
            check(v[i], 0.5 - e * (u[i] - 0.5));
        }
        for i in 0..3 {
            check(lambda[i], impulses[i]);
        }
        check(relative_energy(v) / relative_energy(&u), e * e);
    }
}

#[test]
fn triangle_capture_preserves_rigid_motion_and_loses_correction_energy() {
    let positions = [(0.0, 0.0), (3.0, 0.0), (0.0, 2.0)];
    let mass = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
    let u = [2.0, 1.0, -1.0, 2.0, 1.0, -2.0];
    let jacobian = [(0, 1), (1, 2), (2, 0)].map(|(i, j)| {
        let (xi, yi) = positions[i];
        let (xj, yj) = positions[j];
        let mut row = [0.0; 6];
        row[2 * i] = xi - xj;
        row[2 * i + 1] = yi - yj;
        row[2 * j] = xj - xi;
        row[2 * j + 1] = yj - yi;
        row
    });
    let lu = factor_saddle(&mass, &jacobian);
    let mut rhs = [0.0; 9];
    for i in 0..6 {
        rhs[i] = mass[i] * u[i];
    }
    let mut solution = [0.0; 9];
    lu.solve_with_scratch(&rhs, &mut [0.0; 9], &mut solution);
    let v = &solution[..6];

    let omega = 5.0 / 9.0;
    for (i, (x, y)) in positions.into_iter().enumerate() {
        check(v[2 * i], 0.5 - omega * (y - 1.0));
        check(v[2 * i + 1], -1.0 / 6.0 + omega * (x - 1.0));
    }
    let mut loss = 0.0;
    let mut correction = 0.0;
    for i in 0..6 {
        loss += 0.5 * mass[i] * (u[i].powi(2) - v[i].powi(2));
        correction += 0.5 * mass[i] * (v[i] - u[i]).powi(2);
    }
    check(loss, correction);
}
