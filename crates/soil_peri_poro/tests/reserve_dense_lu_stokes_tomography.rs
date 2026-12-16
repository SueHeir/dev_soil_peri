use soil_peri_poro::fixed_stress::DenseLu;

fn tetrahedron() -> [[f64; 4]; 4] {
    let r = 3.0_f64.sqrt();
    [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
        .map(|(a, b)| [1.0, a / r, b / r, a * b / r])
}

fn dot(row: [f64; 4], state: [f64; 4]) -> f64 {
    row.iter().zip(state).map(|(x, y)| x * y).sum()
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn analyzer_recovers_stokes_and_unit_noise_covariance() {
    let analyzer = tetrahedron().map(|row| row.map(|x| x / 4.0));
    let lu = DenseLu::factor(4, analyzer.concat());
    let mut scratch = [0.0; 4];
    let mut recovered = [0.0; 4];

    for state in [[2.0, 0.4, -0.6, 1.0], [1.0, 0.0, 0.0, -1.0]] {
        let intensities = analyzer.map(|row| dot(row, state));
        check(intensities.iter().sum(), state[0]);
        lu.solve_with_scratch(&intensities, &mut scratch, &mut recovered);
        for (actual, expected) in recovered.into_iter().zip(state) {
            check(actual, expected);
        }
    }

    let mut covariance = [[0.0; 4]; 4];
    for detector in 0..4 {
        let mut unit = [0.0; 4];
        unit[detector] = 1.0;
        lu.solve_with_scratch(&unit, &mut scratch, &mut recovered);
        for (i, row) in covariance.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry += recovered[i] * recovered[j];
            }
        }
    }
    let diagonal = [4.0, 12.0, 12.0, 12.0];
    for (i, row) in covariance.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            check(entry, if i == j { diagonal[i] } else { 0.0 });
        }
    }
}

#[test]
fn tomography_recovers_mueller_rows_and_scales_stokes_norm() {
    let incident = tetrahedron();
    let lu = DenseLu::factor(4, incident.concat());
    let transmitted = incident.map(|[i, q, u, v]| {
        let a = (i + q) / 2.0;
        let b = (i - q) / 8.0;
        [a + b, a - b, u / 2.0, v / 2.0]
    });

    let expected = [
        [5.0 / 8.0, 3.0 / 8.0, 0.0, 0.0],
        [3.0 / 8.0, 5.0 / 8.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.5],
    ];
    let mut mueller = [[0.0; 4]; 4];
    let mut scratch = [0.0; 4];
    for (channel, row) in mueller.iter_mut().enumerate() {
        let rhs = transmitted.map(|output| output[channel]);
        lu.solve_with_scratch(&rhs, &mut scratch, row);
        for (&actual, target) in row.iter().zip(expected[channel]) {
            check(actual, target);
        }
    }

    let norm_squared = |[i, q, u, v]: [f64; 4]| i * i - q * q - u * u - v * v;
    let unseen = [3.0, -1.0, 1.0, 2.0];
    let output = mueller.map(|row| dot(row, unseen));
    check(norm_squared(output), norm_squared(unseen) / 4.0);
}
