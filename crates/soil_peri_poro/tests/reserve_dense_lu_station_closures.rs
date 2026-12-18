use soil_peri_poro::fixed_stress::DenseLu;

const BASELINES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const B: [f64; 6] = [2.0, -1.0, 3.0, 4.0, 1.0, -2.0];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn energy(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum()
}

fn solve_saddle<const N: usize>(design: [[f64; N]; 6]) -> ([f64; 6], [f64; N]) {
    let dim = B.len() + N;
    let mut matrix = vec![0.0; dim * dim];
    for (row, coefficients) in design.iter().enumerate() {
        matrix[row * dim + row] = 1.0;
        for (station, &value) in coefficients.iter().enumerate() {
            let col = B.len() + station;
            matrix[row * dim + col] = value;
            matrix[col * dim + row] = value;
        }
    }
    let mut rhs = vec![0.0; dim];
    rhs[..B.len()].copy_from_slice(&B);
    let mut scratch = vec![0.0; dim];
    let mut solution = vec![f64::NAN; dim];
    DenseLu::factor(dim, matrix.clone()).solve_with_scratch(&rhs, &mut scratch, &mut solution);
    assert!(solution.iter().all(|v| v.is_finite()));
    for (row, expected) in matrix.chunks_exact(dim).zip(rhs) {
        close(
            row.iter().zip(&solution).map(|(a, x)| a * x).sum(),
            expected,
        );
    }
    let (r, x) = solution.split_at(B.len());
    (r.try_into().unwrap(), x.try_into().unwrap())
}

fn triangle_closures([e01, e02, e03, e12, e13, e23]: [f64; 6]) -> [f64; 4] {
    [
        e01 + e12 - e02,
        e01 + e13 - e03,
        e02 + e23 - e03,
        e12 + e23 - e13,
    ]
}

#[test]
fn unwrapped_phase_preserves_triangle_closures() {
    let design = BASELINES.map(|(i, j)| {
        let mut row = [0.0; 3];
        if i != 0 {
            row[i - 1] = 1.0;
        }
        row[j - 1] = -1.0;
        row
    });
    let (r, phases) = solve_saddle(design);
    for (phase, expected) in phases.into_iter().zip([-1.0 / 4.0, -9.0 / 4.0, -3.0 / 2.0]) {
        close(phase, expected);
    }

    let closures = triangle_closures(B);
    for ((original, residual), expected) in closures
        .into_iter()
        .zip(triangle_closures(r))
        .zip([7.0, 0.0, -6.0, 1.0])
    {
        close(original, expected);
        close(residual, original);
    }
    close(energy(&r), energy(&closures) / 4.0);
    close(energy(&r), 43.0 / 2.0);
}

#[test]
fn log_amplitude_residuals_match_centered_opposite_edge_sums() {
    let design = BASELINES.map(|(i, j)| {
        let mut row = [0.0; 4];
        row[i] = 1.0;
        row[j] = 1.0;
        row
    });
    let (r, amplitudes) = solve_saddle(design);
    for (amplitude, expected) in
        amplitudes
            .into_iter()
            .zip([5.0 / 6.0, 7.0 / 3.0, -2.0 / 3.0, -1.0 / 6.0])
    {
        close(amplitude, expected);
    }

    let pairs = [(0, 5), (1, 4), (2, 3)];
    let sums = pairs.map(|(a, b)| B[a] + B[b]);
    let mean = sums.iter().sum::<f64>() / 3.0;
    for (((a, b), sum), expected) in pairs.into_iter().zip(sums).zip([0.0, 0.0, 7.0]) {
        close(sum, expected);
        let residual = (sum - mean) / 2.0;
        close(r[a], residual);
        close(r[b], residual);
    }
    close(energy(&r), 49.0 / 3.0);
}
