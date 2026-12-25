use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::TAU;

#[test]
fn permuted_dirichlet_unit_loads_match_green_function() {
    const N: usize = 7;
    let order: [usize; N] = [3, 5, 0, 6, 2, 1, 4];
    let mut matrix = vec![0.0; N * N];
    for (row, &original) in matrix.as_chunks_mut::<N>().0.iter_mut().zip(&order) {
        for (col, entry) in row.iter_mut().enumerate() {
            *entry = match original.abs_diff(col) {
                0 => 2.0,
                1 => -1.0,
                _ => 0.0,
            };
        }
    }

    let lu = DenseLu::factor(N, matrix);
    let mut scratch = [0.0; N];
    let mut x = [0.0; N];
    for j in 1..=N {
        let rhs = order.map(|original| if original + 1 == j { 1.0 } else { 0.0 });
        scratch.fill(-17.0);
        x.fill(23.0);
        lu.solve_with_scratch(&rhs, &mut scratch, &mut x);

        for (i, &actual) in (1..=N).zip(&x) {
            let expected = (i.min(j) * (8 - i.max(j))) as f64 / 8.0;
            assert!(
                actual.is_finite() && (actual - expected).abs() <= 1e-13,
                "i={i}, j={j}: got {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn periodic_cosine_modes_match_inverse_eigenvalues() {
    const N: usize = 8;
    let mut matrix = vec![0.0; N * N];
    for (i, row) in matrix.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        row[i] = 3.0;
        row[(i + N - 1) % N] = -1.0;
        row[(i + 1) % N] = -1.0;
    }

    let lu = DenseLu::factor(N, matrix);
    let mut scratch = [0.0; N];
    let mut x = [0.0; N];
    for k in 0..=4 {
        let angle = TAU * f64::from(k) / N as f64;
        let rhs: [f64; N] = std::array::from_fn(|i| (angle * i as f64).cos());
        let eigenvalue = 3.0 - 2.0 * angle.cos();
        scratch.fill(31.0);
        x.fill(-19.0);
        lu.solve_with_scratch(&rhs, &mut scratch, &mut x);

        for (i, &actual) in x.iter().enumerate() {
            let expected = rhs[i] / eigenvalue;
            assert!(
                actual.is_finite() && (actual - expected).abs() <= 1e-13,
                "i={i}, k={k}: got {actual}, expected {expected}"
            );
        }
    }
}
