use soil_peri_poro::fixed_stress::DenseLu;

fn solve_centered(step: usize, differences: &[f64]) -> Vec<f64> {
    let n = differences.len();
    let mut matrix = vec![0.0; n * n];
    for j in 0..n - 1 {
        matrix[j * n + j] = -1.0;
        matrix[j * n + (j + step) % n] = 1.0;
    }
    matrix[(n - 1) * n..].fill(1.0);
    let mut rhs = differences.to_vec();
    rhs[n - 1] = 0.0;

    let lu = DenseLu::factor(n, matrix);
    let mut x = vec![f64::NAN; n];
    lu.solve_with_scratch(&rhs, &mut vec![0.0; n], &mut x);

    assert!(x.iter().all(|v| v.is_finite()), "step={step}, n={n}");
    let sum = x.iter().sum::<f64>();
    assert!(sum.abs() <= 1e-12, "step={step}, n={n}, sum={sum}");
    for (j, &difference) in differences.iter().enumerate() {
        let residual = x[(j + step) % n] - x[j] - difference;
        assert!(
            residual.abs() <= 1e-12,
            "step={step}, n={n}, j={j}, residual={residual}"
        );
    }
    x
}

fn dedekind_sum(a: usize, n: usize) -> f64 {
    let mut differences = vec![1.0 / n as f64; n];
    differences[0] -= 0.5;
    differences[n - 1] -= 0.5;
    let x = solve_centered(1, &differences);
    (0..n).map(|j| x[j] * x[(a * j) % n]).sum()
}

#[test]
fn recovered_sawtooth_satisfies_dedekind_reciprocity() {
    for (a, n) in [(5, 12), (7, 17), (4, 15)] {
        let sums = dedekind_sum(a, n) + dedekind_sum(n, a);
        let (a, n) = (a as i64, n as i64);
        let actual = (12 * a * n) as f64 * sums;
        let expected = (a * a + n * n + 1 - 3 * a * n) as f64;
        assert!(
            (actual - expected).abs() <= 1e-11,
            "a={a}, n={n}, actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn shifted_difference_solution_matches_residue_inversions() {
    for (a, n) in [(8, 19), (11, 16)] {
        let mut differences = vec![0.0; n];
        for (j, value) in differences.iter_mut().enumerate().skip(1) {
            *value = j as f64 / n as f64 - 0.5;
        }
        let x = solve_centered(a, &differences);

        let mut inversions = 0_i64;
        for i in 0..n {
            for j in i + 1..n {
                if (a * i) % n > (a * j) % n {
                    inversions += 1;
                }
            }
        }
        let n = n as f64;
        let actual = (n - 1.0) * (n - 2.0) / 4.0 - 3.0 * n * x[0];
        assert!(
            (actual - inversions as f64).abs() <= 1e-11,
            "a={a}, n={n}, actual={actual}, inversions={inversions}"
        );
    }
}
