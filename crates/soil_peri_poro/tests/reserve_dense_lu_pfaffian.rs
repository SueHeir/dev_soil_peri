use soil_peri_poro::fixed_stress::DenseLu;

const N: usize = 6;
const X: [f64; N] = [16., 1., 1024., 4., 256., 64.];

fn schur_product(indices: &[usize]) -> f64 {
    let mut product = 1.0;
    for (pos, &i) in indices.iter().enumerate() {
        for &j in &indices[pos + 1..] {
            product *= (X[j] - X[i]) / (X[j] + X[i]);
        }
    }
    product
}

fn matching_sum(indices: &[usize]) -> (f64, usize) {
    let Some((&first, rest)) = indices.split_first() else {
        return (1.0, 1);
    };
    let mut sum = 0.0;
    let mut count = 0;
    for pos in 0..rest.len() {
        let mut remaining = rest.to_vec();
        let partner = remaining.remove(pos);
        let (weight, matches) = matching_sum(&remaining);
        sum += weight / (X[first] + X[partner]);
        count += matches;
    }
    (sum, count)
}

fn check_inverse(m: i32, c: f64, p: impl Fn(&[usize]) -> f64) {
    let all: Vec<_> = (0..N).collect();
    let denominator = c * p(&all);
    let mut expected = [[0.0; N]; N];
    for i in 0..N {
        for j in i + 1..N {
            let minor: Vec<_> = (0..N).filter(|&k| k != i && k != j).collect();
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            let entry = sign * p(&minor) / denominator;
            expected[i][j] = entry;
            expected[j][i] = -entry;
        }
    }

    let mut matrix = Vec::with_capacity(N * N);
    for xi in X {
        for xj in X {
            matrix.push(c * (xj - xi) / (xj + xi).powi(m));
        }
    }
    let lu = DenseLu::factor(N, matrix);
    let mut scratch = [0.0; N];
    for j in 0..N {
        let mut rhs = [0.0; N];
        rhs[j] = 1.0;
        let mut column = [f64::NAN; N];
        lu.solve_with_scratch(&rhs, &mut scratch, &mut column);
        for (i, &actual) in column.iter().enumerate() {
            let target = expected[i][j];
            let error = (actual - target).abs();
            assert!(
                error.is_finite() && error <= 1e-11,
                "inverse[{i},{j}]: got {actual}, expected {target}, absolute error {error:e}"
            );
        }
    }
}

#[test]
fn inverse_matches_schur_identity() {
    check_inverse(1, 1.0, schur_product);
}

#[test]
fn inverse_matches_pfaffian_hafnian_identity() {
    check_inverse(2, 128.0, |indices| {
        let (hafnian, count) = matching_sum(indices);
        assert_eq!(
            count,
            if indices.len() == N { 15 } else { 3 },
            "{indices:?}"
        );
        schur_product(indices) * hafnian
    });
}
