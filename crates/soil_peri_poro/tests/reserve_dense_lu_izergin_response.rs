use soil_peri_poro::fixed_stress::DenseLu;

const X: [f64; 3] = [1.0, 2.0, 4.0];
const Y: [f64; 3] = [0.0, 0.5, 0.75];

fn ensemble() -> Vec<(f64, [f64; 3])> {
    let mut states = Vec::new();
    'candidate: for mut code in 0..3_i32.pow(9) {
        let mut columns = [0; 3];
        let mut weight = 1.0;
        let mut scores = [0.0; 3];
        for (i, x) in X.iter().enumerate() {
            let mut row = 0;
            for (j, y) in Y.iter().enumerate() {
                let entry = code % 3 - 1;
                code /= 3;
                if entry == 0 {
                    let u = x - y;
                    let local = if row != columns[j] { u + 1.0 } else { u };
                    weight *= local;
                    scores[i] += local.recip();
                }
                row += entry;
                columns[j] += entry;
                if !(0..=1).contains(&row) || !(0..=1).contains(&columns[j]) {
                    continue 'candidate;
                }
            }
            if row != 1 {
                continue 'candidate;
            }
        }
        if columns == [1; 3] {
            states.push((weight, scores));
        }
    }
    assert_eq!(states.len(), 7);
    let partition: f64 = states.iter().map(|s| s.0).sum();
    assert_eq!(partition, 647.8125);
    for (weight, _) in &mut states {
        *weight /= partition;
    }
    states
}

fn mean(states: &[(f64, [f64; 3])], i: usize) -> f64 {
    states.iter().map(|(p, s)| p * s[i]).sum()
}

// Entry (i, j) is the derivative of row i dotted with inverse column j.
fn response() -> [[f64; 3]; 3] {
    let mut matrix = Vec::with_capacity(9);
    let mut derivatives = [[0.0; 3]; 3];
    for (i, x) in X.iter().enumerate() {
        for (j, y) in Y.iter().enumerate() {
            let u = x - y;
            let m = 1.0 / (u * (u + 1.0));
            matrix.push(m);
            derivatives[i][j] = -(2.0 * u + 1.0) * m * m;
        }
    }
    let lu = DenseLu::factor(3, matrix);
    let mut scratch = [0.0; 3];
    let mut result = [[0.0; 3]; 3];
    for j in 0..3 {
        let mut rhs = [0.0; 3];
        rhs[j] = 1.0;
        let mut z = [0.0; 3];
        lu.solve_with_scratch(&rhs, &mut scratch, &mut z);
        for (i, d) in derivatives.iter().enumerate() {
            result[i][j] = d.iter().zip(z).map(|(a, b)| a * b).sum();
        }
    }
    result
}

fn check(i: usize, k: usize, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-9,
        "rows ({i}, {k}): LU={actual}, enumeration={expected}, error={error}"
    );
}

#[test]
fn row_score_means() {
    let states = ensemble();
    let r = response();
    for (i, x) in X.iter().enumerate() {
        let product_term: f64 = Y
            .iter()
            .map(|y| {
                let u = x - y;
                u.recip() + (u + 1.0).recip()
            })
            .sum();
        let vandermonde: f64 = (0..3).filter(|&k| k != i).map(|k| (x - X[k]).recip()).sum();
        check(i, i, product_term - vandermonde + r[i][i], mean(&states, i));
    }
}

#[test]
fn distinct_row_score_covariances() {
    let states = ensemble();
    let r = response();
    for i in 0..3 {
        for k in i + 1..3 {
            let mi = mean(&states, i);
            let mk = mean(&states, k);
            let covariance = states
                .iter()
                .map(|(p, s)| p * (s[i] - mi) * (s[k] - mk))
                .sum();
            let actual = -1.0 / (X[i] - X[k]).powi(2) - r[i][k] * r[k][i];
            check(i, k, actual, covariance);
        }
    }
}
