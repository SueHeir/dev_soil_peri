use soil_peri_poro::fixed_stress::DenseLu;
use std::sync::OnceLock;

fn enumerate(left: usize, minimum: usize, parts: &mut Vec<usize>, states: &mut Vec<Vec<usize>>) {
    if left == 0 && parts.len() >= 2 {
        states.push(parts.clone());
    }
    for size in minimum..=left {
        parts.push(size);
        enumerate(left - size, size, parts, states);
        parts.pop();
    }
}

fn pairs(k: usize) -> f64 {
    (k * (k - 1) / 2) as f64
}

struct Chain {
    n: usize,
    states: Vec<Vec<usize>>,
    start: usize,
    a: Vec<f64>,
    lu: DenseLu,
}

impl Chain {
    fn new(n: usize) -> Self {
        let mut states = Vec::new();
        enumerate(n, 1, &mut Vec::new(), &mut states);
        let start = states.binary_search(&vec![1; n]).unwrap();
        let dim = states.len();
        let mut a = vec![0.0; dim * dim];
        for (row, parts) in states.iter().enumerate() {
            let k = parts.len();
            a[row * dim + row] = pairs(k);
            if k == 2 {
                continue;
            }
            for i in 0..k {
                for j in i + 1..k {
                    let mut merged = parts.clone();
                    let size = merged.remove(j);
                    merged[i] += size;
                    merged.sort_unstable();
                    let col = states.binary_search(&merged).unwrap();
                    a[row * dim + col] -= 1.0;
                }
            }
        }
        let lu = DenseLu::factor(dim, a.clone());
        Self {
            n,
            states,
            start,
            a,
            lu,
        }
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let dim = self.states.len();
        assert_eq!(rhs.len(), dim);
        let mut x = vec![f64::NAN; dim];
        self.lu.solve_with_scratch(rhs, &mut vec![0.0; dim], &mut x);
        assert!(x.iter().all(|value| value.is_finite()));
        for (i, row) in self.a.chunks_exact(dim).enumerate() {
            let ax = row.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>();
            let residual = ax - rhs[i];
            assert!(
                residual.abs() <= 1e-11,
                "n={}, row={i}, residual={residual}",
                self.n
            );
        }
        x
    }
}

fn chains() -> &'static [Chain; 3] {
    static CHAINS: OnceLock<[Chain; 3]> = OnceLock::new();
    CHAINS.get_or_init(|| [5, 8, 10].map(Chain::new))
}

fn check(n: usize, quantity: &str, actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "n={n}, {quantity}: got {actual}, expected {expected}"
    );
}

#[test]
fn expected_branch_lengths_by_family_size() {
    for chain in chains() {
        let n = chain.n;
        let mut total = 0.0;
        for j in 1..n {
            let counts: Vec<_> = chain
                .states
                .iter()
                .map(|parts| parts.iter().filter(|&&s| s == j).count() as f64)
                .collect();
            let length = chain.solve(&counts)[chain.start];
            check(
                n,
                &format!("branch length for j={j}"),
                length,
                2.0 / j as f64,
            );
            total += length;
        }
        let harmonic = (1..n).map(|j| 1.0 / j as f64).sum::<f64>();
        check(n, "total branch length", total, 2.0 * harmonic);
    }
}

#[test]
fn mean_pairwise_distance_moments() {
    for chain in chains() {
        let n = chain.n;
        let expected_variance = match n {
            5 => 22.0 / 15.0,
            8 => 25.0 / 21.0,
            10 => 452.0 / 405.0,
            _ => unreachable!(),
        };
        let reward: Vec<_> = chain
            .states
            .iter()
            .map(|parts| {
                parts
                    .iter()
                    .map(|&s| (s * (n - s)) as f64 / pairs(n))
                    .sum::<f64>()
            })
            .collect();
        let m = chain.solve(&reward);
        let rhs: Vec<_> = reward
            .iter()
            .zip(&m)
            .map(|(r, mean)| 2.0 * r * mean)
            .collect();
        let v = chain.solve(&rhs);
        let mean = m[chain.start];
        check(n, "mean pairwise distance", mean, 2.0);
        check(
            n,
            "variance of mean pairwise distance",
            v[chain.start] - mean * mean,
            expected_variance,
        );
    }
}
