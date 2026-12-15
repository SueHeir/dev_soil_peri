use soil_peri_poro::darcy;

struct Gasket {
    triangles: Vec<[usize; 3]>,
    neighbors: Vec<Vec<usize>>,
}

impl Gasket {
    fn new(vertices: usize, triangles: Vec<[usize; 3]>) -> Self {
        let mut neighbors = vec![Vec::new(); vertices];
        for &[a, b, c] in &triangles {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                neighbors[i].push(j);
                neighbors[j].push(i);
            }
        }
        Self {
            triangles,
            neighbors,
        }
    }

    fn refine(&self) -> Self {
        let mut vertices = self.neighbors.len();
        let mut triangles = Vec::new();
        for &[a, b, c] in &self.triangles {
            let [x, y, t] = [vertices, vertices + 1, vertices + 2];
            vertices += 3;
            triangles.extend([[a, x, t], [x, b, y], [t, y, c]]);
        }
        Self::new(vertices, triangles)
    }

    fn h(&self, p: &[f64], i: usize) -> f64 {
        let family: Vec<_> = self.neighbors[i]
            .iter()
            .map(|&j| (1.0, p[j], 1.0, 1.0))
            .collect();
        let div = darcy::flux_divergence(p[i], &family);
        let value = -darcy::pressure_rate(1.0, div, 0.0, 0.0);
        assert!(div.is_finite() && value.is_finite(), "vertex {i}");
        value
    }
}

#[test]
fn midpoint_extension_transforms_grounded_residuals() {
    let mut coarse = Gasket::new(3, vec![[0, 1, 2]]).refine();
    for level in 1..=3 {
        let fine = coarse.refine();
        let mut p = vec![0.0; coarse.neighbors.len()];
        for (i, value) in p.iter_mut().enumerate().skip(3) {
            *value = f64::from((i % 7) as i32 - 3);
        }
        for z in [-1.0, 0.5, 3.0] {
            let d = (2.0 - z) * (5.0 - z);
            let mut ext = p.clone();
            for &[a, b, c] in &coarse.triangles {
                for (u, v, w) in [(a, b, c), (b, c, a), (c, a, b)] {
                    ext.push(((4.0 - z) * (p[u] + p[v]) + 2.0 * p[w]) / d);
                }
            }
            assert_eq!(ext.len(), fine.neighbors.len());
            for i in 3..ext.len() {
                let actual = fine.h(&ext, i) - z * ext[i];
                let expected = if i < p.len() {
                    (6.0 - z) / d * (coarse.h(&p, i) - z * (5.0 - z) * p[i])
                } else {
                    0.0
                };
                assert!(
                    actual.is_finite()
                        && expected.is_finite()
                        && (actual - expected).abs() <= 1e-12,
                    "level {level}, z={z}, vertex {i}: got {actual}, expected {expected}"
                );
            }
        }
        coarse = fine;
    }
}

fn shifted_nullity(mut matrix: Vec<Vec<f64>>, shift: f64) -> usize {
    let n = matrix.len();
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] -= shift;
    }
    let mut rank = 0;
    for col in 0..n {
        let pivot = (rank..n)
            .max_by(|&i, &j| matrix[i][col].abs().total_cmp(&matrix[j][col].abs()))
            .unwrap();
        if matrix[pivot][col].abs() <= 1e-10 {
            continue;
        }
        matrix.swap(rank, pivot);
        let (top, below) = matrix.split_at_mut(rank + 1);
        let pivot_row = &top[rank];
        for row in below {
            let factor = row[col] / pivot_row[col];
            assert!(factor.is_finite());
            for j in col..n {
                row[j] -= factor * pivot_row[j];
                assert!(row[j].is_finite());
            }
        }
        rank += 1;
    }
    n - rank
}

#[test]
fn grounded_unit_columns_have_expected_exceptional_nullities() {
    let mut gasket = Gasket::new(3, vec![[0, 1, 2]]);
    for (level, (at_five, at_six)) in [(2, 0), (3, 3), (6, 12), (15, 39)].into_iter().enumerate() {
        gasket = gasket.refine();
        let n = gasket.neighbors.len() - 3;
        let mut matrix = vec![vec![0.0; n]; n];
        let mut p = vec![0.0; n + 3];
        for col in 0..n {
            p[col + 3] = 1.0;
            for (i, row) in matrix.iter_mut().enumerate() {
                row[col] = gasket.h(&p, i + 3);
            }
            p[col + 3] = 0.0;
        }
        for (shift, expected) in [(5.0, at_five), (6.0, at_six)] {
            assert_eq!(
                shifted_nullity(matrix.clone(), shift),
                expected,
                "level {}, shift {shift}",
                level + 1
            );
        }
    }
}
