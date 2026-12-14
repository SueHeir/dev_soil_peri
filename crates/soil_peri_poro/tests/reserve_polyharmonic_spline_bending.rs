use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "expected {expected}, got {actual}"
    );
}

struct Spline<'a> {
    knots: &'a [f64],
    coefficients: Vec<f64>,
}

impl<'a> Spline<'a> {
    fn fit(knots: &'a [f64], y: &[f64], rho: f64) -> Self {
        let n = knots.len();
        let dim = n + 2;
        let mut matrix = vec![0.0; dim * dim];
        for (i, &xi) in knots.iter().enumerate() {
            for (j, &xj) in knots.iter().enumerate() {
                matrix[i * dim + j] = (xi - xj).abs().powi(3);
            }
            matrix[i * dim + i] += rho;
            matrix[i * dim + n] = 1.0;
            matrix[n * dim + i] = 1.0;
            matrix[i * dim + n + 1] = xi;
            matrix[(n + 1) * dim + i] = xi;
        }
        let mut rhs = vec![0.0; dim];
        rhs[..n].copy_from_slice(y);
        let mut coefficients = vec![0.0; dim];
        DenseLu::factor(dim, matrix).solve_with_scratch(
            &rhs,
            &mut vec![0.0; dim],
            &mut coefficients,
        );
        assert!(coefficients.iter().all(|c| c.is_finite()));
        Self {
            knots,
            coefficients,
        }
    }

    fn value(&self, x: f64) -> f64 {
        let (weights, affine) = self.coefficients.split_at(self.knots.len());
        affine[0]
            + affine[1] * x
            + self
                .knots
                .iter()
                .zip(weights)
                .map(|(&xi, &w)| w * (x - xi).abs().powi(3))
                .sum::<f64>()
    }

    fn curvature(&self, x: f64) -> f64 {
        self.knots
            .iter()
            .zip(&self.coefficients)
            .map(|(&xi, &w)| 6.0 * w * (x - xi).abs())
            .sum()
    }

    fn bending(&self) -> f64 {
        self.knots
            .windows(2)
            .map(|pair| {
                let left = self.curvature(pair[0]);
                let right = self.curvature(pair[1]);
                (pair[1] - pair[0]) * (left * left + left * right + right * right) / 3.0
            })
            .sum()
    }
}

#[test]
fn symmetric_peak_has_linear_tails_and_bending_six() {
    let spline = Spline::fit(&[-1.0, 0.0, 1.0], &[0.0, 1.0, 0.0], 0.0);
    for x in [-0.75, -0.25, 0.25, 0.75] {
        check(spline.value(x), 1.0 - 1.5 * x * x + 0.5 * x.abs().powi(3));
    }
    for x in [-2.0, 2.0] {
        check(spline.value(x), -1.5);
    }
    check(spline.bending(), 6.0);
}

#[test]
fn nonuniform_knots_match_natural_cubic_curvatures_and_bending() {
    let knots = [0.0, 1.0, 3.0, 4.0];
    let spline = Spline::fit(&knots, &[0.0, 1.0, -1.0, 0.0], 0.0);
    // Natural endpoints leave 6 M1 + 2 M2 = -12 and 2 M1 + 6 M2 = 12.
    for (x, expected) in knots.into_iter().zip([0.0, -3.0, 3.0, 0.0]) {
        check(spline.curvature(x), expected);
    }
    for (x, expected) in [(0.5, 0.6875), (2.0, 0.0), (3.5, -0.6875)] {
        check(spline.value(x), expected);
    }
    check(spline.bending(), 12.0);
}
