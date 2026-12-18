use soil_peri_poro::fixed_stress::DenseLu;

type Edge = (usize, usize, f64);
const BETA: f64 = 1.0;
const POINTS: [(f64, f64); 4] = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)];

fn solve_columns(lu: &DenseLu, matrix: &mut [f64]) {
    let n = lu.dim();
    let mut rhs = vec![0.; n];
    let mut scratch = vec![0.; n];
    let mut solution = vec![0.; n];
    for col in 0..n {
        for row in 0..n {
            rhs[row] = matrix[row * n + col];
        }
        lu.solve_with_scratch(&rhs, &mut scratch, &mut solution);
        assert!(solution.iter().all(|v| v.is_finite()));
        for row in 0..n {
            matrix[row * n + col] = solution[row];
        }
    }
}

fn loop_derivatives(edges: &[Edge]) -> (f64, f64) {
    let directed: Vec<_> = edges
        .iter()
        .flat_map(|&(u, v, j)| [(u, v, j), (v, u, j)])
        .collect();
    let m = directed.len();
    let n = 2 * m;
    let mut a = vec![0.; n * n];
    let mut x = vec![0.; n * n];
    let mut y = vec![0.; n * n];
    for i in 0..n {
        a[i * n + i] = 1.;
    }
    for (e, &(u, v, _)) in directed.iter().enumerate() {
        let (dx, dy) = (POINTS[v].0 - POINTS[u].0, POINTS[v].1 - POINTS[u].1);
        for (f, &(start, w, j)) in directed.iter().enumerate() {
            if start != v || w == u {
                continue;
            }
            let (ex, ey) = (POINTS[w].0 - POINTS[v].0, POINTS[w].1 - POINTS[v].1);
            let theta = (dx * ey - dy * ex).atan2(dx * ex + dy * ey);
            let (sin, cos) = (theta / 2.).sin_cos();
            let t = (BETA * j).tanh();
            let dt = j * (1. - t * t);
            let ddt = -2. * j * t * dt;
            for (matrix, scale) in [(&mut a, -t), (&mut x, dt), (&mut y, ddt)] {
                matrix[e * n + f] = scale * cos;
                matrix[e * n + f + m] = -scale * sin;
                matrix[(e + m) * n + f] = scale * sin;
                matrix[(e + m) * n + f + m] = scale * cos;
            }
        }
    }
    let lu = DenseLu::factor(n, a);
    solve_columns(&lu, &mut x);
    solve_columns(&lu, &mut y);

    let mut first = 0.;
    let mut second = 0.;
    for i in 0..n {
        first += x[i * n + i];
        second += y[i * n + i];
        for k in 0..n {
            second += x[i * n + k] * x[k * n + i];
        }
    }
    assert!(first.is_finite() && second.is_finite());
    (-first / 4., -second / 4.)
}

fn assert_close(actual: f64, expected: f64) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!(
        (actual - expected).abs() <= 1e-11,
        "actual={actual}, expected={expected}"
    );
}

#[test]
fn triangle_matches_log_loop_derivative() {
    let edges = [(0, 1, 0.3), (1, 2, 0.4), (2, 0, 0.5)];
    let (first, _) = loop_derivatives(&edges);
    let [a, b, c] = edges.map(|(_, _, j)| (BETA * j).tanh());
    let [da, db, dc] = edges.map(|(_, _, j)| j / (BETA * j).cosh().powi(2));
    let expected = (da * b * c + a * db * c + a * b * dc) / (1. + a * b * c);
    assert_close(first, expected);
    assert!(first > 0.);
}

#[test]
fn signed_loops_match_enumerated_spin_variance() {
    let edges = [
        (0, 1, 0.3),
        (1, 2, 0.4),
        (2, 0, -0.5),
        (2, 3, 0.2),
        (3, 0, 0.6),
    ];
    let (_, correction) = loop_derivatives(&edges);
    let baseline: f64 = edges
        .iter()
        .map(|&(_, _, j)| j * j / (BETA * j).cosh().powi(2))
        .sum();

    let mut z = 0.;
    let mut sum = 0.;
    let mut sum_sq = 0.;
    for state in 0_u32..16 {
        let spin = |i: usize| if state & (1_u32 << i) == 0 { -1. } else { 1. };
        let s: f64 = edges.iter().map(|&(u, v, j)| j * spin(u) * spin(v)).sum();
        let weight = (BETA * s).exp();
        z += weight;
        sum += weight * s;
        sum_sq += weight * s * s;
    }
    let variance = sum_sq / z - (sum / z).powi(2);
    assert_close(baseline + correction, variance);
    assert!(correction.abs() > 0.1, "loop correction={correction}");
}
