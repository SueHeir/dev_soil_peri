use soil_peri_poro::fixed_stress::DenseLu;

const TOL: f64 = 1e-10;

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

fn eval(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |v, c| v * x + c)
}

fn interpolate(nodes: &[i32], t: usize) -> (Vec<f64>, Vec<f64>) {
    let n = nodes.len();
    assert_eq!(n, 3 + 2 * t);
    let mut matrix = Vec::with_capacity(n * n);
    let mut rhs = Vec::with_capacity(n);
    let mut samples = Vec::with_capacity(n);
    for &node in nodes {
        let x = f64::from(node);
        let error = match node {
            -1 => 4.0,
            2 => -3.0,
            _ => 0.0,
        };
        let y = 1.0 - 2.0 * x + 3.0 * x * x + error;
        samples.push((x, y));
        let mut power = 1.0;
        for _ in 0..3 + t {
            matrix.push(power);
            power *= x;
        }
        power = 1.0;
        for _ in 0..t {
            matrix.push(-y * power);
            power *= x;
        }
        rhs.push(y * power);
    }

    let mut q = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    DenseLu::factor(n, matrix).solve_with_scratch(&rhs, &mut scratch, &mut q);
    let mut e = q.split_off(3 + t);
    e.push(1.0);
    for (x, y) in samples {
        close(eval(&q, x), y * eval(&e, x));
    }
    (q, e)
}

fn divide_monic(mut q: Vec<f64>, e: &[f64]) -> ([f64; 3], Vec<f64>) {
    let t = e.len() - 1;
    let mut quotient = [0.0; 3];
    for i in (0..3).rev() {
        quotient[i] = q[i + t];
        for (j, c) in e.iter().enumerate() {
            q[i + j] -= quotient[i] * c;
        }
    }
    q.truncate(t);
    (quotient, q)
}

#[test]
fn two_errors_are_located_and_the_quadratic_is_recovered() {
    let nodes = [-3, -2, -1, 0, 1, 2, 3];
    let (q, e) = interpolate(&nodes, 2);
    for (&c, expected) in e.iter().zip([-2.0, -1.0, 1.0]) {
        close(c, expected);
    }
    let zeros: Vec<_> = nodes
        .into_iter()
        .filter(|&x| eval(&e, f64::from(x)).abs() <= TOL)
        .collect();
    assert_eq!(zeros, [-1, 2]);

    let (p, remainder) = divide_monic(q, &e);
    for c in remainder {
        close(c, 0.0);
    }
    for (c, expected) in p.into_iter().zip([1.0, -2.0, 3.0]) {
        close(c, expected);
    }
    close(eval(&p, -0.5), 2.75);
    close(eval(&p, 1.5), 4.75);
}

#[test]
fn one_error_budget_rejects_an_interpolant_with_nonzero_remainder() {
    let (q, e) = interpolate(&[-2, -1, 0, 1, 2], 1);
    close(e[0], 10.0 / 19.0);
    close(e[1], 1.0);
    let expected = -146160.0 / 130321.0;
    close(eval(&q, -10.0 / 19.0), expected);
    let (_, remainder) = divide_monic(q, &e);
    close(remainder[0], expected);
    assert!(remainder[0].abs() > TOL);
}
