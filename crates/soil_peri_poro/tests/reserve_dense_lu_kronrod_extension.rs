use soil_peri_poro::fixed_stress::DenseLu;

fn solve<const N: usize>(matrix: Vec<f64>, rhs: [f64; N]) -> [f64; N] {
    let mut result = [0.0; N];
    DenseLu::factor(N, matrix).solve_with_scratch(&rhs, &mut [0.0; N], &mut result);
    assert!(result.iter().all(|x| x.is_finite()));
    result
}

// Coefficients are in ascending powers; the leading 1 of E is implicit.
fn extension<const N: usize>(p: [f64; N], moment: fn(usize) -> f64) -> [f64; N] {
    let shifted = |k: usize| {
        p.iter()
            .enumerate()
            .map(|(i, c)| c * moment(k + i))
            .sum::<f64>()
    };
    let mut matrix = Vec::with_capacity(N * N);
    for k in 0..N {
        matrix.extend((0..N).map(|j| shifted(k + j)));
    }
    solve(matrix, std::array::from_fn(|k| -shifted(k + N)))
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn uniform_moment(k: usize) -> f64 {
    if k.is_multiple_of(2) {
        1.0 / (k + 1) as f64
    } else {
        0.0
    }
}

#[test]
fn uniform_extension_interlaces_and_integrates_through_degree_eleven() {
    let [constant, linear, quadratic, cubic] =
        extension([0.0, -3.0 / 5.0, 0.0, 1.0], uniform_moment);
    check(constant, 155.0 / 891.0);
    check(linear, 0.0);
    check(quadratic, -10.0 / 9.0);
    check(cubic, 0.0);

    let gap = (quadratic * quadratic - 4.0 * constant).sqrt();
    let inner = ((-quadratic - gap) / 2.0).sqrt();
    let outer = ((-quadratic + gap) / 2.0).sqrt();
    let gaussian = (3.0_f64 / 5.0).sqrt();
    let nodes = [-outer, -gaussian, -inner, 0.0, inner, gaussian, outer];
    assert!(nodes.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    assert!(nodes.windows(2).all(|pair| pair[0] < pair[1]));

    let vandermonde = (0..7).flat_map(|k| nodes.map(|x| x.powi(k))).collect();
    let weights: [f64; 7] = solve(vandermonde, std::array::from_fn(uniform_moment));
    assert!(weights.iter().all(|&w| w > 0.0));
    for k in 0..=11 {
        let actual = nodes.iter().zip(weights).map(|(x, w)| w * x.powi(k)).sum();
        check(actual, uniform_moment(k as usize));
    }
}

#[test]
fn exponential_extension_has_a_nonreal_pair() {
    let [c, b, a] = extension([2.0, -4.0, 1.0], |k| (1..=k).map(|i| i as f64).product());
    check(c, -33.0);
    check(b, 9.0);
    check(a, -9.0);

    let discriminant =
        a * a * b * b - 4.0 * b.powi(3) - 4.0 * a.powi(3) * c - 27.0 * c * c + 18.0 * a * b * c;
    assert!(discriminant.is_finite() && discriminant < 0.0);
    assert!(
        (discriminant + 73872.0).abs() <= 1e-8,
        "discriminant: {discriminant}"
    );
}
