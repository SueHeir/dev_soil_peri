use soil_peri_poro::fixed_stress::DenseLu;

fn system<const N: usize>(k: [f64; N], c: [f64; N], x: f64) -> (DenseLu, [f64; N]) {
    let b: [f64; N] = std::array::from_fn(|i| c[i] * (-k[i] * x).exp());
    let mut a = Vec::with_capacity(N * N);
    for i in 0..N {
        for j in 0..N {
            let delta = if i == j { 1.0 } else { 0.0 };
            a.push(delta + b[i] * b[j] / (k[i] + k[j]));
        }
    }
    (DenseLu::factor(N, a), b)
}

fn solve<const N: usize>(lu: &DenseLu, rhs: [f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    lu.solve_with_scratch(&rhs, &mut [0.0; N], &mut out);
    out
}

#[test]
fn normalized_bound_states_match_sech_profiles() {
    let c = [6.0_f64.sqrt(), 12.0_f64.sqrt()];
    for x in [-2.0, -1.0, -0.25, 0.0, 0.3, 1.0, 2.0] {
        let (lu, b) = system([1.0, 2.0], c, x);
        let f = solve(&lu, b);
        let sech = x.cosh().recip();
        let expected = [
            1.5_f64.sqrt() * sech * x.tanh(),
            3.0_f64.sqrt() / 2.0 * sech * sech,
        ];
        for i in 0..2 {
            let error = (f[i] - expected[i]).abs();
            assert!(
                error.is_finite() && error <= 1e-11,
                "x={x}, state={i}, error={error:e}"
            );
        }
    }
}

#[test]
fn finite_window_gram_matches_inverse_difference() {
    const PANELS: usize = 4096;
    let at = |x| system([1.0, 1.5, 2.5], [0.7, 2.0, 1.3], x);
    let h = 8.0 / PANELS as f64;
    let mut gram = [[0.0; 3]; 3];
    for p in 0..=PANELS {
        let (lu, b) = at(-4.0 + p as f64 * h);
        let f = solve(&lu, b);
        let weight = match p {
            0 | PANELS => 1.0,
            _ if p % 2 == 1 => 4.0,
            _ => 2.0,
        };
        for i in 0..3 {
            for j in 0..3 {
                gram[i][j] += weight * f[i] * f[j];
            }
        }
    }

    // A' = -b b^T, so (A^-1)' = f f^T.
    let (left, _) = at(-4.0);
    let (right, _) = at(4.0);
    for j in 0..3 {
        let mut unit = [0.0; 3];
        unit[j] = 1.0;
        let lo = solve(&left, unit);
        let hi = solve(&right, unit);
        for i in 0..3 {
            let expected = hi[i] - lo[i];
            let actual = gram[i][j] * h / 3.0;
            if i != j {
                assert!(
                    expected.abs() > 1e-9 && actual.abs() > 1e-9,
                    "unresolved off-diagonal ({i},{j}): {actual:e} vs {expected:e}"
                );
            }
            let error = (actual - expected).abs();
            assert!(
                error.is_finite() && error <= 1e-9,
                "Gram ({i},{j}): {actual:e} vs {expected:e}, error={error:e}"
            );
        }
    }
}
