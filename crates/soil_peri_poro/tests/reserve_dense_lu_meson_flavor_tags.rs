use soil_peri_poro::fixed_stress::DenseLu;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve_checked(lu: &DenseLu, matrix: &[f64; 16], rhs: [f64; 4]) -> [f64; 4] {
    let mut scratch = [0.0; 4];
    let mut out = [f64::NAN; 4];
    lu.solve_with_scratch(&rhs, &mut scratch, &mut out);
    assert!(out.iter().all(|v| v.is_finite()));
    for (row, target) in matrix.as_chunks::<4>().0.iter().zip(rhs) {
        let product = row.iter().zip(out).map(|(a, v)| a * v).sum();
        check(product, target);
    }
    out
}

#[test]
fn integrated_neutral_meson_mixed_fraction() {
    for (x, y, mixed) in [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 1.0 / 8.0),
        (1.0, -1.0 / 3.0, 5.0 / 18.0),
        (3.0, 0.25, 29.0 / 64.0),
    ] {
        let matrix = [
            1.0, y, 0.0, 0.0, y, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, x, 0.0, 0.0, -x, 1.0,
        ];
        let lu = DenseLu::factor(4, matrix.to_vec());
        let [s, h, d, q] = solve_checked(&lu, &matrix, [1.0, 0.0, 1.0, 0.0]);
        let expected_s = 1.0 / (1.0 - y * y);
        let expected_d = 1.0 / (1.0 + x * x);
        check(s, expected_s);
        check(h, -y * expected_s);
        check(d, expected_d);
        check(q, x * expected_d);
        check((s - d) / (2.0 * s), mixed);
    }
}

#[test]
fn correlated_opposite_flavor_like_sign_fractions() {
    let (a, b) = (1.0, 4.0);
    for (x, difference, sum) in [
        (0.0, 0.0, 0.0),
        (1.0, 7.0 / 34.0, 11.0 / 34.0),
        (2.0, 17.0 / 50.0, 0.5),
        (3.0, 99.0 / 250.0, 27.0 / 50.0),
    ] {
        let ma = [[a, x], [-x, a]];
        let mb = [[b, x], [-x, b]];
        let matrix = std::array::from_fn(|i| {
            let (row, col) = (i / 4, i % 4);
            ma[row / 2][col / 2] * mb[row % 2][col % 2]
        });
        let lu = DenseLu::factor(4, matrix.to_vec());
        let like_sign = |sign| {
            let out = solve_checked(&lu, &matrix, [1.0, 0.0, 0.0, sign]);
            let contrast = a * b * out[0];
            check(
                contrast,
                a * b * (a * b + sign * x * x) / ((a * a + x * x) * (b * b + x * x)),
            );
            (1.0 - contrast) / 2.0
        };
        check(like_sign(1.0), difference);
        let sum_fraction = like_sign(-1.0);
        check(sum_fraction, sum);
        if x < 2.0 {
            assert!(sum_fraction < 0.5);
        } else if x > 2.0 {
            assert!(sum_fraction > 0.5);
        } else {
            check(sum_fraction, 0.5);
        }
    }
}
