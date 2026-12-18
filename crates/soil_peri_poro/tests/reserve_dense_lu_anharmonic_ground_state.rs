use soil_peri_poro::fixed_stress::DenseLu;

// V1 = x^4 + quadratic*x^2, V2 = sextic*x^6. Index k stores the x^(2k) term.
fn expansion(quadratic: f64, sextic: f64) -> ([f64; 5], Vec<Vec<f64>>) {
    let mut e = [0.0; 5];
    let mut p = vec![vec![1.0]];
    for n in 1..=4 {
        let dim = 2 * n + 1;
        let mut a = vec![0.0; dim * dim];
        // Omit the fixed zero constant; the last column multiplies e_n.
        a[dim - 1] = -1.0;
        for k in 1..dim {
            let degree = (2 * k) as f64;
            a[k * dim + k - 1] = degree;
            a[(k - 1) * dim + k - 1] = -0.5 * degree * (degree - 1.0);
        }

        let mut rhs = vec![0.0; dim];
        for j in 1..n {
            for (k, &c) in p[n - j].iter().enumerate() {
                rhs[k] += e[j] * c;
            }
        }
        for (k, &c) in p[n - 1].iter().enumerate() {
            rhs[k + 1] -= quadratic * c;
            rhs[k + 2] -= c;
        }
        if n >= 2 {
            for (k, &c) in p[n - 2].iter().enumerate() {
                rhs[k + 3] -= sextic * c;
            }
        }

        let mut solution = vec![f64::NAN; dim];
        let mut scratch = vec![0.0; dim];
        DenseLu::factor(dim, a).solve_with_scratch(&rhs, &mut scratch, &mut solution);
        assert!(
            solution.iter().all(|v| v.is_finite()),
            "order {n}: {solution:?}"
        );
        e[n] = solution[dim - 1];
        let mut polynomial = vec![0.0; dim];
        polynomial[1..].copy_from_slice(&solution[..dim - 1]);
        p.push(polynomial);
    }
    (e, p)
}

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn quartic_energy_and_second_order_polynomial() {
    // Independent energy oracle: apply x|m> = (sqrt(m)|m-1> + sqrt(m+1)|m+1>)/sqrt(2)
    // four times to form W = x^4. With intermediate normalization c_0 = |0>,
    // <0|c_n> = 0 for n > 0, take e_n = <0|W|c_{n-1}>. For m > 0 project
    // W c_{n-1} - sum_{j=1}^{n-1} e_j c_{n-j} onto |m> and divide by the
    // unperturbed gap -m to obtain <m|c_n>.
    let (e, p) = expansion(0.0, 0.0);
    for (&actual, expected) in
        e[1..]
            .iter()
            .zip([3.0 / 4.0, -21.0 / 8.0, 333.0 / 16.0, -30885.0 / 128.0])
    {
        check(actual, expected);
    }
    check(
        p[2].iter().sum(),
        21.0 / 8.0 + 31.0 / 32.0 + 13.0 / 48.0 + 1.0 / 32.0,
    );
}

#[test]
fn factorized_sextic_ground_state() {
    // H = 1/2 + (-d_x + x + g*x^3)(d_x + x + g*x^3)/2 is bounded below by 1/2.
    // The right factor annihilates exp(-x^2/2 - g*x^4/4), normalizable for g >= 0.
    // It attains the bound, and expanding the second exponential gives P_n.
    let (e, p) = expansion(-1.5, 0.5);
    let mut leading = 1.0;
    for n in 1..=4 {
        check(e[n], 0.0);
        leading *= -0.25 / n as f64;
        for (k, &c) in p[n].iter().enumerate() {
            check(c, if k == 2 * n { leading } else { 0.0 });
        }
    }
}
