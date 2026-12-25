use soil_peri_poro::fixed_stress::DenseLu;

const X: f64 = 1.0 / 8.0;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn cascade_impulse_preserves_mass_delay_and_variance() {
    let (k1, k2) = (2.0, 3.0);
    // Columns: S1, O1, S2, O2. Both downstream rows use the current O1.
    let rows = [
        [1.0, -k1 * (1.0 - X), 0.0, 0.0],
        [1.0, 0.5, 0.0, 0.0],
        [0.0, -k2 * X, 1.0, -k2 * (1.0 - X)],
        [0.0, -0.5, 1.0, 0.5],
    ];
    let lu = DenseLu::factor(4, rows.concat());
    let mut state = [0.0; 4];
    let mut scratch = [0.0; 4];
    let mut prev_inflow = 0.0;
    let (mut mass, mut delay, mut variance) = (0.0, 0.0, 0.0);

    for n in 0..160 {
        let inflow = if n == 0 { 1.0 } else { 0.0 };
        let [s1, o1, s2, o2] = state;
        let rhs = [
            k1 * X * inflow,
            s1 + 0.5 * (inflow + prev_inflow - o1),
            0.0,
            s2 + 0.5 * (o1 - o2),
        ];
        lu.solve_with_scratch(&rhs, &mut scratch, &mut state);
        assert!(state.iter().all(|v| v.is_finite()), "step {n}: {state:?}");
        let w = state[3];
        assert!(w >= 0.0, "w[{n}] = {w}");
        let t = f64::from(n);
        mass += w;
        delay += t * w;
        variance += (t - 5.0).powi(2) * w;
        prev_inflow = inflow;
    }

    assert_close(mass, 1.0);
    assert_close(delay, 5.0);
    assert_close(variance, 39.0 / 4.0);
}

#[test]
fn periodic_reaches_match_exact_outflows_and_cycle_inventory() {
    let inflow = [4.0, 3.0, 2.0, 3.0];
    for (k, numerators, denominator) in [
        (2.0, [156.0, 175.0, 162.0, 143.0], 53.0),
        (3.0, [1324.0, 1467.0, 1418.0, 1275.0], 457.0),
    ] {
        let mut rows = [[0.0; 8]; 8];
        let mut rhs = [0.0; 8];
        for n in 0..4 {
            let prev = (n + 3) % 4;
            let s = 2 * n;
            let o = s + 1;
            rows[s][s] = 1.0;
            rows[s][o] = -k * (1.0 - X);
            rhs[s] = k * X * inflow[n];

            rows[o][s] = 1.0;
            rows[o][2 * prev] = -1.0;
            rows[o][o] = 0.5;
            rows[o][2 * prev + 1] = 0.5;
            rhs[o] = 0.5 * (inflow[n] + inflow[prev]);
        }

        let lu = DenseLu::factor(8, rows.concat());
        let mut cycle = [0.0; 8];
        lu.solve_with_scratch(&rhs, &mut [0.0; 8], &mut cycle);
        assert!(cycle.iter().all(|v| v.is_finite()), "K={k}: {cycle:?}");
        let mut total = 0.0;
        for (pair, numerator) in cycle.as_chunks::<2>().0.iter().zip(numerators) {
            assert_close(pair[1], numerator / denominator);
            total += pair[1];
        }
        assert_close(total, 12.0);
    }
}
