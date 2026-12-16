use soil_peri_poro::fixed_stress::DenseLu;

type Strategy = [f64; 3];
type Game = [Strategy; 3];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve_bordered(b: Game) -> (Strategy, f64) {
    let mut matrix = Vec::with_capacity(16);
    for row in b {
        matrix.extend(row);
        matrix.push(-1.0);
    }
    matrix.extend([1.0, 1.0, 1.0, 0.0]);
    let lu = DenseLu::factor(4, matrix);
    let mut solution = [f64::NAN; 4];
    lu.solve_with_scratch(&[0.0, 0.0, 0.0, 1.0], &mut [0.0; 4], &mut solution);
    let [x, y, z, value] = solution;
    ([x, y, z], value)
}

fn check_game(a: Game, expected_p: Strategy, expected_q: Strategy, value: f64) {
    let (q, v_q) = solve_bordered(a);
    let transpose = std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]));
    let (p, v_p) = solve_bordered(transpose);

    for (strategy, expected) in [(p, expected_p), (q, expected_q)] {
        for (probability, target) in strategy.into_iter().zip(expected) {
            close(probability, target);
            assert!(probability > 0.0);
        }
        close(strategy.iter().sum(), 1.0);
    }
    close(v_p, value);
    close(v_q, value);
    close(v_p, v_q);

    let mut row_payoffs = [0.0; 3];
    let mut column_payoffs = [0.0; 3];
    let mut mixed = 0.0;
    for (i, row) in a.iter().enumerate() {
        for (j, &payoff) in row.iter().enumerate() {
            row_payoffs[i] += payoff * q[j];
            column_payoffs[j] += p[i] * payoff;
            mixed += p[i] * payoff * q[j];
        }
    }
    let best_row = row_payoffs.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let best_column = column_payoffs.into_iter().fold(f64::INFINITY, f64::min);
    close(best_row, best_column);
    for payoff in [best_row, best_column, mixed] {
        close(payoff, value);
        close(payoff, v_p);
        close(payoff, v_q);
    }
}

#[test]
fn asymmetric_game_has_distinct_optimal_strategies() {
    check_game(
        [[3.0, 0.0, 1.0], [1.0, 4.0, 0.0], [0.0, 1.0, 5.0]],
        [16.0, 13.0, 9.0].map(|x| x / 38.0),
        [17.0, 11.0, 10.0].map(|x| x / 38.0),
        61.0 / 38.0,
    );
}

#[test]
fn singular_skew_game_has_equal_strategies_and_zero_value() {
    let strategy = [5.0, 3.0, 2.0].map(|x| x / 10.0);
    check_game(
        [[0.0, -2.0, 3.0], [2.0, 0.0, -5.0], [-3.0, 5.0, 0.0]],
        strategy,
        strategy,
        0.0,
    );
}
