use soil_peri_poro::fixed_stress::DenseLu;

const LINES: [(usize, usize); 5] = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)];
const FREE: [usize; 3] = [0, 1, 3];

fn reachable_from_source(active: &[usize]) -> [bool; 4] {
    let mut seen = [true, false, false, false];
    let mut stack = vec![0];
    while let Some(node) = stack.pop() {
        for &i in active {
            let (u, v) = LINES[i];
            let next = if node == u {
                v
            } else if node == v {
                u
            } else {
                continue;
            };
            if !seen[next] {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    seen
}

fn factor(active: &[usize]) -> DenseLu {
    assert_eq!(reachable_from_source(active), [true; 4]);
    let mut lap = [[0.0; 4]; 4];
    for &i in active {
        let (u, v) = LINES[i];
        lap[u][u] += 1.0;
        lap[v][v] += 1.0;
        lap[u][v] -= 1.0;
        lap[v][u] -= 1.0;
    }
    let reduced = FREE.map(|u| FREE.map(|v| lap[u][v]));
    DenseLu::factor(3, reduced.into_iter().flatten().collect())
}

fn flows(lu: &DenseLu, (source, sink): (usize, usize)) -> [f64; 5] {
    let mut injections = [0.0; 4];
    injections[source] = 1.0;
    injections[sink] = -1.0;
    let rhs = FREE.map(|u| injections[u]);
    let mut x = [f64::NAN; 3];
    lu.solve_with_scratch(&rhs, &mut [0.0; 3], &mut x);
    assert!(x.iter().all(|a| a.is_finite()));
    let angle = [x[0], x[1], 0.0, x[2]];
    LINES.map(|(u, v)| angle[u] - angle[v])
}

fn check(i: usize, actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-12,
        "line {:?}: got {actual}, expected {expected}",
        LINES[i]
    );
}

#[test]
fn single_outages_match_intact_transfer_predictions() {
    let intact = factor(&[0, 1, 2, 3, 4]);
    let base = flows(&intact, (0, 2));
    for (i, expected) in [0.25, 0.25, -0.25, -0.25, 0.5].into_iter().enumerate() {
        check(i, base[i], expected);
    }
    for (k, line) in LINES.into_iter().enumerate() {
        let h = flows(&intact, line);
        let denominator = 1.0 - h[k];
        assert!(
            denominator.is_finite() && denominator.abs() > 0.0,
            "outage {line:?}"
        );
        let survivors: Vec<_> = (0..LINES.len()).filter(|&i| i != k).collect();
        let after = flows(&factor(&survivors), (0, 2));
        for i in survivors {
            check(i, after[i], base[i] + h[i] * base[k] / denominator);
        }
    }
}

#[test]
fn diagonal_loss_disconnects_source_and_sink_in_two_overload_rounds() {
    let limits = [0.4, 0.7, 0.75, 0.8, 0.6];
    let mut active = vec![0, 1, 2, 3];
    for (expected, trips) in [
        (&[0.5, 0.5, -0.5, -0.5][..], &[0][..]),
        (&[0.0, -1.0, -1.0][..], &[2, 3][..]),
    ] {
        let current = flows(&factor(&active), (0, 2));
        assert_eq!(active.len(), expected.len());
        for (&i, &value) in active.iter().zip(expected) {
            check(i, current[i], value);
        }
        let overloaded: Vec<_> = active
            .iter()
            .copied()
            .filter(|&i| current[i].abs() > limits[i])
            .collect();
        assert_eq!(overloaded, trips);
        active.retain(|i| !overloaded.contains(i));
    }
    assert_eq!(active, [1]);
    assert!(!reachable_from_source(&active)[2]);
}
