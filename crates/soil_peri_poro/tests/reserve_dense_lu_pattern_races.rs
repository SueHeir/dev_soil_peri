use soil_peri_poro::fixed_stress::DenseLu;

fn prefix_chain<const N: usize>(states: [&str; N], targets: &[&str]) -> (DenseLu, [f64; N]) {
    let mut matrix = vec![0.0; N * N];
    let mut first_target = [0.0; N];
    for (i, state) in states.iter().enumerate() {
        matrix[i * N + i] = 1.0;
        for toss in ['H', 'T'] {
            let next = format!("{state}{toss}");
            if let Some(k) = targets.iter().position(|&target| next.ends_with(target)) {
                if k == 0 {
                    first_target[i] += 0.5;
                }
                continue;
            }
            let (j, _) = states
                .iter()
                .enumerate()
                .filter(|&(_, &prefix)| next.ends_with(prefix))
                .max_by_key(|(_, prefix)| prefix.len())
                .expect("the empty prefix always matches");
            matrix[i * N + j] -= 0.5;
        }
    }
    // Move the empty-state equation last, leaving a zero leading pivot.
    matrix.rotate_left(N);
    (DenseLu::factor(N, matrix), first_target)
}

fn check<const N: usize>(actual: [f64; N], expected: [f64; N]) {
    for (i, (x, want)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            x.is_finite() && (x - want).abs() <= 1e-11,
            "component {i}: got {x}, expected {want}"
        );
    }
}

#[test]
fn hht_before_thh_probability_and_duration() {
    let (lu, mut win) = prefix_chain(["", "H", "HH", "T", "TH"], &["HHT", "THH"]);
    let mut scratch = [0.0; 5];
    let mut x = [0.0; 5];

    // HH wins on the next T; from T or TH only THH can win.
    // H needs another H to win, and empty needs two initial heads.
    win.rotate_left(1);
    lu.solve_with_scratch(&win, &mut scratch, &mut x);
    check(x, [0.25, 0.5, 1.0, 0.0, 0.0]);

    // Each mean is one plus the average remaining time (zero at absorption).
    // HH waits 2; T = 2 + TH and TH = 1 + T/2 give 6 and 4.
    // H averages HH and T after one toss; empty averages H and T.
    let mut ones = [1.0; 5];
    ones.rotate_left(1);
    lu.solve_with_scratch(&ones, &mut scratch, &mut x);
    check(x, [6.5, 5.0, 2.0, 6.0, 4.0]);
}

#[test]
fn hth_waiting_time_moments() {
    let (lu, _) = prefix_chain(["", "H", "HT"], &["HTH"]);
    let mut scratch = [0.0; 3];
    let mut x = [0.0; 3];

    // Conditioning on the first toss gives E = 2 + H, H = 2 + HT,
    // HT = 1 + E/2, where E denotes the empty-start mean.
    let mut ones = [1.0; 3];
    ones.rotate_left(1);
    lu.solve_with_scratch(&ones, &mut scratch, &mut x);
    check(x, [10.0, 8.0, 6.0]);

    // Squaring one plus the remaining time gives (I-Q)s = 1 + 2Qm = 2m-1.
    // Thus s_E = 38 + s_H, s_H = 30 + s_HT, s_HT = 11 + s_E/2.
    let mut rhs = x.map(|mean| 2.0 * mean - 1.0);
    let empty_mean = x[0];
    rhs.rotate_left(1);
    lu.solve_with_scratch(&rhs, &mut scratch, &mut x);
    check(x, [158.0, 120.0, 90.0]);
    check([x[0] - empty_mean * empty_mean], [58.0]);
}
