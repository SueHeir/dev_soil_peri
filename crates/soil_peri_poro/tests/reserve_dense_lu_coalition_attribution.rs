use soil_peri_poro::fixed_stress::DenseLu;

const N: usize = 5;
const DIM: usize = N + 1;
const ALL: usize = (1 << N) - 1;

fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "got {actual}, expected {expected}, error {error}"
    );
}

fn check_attribution(value: impl Fn(usize) -> f64, expected: [f64; N]) {
    let baseline = value(0);
    let total = value(ALL) - baseline;
    let mut matrix = vec![0.0; DIM * DIM];
    let mut rhs = [0.0; DIM];
    let choose = [1, 5, 10, 10, 5, 1];

    for mask in 1..ALL {
        let k = mask.count_ones() as usize;
        let weight = 4.0 / (choose[k] * k * (N - k)) as f64;
        let response = value(mask) - baseline;
        let row: [f64; N] = std::array::from_fn(|i| ((mask >> i) & 1) as f64);
        for (i, &xi) in row.iter().enumerate() {
            rhs[i] += weight * xi * response;
            for (j, &xj) in row.iter().enumerate() {
                matrix[i * DIM + j] += weight * xi * xj;
            }
        }
    }
    for i in 0..N {
        matrix[i * DIM + N] = 1.0;
        matrix[N * DIM + i] = 1.0;
    }
    rhs[N] = total;

    let mut solution = [0.0; DIM];
    DenseLu::factor(DIM, matrix).solve_with_scratch(&rhs, &mut [0.0; DIM], &mut solution);
    let phi = &solution[..N];
    assert_close(phi.iter().sum(), total);
    for (&actual, target) in phi.iter().zip(expected) {
        assert_close(actual, target);
    }
}

#[test]
fn voting_matches_pivotal_permutations() {
    const VOTES: [u32; N] = [5, 4, 3, 2, 1];
    const QUOTA: u32 = 9;

    fn enumerate(order: &mut [usize; N], start: usize, counts: &mut [u32; N]) {
        if start == N {
            let mut sum = 0;
            for &player in order.iter() {
                sum += VOTES[player];
                if sum >= QUOTA {
                    counts[player] += 1;
                    return;
                }
            }
            panic!("no pivotal player");
        }
        for i in start..N {
            order.swap(start, i);
            enumerate(order, start + 1, counts);
            order.swap(start, i);
        }
    }

    let mut counts = [0; N];
    enumerate(&mut [0, 1, 2, 3, 4], 0, &mut counts);
    assert_eq!(counts.iter().sum::<u32>(), 120);
    assert_eq!(counts, [44, 34, 24, 14, 4]);

    let value = |mask: usize| {
        let votes: u32 = VOTES
            .iter()
            .enumerate()
            .filter(|&(i, _)| mask & (1 << i) != 0)
            .map(|(_, &votes)| votes)
            .sum();
        f64::from(votes >= QUOTA)
    };
    check_attribution(value, counts.map(|count| f64::from(count) / 120.0));
}

#[test]
fn indicator_products_match_equal_interaction_shares() {
    let value = |mask: usize| {
        let u = |group: usize| f64::from(mask & group == group);
        7.0 + 6.0 * u(0b00111) - 4.0 * u(0b01010) + 5.0 * u(ALL)
    };

    let mut shares = [0.0; N];
    for (amount, players) in [
        (6.0, &[0, 1, 2][..]),
        (-4.0, &[1, 3]),
        (5.0, &[0, 1, 2, 3, 4]),
    ] {
        for &player in players {
            shares[player] += amount / players.len() as f64;
        }
    }
    assert_eq!(shares, [3.0, 1.0, 3.0, -1.0, 1.0]);
    check_attribution(value, shares);
}
