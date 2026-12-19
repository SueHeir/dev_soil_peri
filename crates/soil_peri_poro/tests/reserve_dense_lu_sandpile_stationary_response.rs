use soil_peri_poro::fixed_stress::DenseLu;
use std::collections::BTreeSet;

const N: usize = 5;
const SINK: usize = 5;
const NEIGHBORS: [&[usize]; N] = [
    &[1, 3, 2, SINK],
    &[0, 2, 4],
    &[1, 3, 0, SINK],
    &[2, 0, 4],
    &[3, 1, SINK],
];
const DEGREE: [usize; N] = [4, 3, 4, 3, 3];
type State = [usize; N];

fn reduced_lu() -> DenseLu {
    let mut matrix = vec![0.0; N * N];
    for (i, row) in NEIGHBORS.iter().enumerate() {
        matrix[i * N + i] = row.len() as f64;
        for &j in *row {
            if j != SINK {
                matrix[i * N + j] -= 1.0;
            }
        }
    }
    DenseLu::factor(N, matrix)
}

fn response(lu: &DenseLu, source: usize) -> [f64; N] {
    let mut rhs = [0.0; N];
    rhs[source] = 1.0;
    let mut x = [f64::NAN; N];
    lu.solve_with_scratch(&rhs, &mut [0.0; N], &mut x);
    assert!(x.iter().all(|v| v.is_finite()), "source {source}: {x:?}");
    x
}

fn fully_removable(state: &State) -> bool {
    let mut remaining = [true; N];
    for _ in 0..N {
        let Some(i) = (0..N).find(|&i| {
            remaining[i]
                && state[i]
                    >= NEIGHBORS[i]
                        .iter()
                        .filter(|&&j| j != SINK && remaining[j])
                        .count()
        }) else {
            return false;
        };
        remaining[i] = false;
    }
    true
}

fn add_and_stabilize(state: &mut State, source: usize) -> [usize; N] {
    state[source] += 1;
    let mut firings = [0; N];
    for _ in 0..128 {
        let Some(i) = (0..N).find(|&i| state[i] >= DEGREE[i]) else {
            return firings;
        };
        state[i] -= DEGREE[i];
        firings[i] += 1;
        for &j in NEIGHBORS[i] {
            if j != SINK {
                state[j] += 1;
            }
        }
    }
    panic!("stabilization exceeded firing bound for source {source}: {state:?}");
}

#[test]
fn recurrent_permutations_have_dense_lu_mean_firings() {
    let stable_count = DEGREE.iter().product::<usize>();
    let recurrent: BTreeSet<State> = (0..stable_count)
        .map(|mut code| {
            DEGREE.map(|d| {
                let height = code % d;
                code /= d;
                height
            })
        })
        .filter(fully_removable)
        .collect();
    assert_eq!(recurrent.len(), 135);

    let lu = reduced_lu();
    for source in 0..N {
        let x = response(&lu, source);
        let mut outputs = BTreeSet::new();
        let mut totals = [0; N];
        for mut state in recurrent.iter().copied() {
            let counts = add_and_stabilize(&mut state, source);
            assert!(
                outputs.insert(state),
                "duplicate {state:?} for source {source}"
            );
            for i in 0..N {
                totals[i] += counts[i];
            }
        }
        assert_eq!(outputs, recurrent, "source {source}");
        for i in 0..N {
            let mean = totals[i] as f64 / recurrent.len() as f64;
            assert!(
                (mean - x[i]).abs() <= 1e-12,
                "source {source}, site {i}: mean {mean}, LU {}",
                x[i]
            );
        }
    }
}

#[test]
fn first_returns_match_smallest_integral_response_multiples() {
    let lu = reduced_lu();
    let start = DEGREE.map(|d| d - 1);
    for (source, expected) in [45, 3, 45, 3, 9].into_iter().enumerate() {
        let mut state = start;
        let first_return = (1..=135).find(|_| {
            add_and_stabilize(&mut state, source);
            state == start
        });
        assert_eq!(first_return, Some(expected), "source {source}");

        let x = response(&lu, source);
        let multiple = (1..=135).find(|&q| {
            x.iter().all(|&v| {
                let scaled = q as f64 * v;
                scaled.is_finite() && (scaled - scaled.round()).abs() <= 1e-11
            })
        });
        assert_eq!(multiple, first_return, "source {source}");
    }
}
