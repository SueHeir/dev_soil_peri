use soil_peri_poro::darcy::{flux_divergence, pressure_rate};
use std::collections::BTreeMap;

fn step(input: &[f64], dt: f64) -> Vec<f64> {
    // Evaluate one new site per end, with a further zero for its outer neighbor.
    let mut padded = vec![0.0; input.len() + 4];
    padded[2..2 + input.len()].copy_from_slice(input);
    padded
        .windows(3)
        .map(|w| {
            let family = [(1.0, w[0], 1.0, 1.0), (1.0, w[2], 1.0, 1.0)];
            let flux = flux_divergence(w[1], &family);
            w[1] + dt * pressure_rate(1.0, flux, 1.0, 0.0)
        })
        .collect()
}

#[test]
fn quarter_step_minors_count_strictly_ordered_walks() {
    let mut a = vec![1.0, 0.0];
    let mut b = vec![0.0, 1.0];
    let mut walks = BTreeMap::from([((0, 2), 1_u32)]);
    for n in 1_i32..=4 {
        a = step(&a, 0.25);
        b = step(&b, 0.25);
        for _ in 0..2 {
            let mut next = BTreeMap::new();
            for ((u, v), count) in walks {
                for left in [u - 1, u + 1] {
                    for right in [v - 1, v + 1] {
                        if left < right {
                            *next.entry((left, right)).or_insert(0) += count;
                        }
                    }
                }
            }
            walks = next;
        }

        for x in -n..=n {
            for y in x + 1..=n + 1 {
                let i = (x + n) as usize;
                let j = (y + n) as usize;
                let det = a[i] * b[j] - a[j] * b[i];
                let count = walks.get(&(2 * x, 2 * y)).copied().unwrap_or(0);
                assert_eq!(
                    16_f64.powi(n) * det,
                    f64::from(count),
                    "n={n}, x={x}, y={y}"
                );
            }
        }
    }
    assert_eq!(walks.values().sum::<u32>(), 24_310);
    assert_eq!(walks[&(0, 2)], 1_764);
}

fn alternations(p: &[f64]) -> usize {
    let mut previous = 0.0;
    let mut changes = 0;
    for &value in p {
        if value != 0.0 {
            if previous * value < 0.0 {
                changes += 1;
            }
            previous = value;
        }
    }
    changes
}

#[test]
fn ternary_strings_gain_alternations_only_at_the_larger_step() {
    let mut increases = [0; 2];
    for mut code in 0..3_i32.pow(7) {
        let input: [f64; 7] = std::array::from_fn(|_| {
            let value = code % 3 - 1;
            code /= 3;
            f64::from(value)
        });
        let before = alternations(&input);
        for (index, dt) in [0.25, 0.375].into_iter().enumerate() {
            let output = step(&input, dt);
            assert_eq!(output.len(), 9);
            if alternations(&output) > before {
                increases[index] += 1;
            }
        }
    }
    assert_eq!(increases, [0, 466]);
    assert_eq!(step(&[1.0, -1.0], 0.375), [0.375, -0.125, 0.125, -0.375]);
}
