use soil_peri_poro::fixed_stress::DenseLu;

const N: usize = 5;
const TOL: f64 = 1e-11;

fn factor() -> DenseLu {
    let mut a = vec![0.0; N * N];
    for i in 0..N {
        a[i * N + i] = if i == 0 || i == N - 1 { 2.0 } else { 3.0 };
        if i > 0 {
            a[i * N + i - 1] = -1.0;
            a[(i - 1) * N + i] = -1.0;
        }
    }
    DenseLu::factor(N, a)
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= TOL, "{actual} vs {expected}");
}

fn step(lu: &DenseLu, mask: u8, z: f64) -> (u8, [f64; N]) {
    let b: [f64; N] =
        std::array::from_fn(|i| (10 - i) as f64 * if mask & (1 << i) != 0 { 0.8 } else { 0.4 });
    let mut t = [f64::NAN; N];
    lu.solve_with_scratch(&b, &mut [0.0; N], &mut t);
    assert!(t.iter().all(|v| v.is_finite()), "mask {mask}: {t:?}");

    let mut next = 0;
    for i in 0..N {
        let left = t[i.saturating_sub(1)];
        let right = t[(i + 1).min(N - 1)];
        close(t[i] + (t[i] - left) + (t[i] - right), b[i]);
        if t[i] > z {
            next |= 1 << i;
        }
    }
    close(t.iter().sum(), b.iter().sum());
    (next, t)
}

#[test]
fn all_fixed_masks_and_minimum_threshold_distance() {
    let lu = factor();
    let mut fixed = Vec::new();
    let mut distance = f64::INFINITY;
    for mask in 0..32 {
        let (next, t) = step(&lu, mask, 4.5);
        if next == mask {
            fixed.push(mask);
        }
        for value in t {
            distance = distance.min((value - 4.5).abs());
        }
    }
    assert_eq!(fixed, [0, 1, 3, 4, 7, 12, 15, 23, 24, 28, 31]);
    close(distance, 7.0 / 550.0);
}

#[test]
fn opposite_threshold_excursions_retain_distinct_states() {
    for (z, path, equator) in [
        (3.7, &[0, 1, 3, 7, 15, 31, 31][..], 188.0 / 25.0),
        (5.3, &[31, 15, 7, 7][..], 2028.0 / 275.0),
    ] {
        let mut mask = path[0];
        for &expected in &path[1..] {
            mask = step(&factor(), mask, z).0;
            assert_eq!(mask, expected, "threshold {z}");
        }
        let (retained, t) = step(&factor(), mask, 4.5);
        assert_eq!(retained, mask, "after threshold {z}");
        close(t[0], equator);
    }
}
