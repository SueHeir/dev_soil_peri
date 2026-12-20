use soil_peri_poro::darcy::{flux_divergence, pressure_rate};

const PI: [f64; 3] = [4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0];

fn step(p: [f64; 3]) -> [f64; 3] {
    let g01 = 52.0 / 245.0;
    let g02 = 256.0 / 1225.0;
    let g12 = 4.0 / 735.0;
    let neighbors = [
        [(1, g01), (2, g02)],
        [(0, g01), (2, g12)],
        [(0, g02), (1, g12)],
    ];
    std::array::from_fn(|i| {
        let family = neighbors[i].map(|(j, g)| (g, p[j], 1.0, 1.0));
        let div = flux_divergence(p[i], &family);
        p[i] + 0.25 * pressure_rate(PI[i], div, 1.0, 0.0)
    })
}

#[track_caller]
fn check(n: i32, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "step {n}: got {actual}, expected {expected}"
    );
}

fn trajectory(initial: [f64; 3]) -> impl Iterator<Item = [f64; 3]> {
    let mut p = std::array::from_fn(|i| initial[i] / PI[i]);
    (0..=11).map(move |n| {
        if n > 0 {
            p = step(p);
        }
        let a = std::array::from_fn(|i| PI[i] * p[i]);
        assert!(
            a.iter().all(|&x| x.is_finite() && x >= 0.0),
            "step {n}: {a:?}"
        );
        check(n, a.iter().sum(), 1.0);
        a
    })
}

fn chi_square(a: [f64; 3]) -> f64 {
    a.into_iter()
        .zip(PI)
        .map(|(x, pi)| (x - pi).powi(2) / pi)
        .sum()
}

#[test]
fn strong_mpemba_crossing_at_step_nine() {
    let hot = trajectory([16.0, 12.0, 9.0].map(|x| x / 37.0)).map(chi_square);
    let warm = trajectory([9.0, 6.0, 4.0].map(|x| x / 19.0)).map(chi_square);
    let slow = 7.0 / 108300.0;
    for (n, (h, w)) in (0..=11).zip(hot.zip(warm)) {
        let fast = 0.25_f64.powi(n);
        check(n, h, (150.0 / 1369.0) * fast);
        check(
            n,
            w,
            (75.0 / 1444.0 - slow) * fast + slow * (9.0_f64 / 16.0).powi(n),
        );
        assert!(
            if n <= 8 { h > w } else { h < w },
            "step {n}: hot {h}, warm {w}"
        );
    }
}

#[test]
fn kovacs_energy_minimum_at_step_two() {
    let initial = [17.0, 6.0, 5.0].map(|x| x / 28.0);
    assert!(initial[0] > PI[0]);
    let mut previous = 0.0;
    for (n, a) in (0..=11).zip(trajectory(initial)) {
        let offset = a[1] + 2.0 * a[2] - 4.0 / 7.0;
        check(
            n,
            offset,
            -(31.0 / 2100.0) * (0.75_f64.powi(n) - 0.5_f64.powi(n)),
        );
        if n == 2 {
            check(n, offset, -31.0 / 6720.0);
        }
        if n > 0 {
            assert!(
                if n <= 2 {
                    offset < previous
                } else {
                    offset > previous
                },
                "step {n}: {previous} -> {offset}"
            );
        }
        previous = offset;
    }
}
