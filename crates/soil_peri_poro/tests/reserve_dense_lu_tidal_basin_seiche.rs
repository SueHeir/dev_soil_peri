use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::{FRAC_PI_4, FRAC_PI_6};

type Pair = (f64, f64);
const DIM: usize = 16;
const TOL: f64 = 1e-11;

fn check(actual: Pair, expected: Pair) {
    let error = (actual.0 - expected.0).hypot(actual.1 - expected.1);
    assert!(
        error.is_finite() && error <= TOL,
        "{actual:?} vs {expected:?}: error {error}"
    );
}

fn basin(r: f64, w: f64) -> ([Pair; 5], [Pair; 6]) {
    let mut a = vec![0.0; DIM * DIM];
    let mut rhs = [0.0; DIM];
    rhs[0] = 1.0;
    let mut block = |row: usize, col: usize, re: f64, im: f64| {
        let k = row * DIM + col;
        a[k] = re;
        a[k + 1] = -im;
        a[k + DIM] = im;
        a[k + DIM + 1] = re;
    };

    // Each cell stores Re h, Im h, Re u, Im u.
    for h in (0..DIM).step_by(4) {
        let u = h + 2;
        block(h, h, 1.0, 0.0);
        block(h, u, r, w);
        if h > 0 {
            block(h, h - 4, -1.0, 0.0);
        }
        block(u, u, 1.0, 0.0);
        block(u, h, 0.0, -w);
        if u + 4 < DIM {
            block(u, u + 4, -1.0, 0.0);
        }
    }

    let mut x = [0.0; DIM];
    DenseLu::factor(DIM, a).solve_with_scratch(&rhs, &mut [0.0; DIM], &mut x);
    assert!(x.iter().all(|v| v.is_finite()));

    let mut h = [(0.0, 0.0); 5];
    let mut u = [(0.0, 0.0); 6];
    h[0] = (1.0, 0.0);
    for (i, cell) in x.as_chunks::<4>().0.iter().enumerate() {
        h[i + 1] = (cell[0], cell[1]);
        u[i + 1] = (cell[2], cell[3]);
    }
    for j in 1..=4 {
        let (p, q) = u[j];
        check(
            (h[j - 1].0 - h[j].0, h[j - 1].1 - h[j].1),
            (r * p - w * q, r * q + w * p),
        );
        check((p - u[j + 1].0, q - u[j + 1].1), (-w * h[j].1, w * h[j].0));
    }
    (h, u)
}

#[test]
fn lossless_standing_wave_has_one_elevation_sign_change() {
    for (theta, link) in [(FRAC_PI_6, (1, 2)), (FRAC_PI_4, (2, 3))] {
        let (h, u) = basin(0.0, 2.0 * (theta / 2.0).sin());
        for (j, &elevation) in h.iter().enumerate() {
            let expected = ((4.5 - j as f64) * theta).cos() / (4.5 * theta).cos();
            check(elevation, (expected, 0.0));
        }
        for &(re, _) in &u[1..=4] {
            assert!(re.abs() <= TOL, "real current {re}");
        }
        let mut changes = (1..=4)
            .filter(|&j| h[j - 1].0 * h[j].0 < 0.0)
            .map(|j| (j - 1, j));
        assert_eq!(changes.next(), Some(link));
        assert_eq!(changes.next(), None);
    }
}

fn power(h: Pair, u: Pair) -> f64 {
    h.0 * u.0 + h.1 * u.1
}

#[test]
fn damped_end_response_and_link_power_balance() {
    let r = 0.25;
    // Closed-end response and sea input from backward impedance propagation.
    for (w, end, input) in [
        (
            1.0,
            (0.006151332388206743, 1.2548718071941756),
            1.4887185525145974,
        ),
        (
            0.5,
            (-0.9269315896711454, -0.512922239392369),
            0.8713094116270621,
        ),
    ] {
        let (h, u) = basin(r, w);
        check(h[4], end);
        let incoming = u[1].0;
        assert!(incoming > 0.0);
        let mut loss = 0.0;
        for j in 1..=4 {
            let drop = power(h[j - 1], u[j]) - power(h[j], u[j + 1]);
            let friction = r * power(u[j], u[j]);
            assert!(
                (drop - friction).abs() <= TOL,
                "link {j}: {drop} vs {friction}"
            );
            loss += friction;
        }
        assert!((incoming - loss).abs() <= TOL);
        assert!((incoming - input).abs() <= TOL);
        assert!((loss - input).abs() <= TOL);
    }
}
