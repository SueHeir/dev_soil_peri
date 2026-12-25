use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::PI;

const N: usize = 11;
const B: f64 = 8.0;
const A0: f64 = 2.0 * PI;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected:e}, got {actual:e}"
    );
}

fn collocate(chord: impl Fn(f64) -> f64, incidence: impl Fn(f64) -> f64) -> [f64; N] {
    let mut matrix = Vec::with_capacity(N * N);
    let mut rhs = [0.0; N];
    for (j, value) in (1..=N).zip(&mut rhs) {
        let theta = j as f64 * PI / 12.0;
        *value = incidence(theta);
        let scale = 4.0 * B / (A0 * chord(theta));
        for n in 1..=N {
            let n = n as f64;
            matrix.push((n * theta).sin() * (scale + n / theta.sin()));
        }
    }

    let lu = DenseLu::factor(N, matrix.clone());
    let mut modes = [f64::NAN; N];
    let mut scratch = [f64::NAN; N];
    lu.solve_with_scratch(&rhs, &mut scratch, &mut modes);
    assert!(modes.iter().all(|a| a.is_finite()));
    for (row, value) in matrix.as_chunks::<N>().0.iter().zip(rhs) {
        check(row.iter().zip(&modes).map(|(m, a)| m * a).sum(), value);
    }
    modes
}

fn downwash(modes: &[f64; N], theta: f64) -> f64 {
    (1..=N)
        .zip(modes)
        .map(|(n, a)| {
            let n = n as f64;
            n * a * (n * theta).sin() / theta.sin()
        })
        .sum()
}

fn off_grid() -> impl Iterator<Item = f64> {
    (0..12).map(|j| (j as f64 + 0.5) * PI / 12.0)
}

#[test]
fn elliptical_chord_has_only_first_mode_and_uniform_downwash() {
    let modes = collocate(|theta| 2.0 * theta.sin(), |_| 0.08);
    let first = 0.08 / (1.0 + 16.0 / A0);
    check(modes[0], first);
    for &a in &modes[1..] {
        check(a, 0.0);
    }
    for theta in off_grid() {
        check(downwash(&modes, theta), first);
    }
}

#[test]
fn rectangular_chord_bell_load_reverses_downwash_at_quarter_angles() {
    let q = 0.02;
    let modes = collocate(
        |_| 2.0,
        |theta| {
            q * ((16.0 / A0) * (4.0 / 3.0) * theta.sin().powi(3) + 2.0 - 4.0 * theta.cos().powi(2))
        },
    );

    for theta in off_grid() {
        let circulation = (1..=N)
            .zip(&modes)
            .map(|(n, a)| a * (n as f64 * theta).sin())
            .sum();
        check(circulation, (4.0 * q / 3.0) * theta.sin().powi(3));
        check(
            downwash(&modes, theta),
            q * (2.0 - 4.0 * theta.cos().powi(2)),
        );
    }
    for (root, direction) in [(PI / 4.0, 1.0), (3.0 * PI / 4.0, -1.0)] {
        check(downwash(&modes, root), 0.0);
        assert!(direction * downwash(&modes, root - PI / 24.0) < 0.0);
        assert!(direction * downwash(&modes, root + PI / 24.0) > 0.0);
    }
    let drag = (1..=N).zip(&modes).map(|(n, a)| n as f64 * a * a).sum();
    check(drag, 4.0 * q * q / 3.0);
}
