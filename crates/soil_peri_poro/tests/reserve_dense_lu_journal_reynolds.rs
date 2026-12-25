use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::{PI, TAU};

const N: usize = 65;
const TOL: f64 = 1e-12;

fn collocate(e: f64, forcing: impl Fn(f64, f64) -> f64) -> [f64; N] {
    let mut matrix = vec![0.0; N * N];
    let mut rhs = [0.0; N];
    for (j, row) in matrix.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        let t = TAU * j as f64 / N as f64;
        let h = 1.0 + e * t.cos();
        rhs[j] = forcing(t, h);
        for k in 1..=32 {
            let (sin, cos) = (k as f64 * t).sin_cos();
            let scale = h.powi(3) * k as f64;
            row[2 * k - 2] = -scale * sin;
            row[2 * k - 1] = scale * cos;
        }
        row[N - 1] = 1.0;
    }

    let mut x = [0.0; N];
    DenseLu::factor(N, matrix.clone()).solve_with_scratch(&rhs, &mut [0.0; N], &mut x);
    assert!(
        x.iter().all(|v| v.is_finite()),
        "nonfinite solution at e={e}"
    );
    for (j, row) in matrix.as_chunks::<N>().0.iter().enumerate() {
        let residual = row.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>() - rhs[j];
        assert!(residual.abs() <= TOL, "e={e}, row={j}, residual={residual}");
    }
    x
}

fn check(e: f64, quantity: &str, actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "e={e}, {quantity}: got {actual}, expected {expected}"
    );
}

#[test]
fn full_film_sliding() {
    for e in [0.3, 0.5] {
        let x = collocate(e, |_, h| h);
        let d = (1.0 - e * e).sqrt();
        check(e, "C", x[N - 1], 2.0 * d * d / (2.0 + e * e));
        check(
            e,
            "sine load",
            PI * x[1],
            2.0 * PI * e / (d * (2.0 + e * e)),
        );
        check(e, "cosine load", PI * x[0], 0.0);
    }
}

#[test]
fn full_film_squeeze() {
    for e in [0.3, 0.5] {
        let x = collocate(e, |t, _| t.sin());
        let d = (1.0 - e * e).sqrt();
        check(e, "C", x[N - 1], 0.0);
        check(e, "sine load", PI * x[1], 0.0);
        check(e, "cosine load", PI * x[0], -PI / d.powi(3));
    }
}
