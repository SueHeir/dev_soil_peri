use soil_peri_poro::fixed_stress::DenseLu;

type State = [f64; 9];
const UPPER: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "actual {actual}, expected {expected}"
    );
}

fn dark(a: f64, b: f64) -> State {
    let norm_sq = a * a + b * b;
    [
        b * b / norm_sq,
        a * a / norm_sq,
        0.0,
        -a * b / norm_sq,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
}

fn liouvillian(a: f64, b: f64, d: f64, x: State) -> State {
    let h = [[0.0, 0.0, a], [0.0, 0.0, b], [a, b, d]];
    let mut rho = [[(0.0, 0.0); 3]; 3];
    for i in 0..3 {
        rho[i][i].0 = x[i];
    }
    for (n, (i, j)) in UPPER.into_iter().enumerate() {
        let (re, im) = (x[3 + 2 * n], x[4 + 2 * n]);
        rho[i][j] = (re, im);
        rho[j][i] = (re, -im);
    }

    let entry = |i: usize, j: usize| {
        let loss = [0.0, 0.0, 2.0];
        let rate = loss[i] + loss[j];
        let mut re = -rate * rho[i][j].0;
        let mut im = -rate * rho[i][j].1;
        for k in 0..3 {
            re += h[i][k] * rho[k][j].1 - rho[i][k].1 * h[k][j];
            im -= h[i][k] * rho[k][j].0 - rho[i][k].0 * h[k][j];
        }
        (re, im)
    };
    let mut out = [0.0; 9];
    out[0] = entry(0, 0).0 + x[2];
    out[1] = entry(1, 1).0 + 3.0 * x[2];
    out[2] = entry(2, 2).0;
    for (n, (i, j)) in UPPER.into_iter().enumerate() {
        (out[3 + 2 * n], out[4 + 2 * n]) = entry(i, j);
    }
    out
}

fn solve(a: f64, b: f64, d: f64, source: State, trace: f64) -> State {
    let mut matrix = vec![0.0; 81];
    for col in 0..9 {
        let mut basis = [0.0; 9];
        basis[col] = 1.0;
        let mut column = liouvillian(a, b, d, basis);
        column[2] = basis[..3].iter().sum();
        for row in 0..9 {
            matrix[9 * row + col] = column[row];
        }
    }
    let mut rhs = source;
    rhs[2] = trace;
    let mut x = [0.0; 9];
    DenseLu::factor(9, matrix).solve_with_scratch(&rhs, &mut [0.0; 9], &mut x);
    assert!(x.iter().all(|v| v.is_finite()));
    close(x[..3].iter().sum(), trace);
    for (actual, expected) in liouvillian(a, b, d, x).into_iter().zip(source) {
        close(actual, expected);
    }
    x
}

#[test]
fn stationary_state_is_the_pure_dark_projector() {
    for (a, b, d) in [(1.0, 2.0, 3.0), (2.0, -1.0, -2.0)] {
        let rho = solve(a, b, d, [0.0; 9], 1.0);
        for (actual, expected) in rho.into_iter().zip(dark(a, b)) {
            close(actual, expected);
        }
        let purity = rho[..3].iter().map(|v| v * v).sum::<f64>()
            + 2.0 * rho[3..].iter().map(|v| v * v).sum::<f64>();
        close(purity, 1.0);
        close(4.0 * rho[2], 0.0);
    }
}

#[test]
fn integrated_emission_matches_geometric_dark_capture() {
    for (a, b, photons) in [(1.0, 2.0, 20.0 / 7.0), (2.0, 1.0, 20.0 / 13.0)] {
        let mut source = dark(a, b);
        source[2] -= 1.0;
        let x = solve(a, b, 0.0, source, 0.0);
        let capture = (b * b + 3.0 * a * a) / (4.0 * (a * a + b * b));
        close(1.0 / capture, photons);
        close(4.0 * x[2], photons);
    }
}
