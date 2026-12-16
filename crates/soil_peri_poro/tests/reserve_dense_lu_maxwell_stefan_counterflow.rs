use soil_peri_poro::fixed_stress::DenseLu;

fn close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

fn check_mixture<const N: usize>(
    x: [f64; N],
    g: [f64; N],
    diffusivities: &[f64],
    expected_flux: [f64; N],
    expected_dissipation: f64,
) -> [f64; N] {
    assert_eq!(diffusivities.len(), N * (N - 1) / 2);
    let mut matrix = vec![0.0; N * N];
    let mut k = 0;
    for i in 0..N {
        for j in i + 1..N {
            let d = diffusivities[k];
            k += 1;
            matrix[i * N + i] += x[j] / d;
            matrix[i * N + j] -= x[i] / d;
            matrix[j * N + j] += x[i] / d;
            matrix[j * N + i] -= x[j] / d;
        }
    }
    matrix[(N - 1) * N..].fill(1.0);
    let mut rhs = g.map(|v| -v);
    rhs[N - 1] = 0.0;
    let mut flux = [0.0; N];
    DenseLu::factor(N, matrix).solve_with_scratch(&rhs, &mut [0.0; N], &mut flux);

    close(flux.iter().sum(), 0.0);
    let mut balance = [0.0; N];
    let mut work = 0.0;
    let mut friction = 0.0;
    let mut pairs = diffusivities.iter();
    for i in 0..N {
        close(flux[i], expected_flux[i]);
        work -= flux[i] * g[i] / x[i];
        for j in i + 1..N {
            let d = *pairs.next().unwrap();
            let exchange = (x[j] * flux[i] - x[i] * flux[j]) / d;
            balance[i] += exchange;
            balance[j] -= exchange;
            friction += x[i] * x[j] * (flux[i] / x[i] - flux[j] / x[j]).powi(2) / d;
        }
    }
    for i in 0..N {
        close(balance[i], -g[i]);
    }
    close(work, expected_dissipation);
    close(friction, expected_dissipation);
    flux
}

#[test]
fn ternary_counterflow_has_uphill_flux_and_positive_dissipation() {
    let g = [1.0 / 5.0, -2.0, 9.0 / 5.0];
    let flux = check_mixture(
        [1.0 / 3.0; 3],
        g,
        &[1.0, 10.0, 1.0],
        [1.0, 2.0, -3.0],
        138.0 / 5.0,
    );
    assert!(flux[0] * g[0] > 0.0);
}

#[test]
fn proportional_labels_preserve_grouped_counterflow_when_d12_changes() {
    let grouped = check_mixture(
        [0.3, 0.3, 0.4],
        [-1.2, 2.1, -0.9],
        &[2.0, 4.0, 1.0],
        [3.0, -3.0, 0.0],
        33.0,
    );
    let x = [0.1, 0.2, 0.3, 0.4];
    let g = [-0.4, -0.8, 2.1, -0.9];
    let solve = |d12| {
        let flux = check_mixture(
            x,
            g,
            &[d12, 2.0, 4.0, 2.0, 4.0, 1.0],
            [1.0, 2.0, -3.0, 0.0],
            33.0,
        );
        close(flux[0] / x[0], flux[1] / x[1]);
        close(flux[0] + flux[1], grouped[0]);
        close(flux[2], grouped[1]);
        close(flux[3], grouped[2]);
        flux
    };
    let baseline = solve(7.0);
    let changed = solve(1.0 / 8.0);
    for i in 0..4 {
        close(changed[i], baseline[i]);
    }
}
