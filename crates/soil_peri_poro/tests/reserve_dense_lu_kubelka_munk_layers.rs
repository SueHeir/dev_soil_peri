use soil_peri_poro::fixed_stress::DenseLu;

type Layer = (f64, f64, f64);
const A: Layer = (1.0, 4.0, std::f64::consts::LN_2 / 3.0);
const B: Layer = (0.0, 2.0, 1.0);

fn propagator((k, s, length): Layer) -> [[f64; 2]; 2] {
    let g = (k * (k + 2.0 * s)).sqrt();
    let (c, h) = if g == 0.0 {
        (1.0, length)
    } else {
        ((g * length).cosh(), (g * length).sinh() / g)
    };
    [[c - h * (k + s), h * s], [-h * s, c + h * (k + s)]]
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve(layers: [Layer; 2], expected: [f64; 6]) -> [f64; 6] {
    // Interface order: D0, U0, D1, U1, D2, U2.
    let mut rows = [[0.0; 6]; 6];
    let rhs = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    rows[0][0] = 1.0;
    rows[5][5] = 1.0;
    for (i, layer) in layers.into_iter().enumerate() {
        let prev = 2 * i;
        for (j, [d, u]) in propagator(layer).into_iter().enumerate() {
            let row = &mut rows[1 + prev + j];
            row[prev] = -d;
            row[prev + 1] = -u;
            row[prev + 2 + j] = 1.0;
        }
    }

    let lu = DenseLu::factor(6, rows.into_iter().flatten().collect());
    let mut flux = [0.0; 6];
    lu.solve_with_scratch(&rhs, &mut [0.0; 6], &mut flux);
    for (value, target) in flux.into_iter().zip(expected) {
        check(value, target);
    }
    for (row, b) in rows.iter().zip(rhs) {
        let lhs = row.iter().zip(flux).map(|(a, x)| a * x).sum::<f64>();
        check(lhs - b, 0.0);
    }
    flux
}

#[test]
fn two_absorbing_layers_match_interface_fluxes() {
    solve(
        [A, A],
        [1.0, 10.0 / 21.0, 10.0 / 21.0, 4.0 / 21.0, 4.0 / 21.0, 0.0],
    );
}

#[test]
fn reversing_layers_preserves_transmission_and_b_conserves_net_flux() {
    let ab = solve(
        [A, B],
        [1.0, 6.0 / 11.0, 6.0 / 11.0, 4.0 / 11.0, 2.0 / 11.0, 0.0],
    );
    let ba = solve(
        [B, A],
        [1.0, 8.0 / 11.0, 5.0 / 11.0, 2.0 / 11.0, 2.0 / 11.0, 0.0],
    );
    check(ab[4], ba[4]);
    check(ab[2] - ab[3], ab[4] - ab[5]);
    check(ba[0] - ba[1], ba[2] - ba[3]);
}
