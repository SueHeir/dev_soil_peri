use soil_peri_corr::Orthotropic;
use std::f64::consts::PI;

type Matrix = [[f64; 2]; 2];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn layers(omega: f64) -> [Matrix; 2] {
    let material = Orthotropic::from_engineering(20.0, 24.0, 28.0, 0.0, 0.0, 0.0, 5.0, 1.0, 9.0)
        .expect("valid orthotropic material");
    let strain = [[0.0, 0.0, 0.5], [0.0; 3], [0.5, 0.0, 0.0]];
    let ex = [1.0, 0.0, 0.0];
    let ey = [0.0, 1.0, 0.0];
    [(ex, ey, 1.0, 1.0), (ey, [-1.0, 0.0, 0.0], 3.0, 9.0)].map(|(d1, d2, thickness, expected_g)| {
        let stress = material
            .pk2_from_strain(&strain, d1, d2)
            .expect("valid layer frame");
        for (i, row) in stress.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                close(
                    value,
                    match (i, j) {
                        (0, 2) | (2, 0) => expected_g,
                        _ => 0.0,
                    },
                );
            }
        }
        let z = stress[0][2].sqrt();
        let (s, c) = (omega * thickness / z).sin_cos();
        [[c, s / z], [-z * s, c]]
    })
}

fn product(left: Matrix, [[a, b], [c, d]]: Matrix) -> Matrix {
    left.map(|[x, y]| [x * a + y * c, x * b + y * d])
}

#[test]
fn bloch_half_trace_resolves_both_stop_band_edges() {
    for (omega, expected) in [
        (PI / 6.0, 1.0 / 3.0),
        (PI / 3.0, -1.0),
        (PI / 2.0, -5.0 / 3.0),
        (2.0 * PI / 3.0, -1.0),
    ] {
        let [layer_a, layer_b] = layers(omega);
        let [[a, b], [c, d]] = product(layer_b, layer_a);
        close(a * d - b * c, 1.0);
        close((a + d) / 2.0, expected);
    }
}

#[test]
fn three_periods_reverse_reflection_and_conserve_flux() {
    let [layer_a, layer_b] = layers(PI / 2.0);
    for (period, expected_r) in [
        ([layer_a, layer_b], 364.0 / 365.0),
        ([layer_b, layer_a], -364.0 / 365.0),
    ] {
        let mut stack = [[1.0, 0.0], [0.0, 1.0]];
        for _ in 0..3 {
            for layer in period {
                stack = product(layer, stack);
            }
        }
        let [[a, b], [c, d]] = stack;
        // Eliminate t using the outgoing lead condition traction/omega = i*u.
        let (nr, ni) = (b + c, d - a);
        let (dr, di) = (b - c, a + d);
        let norm = dr * dr + di * di;
        assert!(norm.is_finite() && norm > 0.0);
        let (rr, ri) = ((nr * dr + ni * di) / norm, (ni * dr - nr * di) / norm);
        let (tr, ti) = (a * (1.0 + rr) + b * ri, a * ri + b * (1.0 - rr));
        close(rr, expected_r);
        close(ri, 0.0);
        close(tr, -27.0 / 365.0);
        close(ti, 0.0);
        close(rr * rr + ri * ri + tr * tr + ti * ti, 1.0);
    }
}
