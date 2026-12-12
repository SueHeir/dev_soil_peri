use soil_peri_poro::darcy::flux_divergence;

const V: [f64; 3] = [2.0, 3.0, 5.0];
const P: [f64; 3] = [1.0, 7.0, 3.0];
const C01: f64 = 3.0;
const C12: f64 = 1.5;
const R01: f64 = 2.0;
const R12: f64 = 4.0;

fn rates(p: [f64; 3]) -> [f64; 3] {
    [
        flux_divergence(p[0], &[(C01, p[1], R01, V[1])]),
        flux_divergence(p[1], &[(C01, p[0], R01, V[0]), (C12, p[2], R12, V[2])]),
        flux_divergence(p[2], &[(C12, p[1], R12, V[1])]),
    ]
}

#[test]
fn volume_weighted_pressure_work_equals_negative_edge_dissipation() {
    let div = rates(P);
    let work: f64 = (0..3).map(|i| V[i] * P[i] * div[i]).sum();
    let left = C01 * V[0] * V[1] * (P[0] - P[1]).powi(2) / R01;
    let right = C12 * V[1] * V[2] * (P[1] - P[2]).powi(2) / R12;
    assert_eq!(work, -(left + right));
}

#[test]
fn middle_rate_matches_hand_sum_and_all_rates_ignore_pressure_offset() {
    let div = rates(P);
    let middle = 3.0 * (-6.0) * 2.0 / 2.0 + 1.5 * (-4.0) * 5.0 / 4.0;
    assert_eq!(div[1], middle);
    assert_eq!(rates(P.map(|p| p + 32.0)), div);
}
