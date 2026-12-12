use soil_peri_poro::darcy::{flux_divergence, pressure_rate};

fn single_bond_divergence() -> f64 {
    flux_divergence(3.0, &[(2.0, 5.0, 4.0, 1.0)])
}

#[test]
fn flux_divergence_exactly_balances_biot_dilatation() {
    let div = single_bond_divergence();
    assert_eq!(div, 1.0);
    assert_eq!(pressure_rate(0.25, div, 0.5, 2.0), 0.0);
}

#[test]
fn doubling_storage_halves_pressure_rate_after_dilatation_reversal() {
    let div = single_bond_divergence();
    assert_eq!(pressure_rate(0.25, div, 0.5, -2.0), 8.0);
    assert_eq!(pressure_rate(0.5, div, 0.5, -2.0), 4.0);
}
