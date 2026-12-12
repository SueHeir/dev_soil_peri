use soil_peri_poro::darcy::fluid_flux;

const BOND: (f64, f64, [f64; 3], f64, f64) = (2.0, 7.0, [3.0, 4.0, 0.0], 5.0, 2.0);

#[test]
fn reversing_bond_and_pressure_difference_preserves_oblique_flux() {
    let reversed = (2.0, -3.0, [-3.0, -4.0, 0.0], 5.0, 2.0);
    assert_eq!(fluid_flux(2.0, &[BOND]), [-6.0, -8.0, 0.0]);
    assert_eq!(fluid_flux(2.0, &[reversed]), [-6.0, -8.0, 0.0]);
}

#[test]
fn zero_length_high_pressure_bond_leaves_flux_unchanged() {
    let coincident = (2.0, 1.0e12, [0.0; 3], 0.0, 2.0);
    assert_eq!(fluid_flux(2.0, &[BOND, coincident]), [-6.0, -8.0, 0.0]);
}
