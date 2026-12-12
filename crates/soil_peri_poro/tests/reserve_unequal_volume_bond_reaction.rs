use soil_peri_poro::effective_stress::pair_force_density;

#[test]
fn unequal_volumes_give_equal_and_opposite_weighted_forces() {
    let (vol_i, vol_j) = (2.0, 5.0);
    let on_i = pair_force_density(-3.0, 1.0, [0.0, 3.0, 4.0], vol_j);
    let on_j = pair_force_density(1.0, -3.0, [0.0, -3.0, -4.0], vol_i);

    assert_eq!(on_i, [0.0, -6.0, -8.0]);
    for (axis, expected) in [0.0, 2.4, 3.2].into_iter().enumerate() {
        assert!(
            (on_j[axis] - expected).abs() < 1e-15,
            "reverse density: {on_j:?}"
        );
        let net = vol_i * on_i[axis] + vol_j * on_j[axis];
        assert!(net.abs() < 2e-15, "net force on axis {axis}: {net}");
    }
}

#[test]
fn stretching_the_bond_at_fixed_states_preserves_force_density() {
    let original = pair_force_density(-3.0, 1.0, [0.0, 3.0, 4.0], 5.0);
    let stretched = pair_force_density(-3.0, 1.0, [0.0, 6.0, 8.0], 5.0);

    assert_eq!(stretched, [0.0, -6.0, -8.0]);
    assert_eq!(stretched, original);
}
