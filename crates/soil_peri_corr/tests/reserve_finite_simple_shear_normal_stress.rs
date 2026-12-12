use soil_peri_corr::NeoHookean;

fn simple_shear(g: f64) -> [[f64; 3]; 3] {
    [[1.0, g, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn energy_and_first_normal_stress_difference_are_even() {
    let material = NeoHookean::from_youngs(30.0, 0.25);
    for g in [-0.75, 0.75] {
        let f = simple_shear(g);
        let energy = material
            .energy(&f)
            .expect("simple shear has unit determinant");
        let sigma = material.cauchy(&f).expect("simple shear is invertible");

        assert_eq!(energy, 6.0 * g * g, "energy at g={g}");
        assert_eq!(
            sigma[0][0] - sigma[1][1],
            12.0 * g * g,
            "first normal stress difference at g={g}"
        );
    }
}

#[test]
fn cauchy_shear_stress_is_odd() {
    let material = NeoHookean::from_youngs(30.0, 0.25);
    for g in [-0.75, 0.75] {
        let sigma = material
            .cauchy(&simple_shear(g))
            .expect("simple shear is invertible");

        assert_eq!(sigma[0][1], 12.0 * g, "sigma_xy at g={g}");
        assert_eq!(sigma[1][0], 12.0 * g, "sigma_yx at g={g}");
    }
}
