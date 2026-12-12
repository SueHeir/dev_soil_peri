use soil_peri_corr::{tensor::Mat3, NeoHookean};

fn diagonal(x: f64, y: f64, z: f64) -> Mat3 {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]
}

#[test]
fn reciprocal_stretch_response_is_independent_of_lambda() {
    let f = diagonal(2.0, 0.5, 1.0);
    for lambda in [2.0, 200.0] {
        let material = NeoHookean { lambda, mu: 4.0 };
        assert_eq!(material.energy(&f), Some(4.5), "lambda={lambda}");
        assert_eq!(
            material.pk1(&f),
            Some(diagonal(6.0, -6.0, 0.0)),
            "lambda={lambda}"
        );
    }
}

#[test]
fn swapping_stretches_preserves_energy_and_exchanges_axial_stresses() {
    let swapped = diagonal(0.5, 2.0, 1.0);
    for lambda in [2.0, 200.0] {
        let material = NeoHookean { lambda, mu: 4.0 };
        assert_eq!(material.energy(&swapped), Some(4.5), "lambda={lambda}");
        assert_eq!(
            material.pk1(&swapped),
            Some(diagonal(-6.0, 6.0, 0.0)),
            "lambda={lambda}"
        );
    }
}
