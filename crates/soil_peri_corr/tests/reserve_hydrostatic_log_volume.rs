use soil_peri_corr::{tensor::Mat3, NeoHookean};

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 3.0,
};
const STRETCHES: [f64; 2] = [0.8, 1.4];

fn dilation(s: f64) -> Mat3 {
    [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]]
}

#[test]
fn hydrostatic_cauchy_matches_signed_isotropic_stress() {
    for s in STRETCHES {
        let sigma = MATERIAL.cauchy(&dilation(s)).expect("positive stretch");
        let diagonal = (3.0 * (s * s - 1.0) + 15.0 * s.ln()) / s.powi(3);
        for (i, row) in sigma.iter().enumerate() {
            for (k, &actual) in row.iter().enumerate() {
                let expected = if i == k { diagonal } else { 0.0 };
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "s={s}: sigma[{i}][{k}]={actual}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn energy_derivative_in_volume_ratio_matches_mean_cauchy_stress() {
    let energy = |j: f64| {
        MATERIAL
            .energy(&dilation(j.cbrt()))
            .expect("positive volume ratio")
    };
    for s in STRETCHES {
        let j = s.powi(3);
        let h = j * f64::EPSILON.cbrt();
        let dw_dj = (energy(j + h) - energy(j - h)) / (2.0 * h);
        let sigma = MATERIAL.cauchy(&dilation(s)).expect("positive stretch");
        let mean = (sigma[0][0] + sigma[1][1] + sigma[2][2]) / 3.0;
        assert!(
            (dw_dj - mean).abs() < 1e-8,
            "s={s}, J={j}: dW/dJ={dw_dj}, mean Cauchy stress={mean}"
        );
    }
}
