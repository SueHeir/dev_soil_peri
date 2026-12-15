use soil_peri_poro::darcy;

fn chain_rate(f: &[f64; 7], i: usize) -> f64 {
    const V: [f64; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    let mut family = Vec::with_capacity(2);
    for j in 0..7 {
        if i.abs_diff(j) == 1 {
            let left = i.min(j);
            let mobility = 2.0 * (6 - left) as f64 / V[left + 1];
            family.push((mobility, f[j], 1.0, V[j]));
        }
    }
    let flux = darcy::flux_divergence(f[i], &family);
    assert!(flux.is_finite(), "site {i}: flux divergence {flux}");
    let rate = darcy::pressure_rate(2.0, flux, 0.0, 0.0);
    assert!(rate.is_finite(), "site {i}: pressure rate {rate}");
    rate
}

#[test]
fn krawtchouk_modes_have_ehrenfest_eigenvalues() {
    let coefficients: [[f64; 7]; 7] = std::array::from_fn(|i| {
        let mut poly = [0.0; 7];
        poly[0] = 1.0;
        for factor in 0..6 {
            let sign = if factor < i { -1.0 } else { 1.0 };
            for degree in (1..=factor + 1).rev() {
                poly[degree] += sign * poly[degree - 1];
            }
        }
        poly
    });

    for m in 0..=6 {
        let mode = coefficients.map(|row| row[m]);
        for (i, &value) in mode.iter().enumerate() {
            let rate = chain_rate(&mode, i);
            let expected = -2.0 * m as f64 * value;
            assert!(
                (rate - expected).abs() <= 1e-11,
                "mode {m}, site {i}: got {rate}, expected {expected}"
            );
        }
    }
}

#[test]
fn mean_first_passage_to_zero_satisfies_poisson_equation() {
    let times = [
        0.0,
        21.0 / 2.0,
        62.0 / 5.0,
        131.0 / 10.0,
        202.0 / 15.0,
        137.0 / 10.0,
        208.0 / 15.0,
    ];
    for i in 1..=6 {
        let rate = chain_rate(&times, i);
        assert!(
            (rate + 1.0).abs() <= 1e-12,
            "site {i}: got {rate}, expected -1"
        );
    }
}
