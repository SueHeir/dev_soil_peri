use soil_peri_corr::{tensor::Mat3, Orthotropic};

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn check_spectrum(strain: Mat3, scale: f64, expected: [i32; 12]) {
    let material =
        Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 3.0, 3.0, 3.0).unwrap();
    let stress = material
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .unwrap();
    assert!(stress.iter().flatten().all(|x| x.is_finite()));

    let mut spectrum = Vec::with_capacity(12);
    // Fix N_x positive and choose one in-plane direction per nonzero coordinate pair.
    for normal in [[1., 1., 1.], [1., 1., -1.], [1., -1., 1.], [1., -1., -1.]] {
        let n = normal.map(|x| x / 3.0_f64.sqrt());
        let traction = stress.map(|row| dot(row, n));
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let mut d = [0.0; 3];
            d[i] = normal[i] / 2.0_f64.sqrt();
            d[j] = -normal[j] / 2.0_f64.sqrt();
            spectrum.push(scale * 6.0_f64.sqrt() * dot(d, traction).abs());
        }
    }
    spectrum.sort_unstable_by(f64::total_cmp);
    assert_eq!(spectrum.len(), expected.len());
    for (index, (value, target)) in spectrum.into_iter().zip(expected).enumerate() {
        assert!(
            value.is_finite() && (value - f64::from(target)).abs() <= 1e-11,
            "spectrum[{index}] = {value}, expected {target}"
        );
    }
}

#[test]
fn uniaxial_123_has_a_unique_maximum() {
    let a = [1., 2., 3.].map(|x| x / 14.0_f64.sqrt());
    let strain = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                (1.25 * a[i] * a[i] - 0.25) / 5.0
            } else {
                a[i] * a[j] / 6.0
            }
        })
    });

    // For integer D,N and v=[1,2,3], 14 S = v v^T gives |(D.v)(N.v)|.
    check_spectrum(strain, 14.0, [0, 0, 0, 4, 4, 6, 6, 6, 10, 12, 12, 16]);
}

#[test]
fn mixed_xy_loading_has_four_equal_maxima() {
    let strain = [[0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [0.0; 3]];
    // For N=[1,y,z], S N=[2+3y,3-2y,0]; |D.S N| gives {1,4,5} on each plane.
    check_spectrum(strain, 1.0, [1, 1, 1, 1, 4, 4, 4, 4, 5, 5, 5, 5]);
}
