use soil_peri_corr::tensor::{inverse, mul, mul_vec};

const D65: [f64; 3] = [3127.0 / 3290.0, 1.0, 3583.0 / 3290.0];

fn diagonal([x, y, z]: [f64; 3]) -> [[f64; 3]; 3] {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]
}

fn assert_close(actual: [f64; 3], expected: [f64; 3]) {
    for (i, (&value, target)) in actual.iter().zip(expected).enumerate() {
        assert!(
            value.is_finite() && (value - target).abs() <= 1e-13,
            "component {i}: expected {target}, got {value}"
        );
    }
}

#[test]
fn linear_rgb_primaries_calibrated_to_d65() {
    let a = [[64.0, 30.0, 15.0], [33.0, 60.0, 6.0], [3.0, 10.0, 79.0]];
    let scales = mul_vec(&inverse(&a).expect("invertible primary matrix"), &D65);
    let calibrated = mul(&a, &diagonal(scales));
    let expected = [
        [0.4123907992659595, 0.35758433938387796, 0.1804807884018343],
        [0.21263900587151036, 0.7151686787677559, 0.07219231536073371],
        [0.01933081871559185, 0.11919477979462599, 0.9505321522496606],
    ];
    for (row, target) in calibrated.iter().zip(expected) {
        assert_close(*row, target);
    }
}

#[test]
fn bradford_adaptation_from_d65_to_d50() {
    let b = [
        [8951.0, 2664.0, -1614.0],
        [-7502.0, 17135.0, 367.0],
        [389.0, -685.0, 10296.0],
    ]
    .map(|row| row.map(|x| x / 10000.0));
    let d50 = [3457.0 / 3585.0, 1.0, 2958.0 / 3585.0];
    let source = mul_vec(&b, &D65);
    let destination = mul_vec(&b, &d50);
    let ratios = std::array::from_fn(|i| destination[i] / source[i]);
    let b_inv = inverse(&b).expect("invertible Bradford matrix");
    let c = mul(&b_inv, &mul(&diagonal(ratios), &b));

    assert_close(mul_vec(&c, &D65), d50);
    assert_close(
        mul_vec(&c, &[0.2, 0.4, 0.1]),
        [0.21374548012072261, 0.4003919525492213, 0.07936089660969206],
    );
}
