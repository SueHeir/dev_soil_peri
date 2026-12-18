use soil_peri_poro::fixed_stress::DenseLu;

type Mat = [f64; 4];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn mul([a, b, c, d]: Mat, [e, f, g, h]: Mat) -> Mat {
    [a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h]
}

fn transpose([a, b, c, d]: Mat) -> Mat {
    [a, c, b, d]
}

fn stationary_system(f: f64) -> (Mat, DenseLu) {
    let k = [2.0, 1.0 + f, 1.0 - f, 3.0];
    let mut operator = vec![0.0; 16];
    for col in 0..4 {
        let mut unit = [0.0; 4];
        unit[col] = 1.0;
        let left = mul(k, unit);
        let right = mul(unit, transpose(k));
        for row in 0..4 {
            operator[4 * row + col] = left[row] + right[row];
        }
    }
    (k, DenseLu::factor(4, operator))
}

fn checked_kc(k: Mat, lu: &DenseLu, tx: f64, ty: f64) -> Mat {
    let rhs = [2.0 * tx, 0.0, 0.0, 2.0 * ty];
    let mut c = [0.0; 4];
    lu.solve_with_scratch(&rhs, &mut [0.0; 4], &mut c);
    assert!(c.iter().all(|v| v.is_finite()));
    close(c[1], c[2]);
    let det = c[0] * c[3] - c[1] * c[2];
    assert!(c[0] > 0.0 && det.is_finite() && det > 0.0, "C = {c:?}");

    let kc = mul(k, c);
    let ckt = mul(c, transpose(k));
    for i in 0..4 {
        close(kc[i] + ckt[i], rhs[i]);
    }
    kc
}

#[test]
fn unloaded_heat_and_entropy_across_bath_temperatures() {
    let (k, lu) = stationary_system(0.0);
    for (tx, ty, entropy) in [
        (4.0, 1.0, 9.0 / 20.0),
        (1.0, 4.0, 9.0 / 20.0),
        (2.0, 2.0, 0.0),
    ] {
        let kckt = mul(checked_kc(k, &lu, tx, ty), transpose(k));
        let qx = k[0] * tx - kckt[0];
        let qy = k[3] * ty - kckt[3];
        close(qx, (tx - ty) / 5.0);
        close(qy, (ty - tx) / 5.0);
        close(qy, -qx);
        close(-qx / tx - qy / ty, entropy);
    }
}

#[test]
fn loaded_circulation_stalls_and_reverses_after_sampled_power_peak() {
    let (tx, ty) = (4.0, 1.0);
    let peak = 3.0 / 10.0;
    let stall = 3.0 / 5.0;
    let samples = [
        (0.0, 0.0),
        (3.0 / 20.0, 27.0 / 200.0),
        (peak, 9.0 / 50.0),
        (9.0 / 20.0, 27.0 / 200.0),
        (stall, 0.0),
        (3.0 / 4.0, -9.0 / 40.0),
    ];
    let powers = samples.map(|(f, expected)| {
        let (k, lu) = stationary_system(f);
        let kc = checked_kc(k, &lu, tx, ty);
        let circulation = kc[1] - kc[2];
        close(circulation, 2.0 * ((1.0 + f) * ty - (1.0 - f) * tx) / 5.0);
        if f < stall {
            assert!(circulation < 0.0);
        } else if f > stall {
            assert!(circulation > 0.0);
        } else {
            close(circulation, 0.0);
        }
        let power = -f * circulation;
        close(power, expected);
        power
    });
    for ((f, _), power) in samples.into_iter().zip(powers) {
        if f != peak {
            assert!(powers[2] > power, "not a strict maximum against f={f}");
        }
    }
}
