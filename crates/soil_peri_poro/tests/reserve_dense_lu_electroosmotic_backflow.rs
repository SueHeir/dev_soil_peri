use soil_peri_poro::DenseLu;

const CHARGE: [f64; 5] = [3.0, 1.0, 0.0, 1.0, 3.0];

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "got {actual}, expected {expected}, absolute error {error}"
    );
}

fn slit_matrix(dim: usize) -> Vec<f64> {
    let mut a = vec![0.0; dim * dim];
    for i in 0..5 {
        a[i * dim + i] = 2.0;
        if i > 0 {
            a[i * dim + i - 1] = -1.0;
            a[(i - 1) * dim + i] = -1.0;
        }
    }
    a
}

fn current(charge: &[f64; 5], u: &[f64], field: f64) -> f64 {
    charge.iter().zip(u).map(|(r, v)| r * v).sum::<f64>() + 6.0 * field
}

#[test]
fn unit_drives_give_green_profiles_and_reciprocal_transport() {
    let lu = DenseLu::factor(5, slit_matrix(5));
    let mut scratch = [0.0; 5];
    let mut pressure = [0.0; 5];
    let mut electric = [0.0; 5];
    lu.solve_with_scratch(&[1.0; 5], &mut scratch, &mut pressure);
    lu.solve_with_scratch(&CHARGE, &mut scratch, &mut electric);

    for (v, expected) in pressure.into_iter().zip([2.5, 4.0, 4.5, 4.0, 2.5]) {
        check(v, expected);
    }
    for (v, expected) in electric.into_iter().zip([4.0, 5.0, 5.0, 5.0, 4.0]) {
        check(v, expected);
    }

    let pressure_current = current(&CHARGE, &pressure, 0.0);
    let electric_flow = electric.iter().sum();
    check(pressure.iter().sum(), 35.0 / 2.0);
    check(pressure_current, 23.0);
    check(electric_flow, 23.0);
    check(current(&CHARGE, &electric, 1.0), 40.0);
    check(pressure_current, electric_flow);
}

fn open_circuit(charge: [f64; 5]) -> [f64; 6] {
    let mut a = slit_matrix(6);
    for (i, r) in charge.into_iter().enumerate() {
        a[6 * i + 5] = -r;
        a[6 * 5 + i] = r;
    }
    a[35] = 6.0;
    let rhs = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    let mut solution = [0.0; 6];
    DenseLu::factor(6, a).solve_with_scratch(&rhs, &mut [0.0; 6], &mut solution);

    let field = solution[5];
    let u = &solution[..5];
    let flow = u.iter().sum();
    check(current(&charge, u, field), 0.0);
    check(flow, 171.0 / 40.0);

    let mut with_walls = [0.0; 7];
    with_walls[1..6].copy_from_slice(u);
    let viscous = with_walls
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).powi(2))
        .sum::<f64>();
    check(flow, viscous + 6.0 * field.powi(2));
    solution
}

#[test]
fn open_circuit_balances_power_and_reverses_only_the_field() {
    let forward = open_circuit(CHARGE);
    let reversed = open_circuit(CHARGE.map(|r| -r));
    check(forward[5], -23.0 / 40.0);
    check(reversed[5], 23.0 / 40.0);
    check(reversed[5], -forward[5]);
    for i in 0..5 {
        check(reversed[i], forward[i]);
    }
    check(reversed[..5].iter().sum(), forward[..5].iter().sum());
}
