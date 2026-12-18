use soil_peri_poro::fixed_stress::DenseLu;

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "expected {expected}, got {actual}"
    );
}

fn minkowski([t, x, y, z]: [f64; 4], [s, i, j, k]: [f64; 4]) -> f64 {
    t * s - x * i - y * j - z * k
}

fn q(v: [f64; 4]) -> f64 {
    minkowski(v, v)
}

#[test]
fn boosted_emissions_have_two_future_null_intersections() {
    let emissions = [
        [0., 0., 0., 0.],
        [0., 2., 0., 0.],
        [0., 0., 2., 0.],
        [0.5, 1., 1., 0.],
    ]
    .map(|[t, x, y, z]| [(5. * t + 3. * z) / 4., x, y, (3. * t + 5. * z) / 4.]);

    let [_, e1, e2, e3] = emissions;
    let events = [e1, e2, e3];
    let rows = events
        .into_iter()
        .flat_map(|[t, x, y, _]| [2. * t, -2. * x, -2. * y])
        .collect();
    let lu = DenseLu::factor(3, rows);
    let mut scratch = [0.; 3];
    let mut a = [0.; 3];
    let mut b = [0.; 3];
    lu.solve_with_scratch(&events.map(q), &mut scratch, &mut a);
    lu.solve_with_scratch(&events.map(|e| 2. * e[3]), &mut scratch, &mut b);

    let offset = [a[0], a[1], a[2], 0.];
    let direction = [b[0], b[1], b[2], 1.];
    let quadratic = q(direction);
    let linear = 2. * minkowski(offset, direction);
    let discriminant = linear * linear - 4. * quadratic * q(offset);
    assert!(discriminant.is_finite() && discriminant > 0.);
    let mut roots = [-1., 1.].map(|sign| (-linear + sign * discriminant.sqrt()) / (2. * quadratic));
    roots.sort_by(f64::total_cmp);

    let expected = [[1.5, 1., 1., -0.5], [33. / 8., 1., 1., 31. / 8.]];
    for (z, target) in roots.into_iter().zip(expected) {
        let point: [f64; 4] = std::array::from_fn(|i| offset[i] + direction[i] * z);
        for (value, want) in point.into_iter().zip(target) {
            close(value, want);
        }
        for event in emissions {
            assert!(point[0] > event[0]);
            close(q(std::array::from_fn(|i| point[i] - event[i])), 0.);
        }
    }
}

#[test]
fn stationary_emission_clocks_recover_proper_velocity_and_acceleration() {
    let emitters = [
        (2., [1., 0., 0.]),
        (3., [0., 1., 0.]),
        (4., [0., 0., 1.]),
        (5., [-1. / 3., -2. / 3., -2. / 3.]),
    ];
    let rows = emitters
        .into_iter()
        .flat_map(|(_, [x, y, z])| [1., x, y, z])
        .collect();
    let lu = DenseLu::factor(4, rows);
    let mut scratch = [0.; 4];
    let mut velocity = [0.; 4];
    let rates = [2., 5. / 4., 5. / 4., 1.];
    lu.solve_with_scratch(&rates, &mut scratch, &mut velocity);

    let [_, ux, uy, uz] = velocity;
    let speed_sq = ux * ux + uy * uy + uz * uz;
    let second = [2., 9. / 16., 39. / 64., 7. / 30.];
    let rhs: [f64; 4] = std::array::from_fn(|i| {
        let (radius, [x, y, z]) = emitters[i];
        let radial = x * ux + y * uy + z * uz;
        second[i] + (speed_sq - radial * radial) / radius
    });
    let mut acceleration = [0.; 4];
    lu.solve_with_scratch(&rhs, &mut scratch, &mut acceleration);

    for (value, want) in velocity.into_iter().zip([5. / 4., 3. / 4., 0., 0.]) {
        close(value, want);
    }
    for (value, want) in acceleration.into_iter().zip([3. / 4., 5. / 4., 0., 0.]) {
        close(value, want);
    }
    close(q(velocity), 1.);
    close(q(acceleration), -1.);
    close(minkowski(velocity, acceleration), 0.);
}
