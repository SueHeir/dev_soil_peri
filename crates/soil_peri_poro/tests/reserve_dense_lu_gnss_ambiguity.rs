use soil_peri_poro::fixed_stress::DenseLu;

type Four = [f64; 4];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

fn row([x, y, z, d]: Four) -> Four {
    [x, y, z, -d]
}

fn dot(a: Four, b: Four) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rhs(q: Four) -> f64 {
    dot(row(q), q) / 2.0
}

fn distance_squared([x, y, z, _]: Four, [sx, sy, sz, _]: Four) -> f64 {
    (x - sx).powi(2) + (y - sy).powi(2) + (z - sz).powi(2)
}

fn range_error(receiver: Four, beacon: Four) -> f64 {
    beacon[3] - (distance_squared(receiver, beacon).sqrt() + receiver[3])
}

fn solve(lu: &DenseLu, rows: &[Four; 4], values: Four) -> Four {
    let mut result = [0.0; 4];
    lu.solve_with_scratch(&values, &mut [0.0; 4], &mut result);
    assert!(result.iter().all(|x| x.is_finite()));
    for (&r, value) in rows.iter().zip(values) {
        close(dot(r, result), value);
    }
    result
}

#[test]
fn extra_beacon_selects_one_of_two_physical_roots() {
    let beacons = [
        [3., 0., 0., 9.],
        [5., 16. / 3., 0., 37. / 3.],
        [5., -16. / 3., 0., 37. / 3.],
        [5., 0., 16. / 3., 37. / 3.],
    ];
    let rows = beacons.map(row);
    let lu = DenseLu::factor(4, rows.concat());
    let u = solve(&lu, &rows, beacons.map(rhs));
    let v = solve(&lu, &rows, [1.; 4]);

    // Expand rhs(u + t*v) = t, with the clock component entering negatively.
    let a = rhs(v);
    let b = dot(row(u), v) - 1.;
    let c = rhs(u);
    let disc = b * b - 4. * a * c;
    assert!(a.is_finite() && a != 0. && disc.is_finite() && disc > 0.);
    let mut roots = [(-b - disc.sqrt()) / (2. * a), (-b + disc.sqrt()) / (2. * a)];
    roots.sort_by(f64::total_cmp);
    assert!(roots[0] < roots[1]);

    let extra = [0., 0., 0., 6.];
    for (t, expected, discrepancy) in [
        (roots[1], [-5., 0., 0., 1.], 0.),
        (roots[0], [5., 0., 0., 7.], 6.),
    ] {
        assert!(t.is_finite());
        close((a * t + b) * t + c, 0.);
        let receiver: Four = std::array::from_fn(|i| u[i] + t * v[i]);
        for (actual, want) in receiver.into_iter().zip(expected) {
            close(actual, want);
        }
        close(rhs(receiver), t);
        for beacon in beacons {
            close(range_error(receiver, beacon), 0.);
        }
        close(range_error(receiver, extra).abs(), discrepancy);
    }
}

#[test]
fn only_omitting_the_last_beacon_restores_consistent_ranges() {
    let beacons = [
        [3., 0., 0., 5.],
        [-4., 0., 0., 6.],
        [0., 5., 0., 7.],
        [0., -6., 0., 8.],
        [0., 0., 7., 9.],
        [0., 0., -8., 41. / 4.],
    ];
    for omitted in 0..beacons.len() {
        let retained: [Four; 5] =
            std::array::from_fn(|i| beacons[if i < omitted { i } else { i + 1 }]);
        let first = retained[0];
        let base = row(first);
        let rows: [Four; 4] = std::array::from_fn(|i| {
            let r = row(retained[i + 1]);
            std::array::from_fn(|j| r[j] - base[j])
        });
        let values = std::array::from_fn(|i| rhs(retained[i + 1]) - rhs(first));
        let lu = DenseLu::factor(4, rows.concat());
        let receiver = solve(&lu, &rows, values);
        if omitted == beacons.len() - 1 {
            for (actual, want) in receiver.into_iter().zip([0., 0., 0., 2.]) {
                close(actual, want);
            }
            for beacon in retained {
                close(range_error(receiver, beacon), 0.);
            }
            close(range_error(receiver, beacons[omitted]), 0.25);
        } else {
            let gap = (distance_squared(receiver, first) - (first[3] - receiver[3]).powi(2)).abs();
            assert!(
                gap.is_finite() && gap > 0.06,
                "omitted {omitted}: squared gap {gap}"
            );
            let error = range_error(receiver, first);
            assert!(error.is_finite() && error.abs() > 1e-11);
        }
    }
}
