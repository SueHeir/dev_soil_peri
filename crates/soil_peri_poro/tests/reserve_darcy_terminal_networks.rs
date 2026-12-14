use soil_peri_poro::darcy;

fn injections<const N: usize>(
    positions: &[[f64; 3]; N],
    volumes: &[f64; N],
    pressures: &[f64; N],
    edges: &[(usize, usize, f64)],
) -> [f64; N] {
    let mut families = [const { Vec::new() }; N];
    for &(i, j, g) in edges {
        let [x, y, z] = positions[i];
        let [a, b, c] = positions[j];
        let r = (x - a).hypot(y - b).hypot(z - c);
        let mobility = g * r / (volumes[i] * volumes[j]);
        families[i].push((mobility, pressures[j], r, volumes[j]));
        families[j].push((mobility, pressures[i], r, volumes[i]));
    }
    std::array::from_fn(|i| -volumes[i] * darcy::flux_divergence(pressures[i], &families[i]))
}

fn check(node: usize, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "node {node}: got {actual}, expected {expected}, error {error}"
    );
}

#[test]
fn star_terminal_basis_matches_reduced_triangle() {
    let terminals = [[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]];
    let [a, b, c] = terminals;
    let positions = [a, b, c, [0.; 3]];
    let volumes = [0.7, 1.3, 1.9, 2.4];
    let [va, vb, vc, _] = volumes;
    let g = [2., 3., 5.];
    let star = [(0, 3, g[0]), (1, 3, g[1]), (2, 3, g[2])];
    let triangle = [(0, 1, 0.6), (0, 2, 1.), (1, 2, 1.5)];

    for basis in 0..3 {
        let mut p = [0.; 3];
        p[basis] = 1.;
        let center = g
            .iter()
            .zip(p)
            .map(|(weight, pressure)| weight * pressure)
            .sum::<f64>()
            / 10.;
        let currents = injections(&positions, &volumes, &[p[0], p[1], p[2], center], &star);
        let reduced = injections(&terminals, &[va, vb, vc], &p, &triangle);
        check(3, currents[3], 0.);
        for i in 0..3 {
            let expected = g[i] * p[i] - g[i] * g[basis] / 10.;
            check(i, currents[i], expected);
            check(i, reduced[i], expected);
            check(i, currents[i], reduced[i]);
        }
    }
}

#[test]
fn cube_opposite_and_adjacent_terminals_balance_interior_currents() {
    let positions =
        std::array::from_fn(|i| [4, 2, 1].map(|bit| if i & bit == 0 { 0. } else { 2. }));
    let volumes = [0.6, 0.9, 1.1, 1.4, 1.8, 2.1, 2.5, 2.8];
    let mut edges = Vec::new();
    for i in 0..8 {
        for bit in [1, 2, 4] {
            if i & bit == 0 {
                edges.push((i, i | bit, 1.));
            }
        }
    }

    let opposite = std::array::from_fn(|i| [1., 3. / 5., 2. / 5., 0.][i.count_ones() as usize]);
    let a = 9. / 14.;
    let b = 4. / 7.;
    let adjacent = [1., a, a, b, 0., 1. - a, 1. - a, 1. - b];
    for (p, sink, current) in [(opposite, 0b111, 6. / 5.), (adjacent, 0b100, 12. / 7.)] {
        let currents = injections(&positions, &volumes, &p, &edges);
        for (i, actual) in currents.into_iter().enumerate() {
            let expected = if i == 0 {
                current
            } else if i == sink {
                -current
            } else {
                0.
            };
            check(i, actual, expected);
        }
    }
}
