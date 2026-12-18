use soil_peri_poro::darcy::{flux_divergence, pressure_rate};

fn rate(p: f64, neighbors: impl Iterator<Item = f64>) -> f64 {
    let family: Vec<_> = neighbors.map(|q| ((p + q) / 2.0, q, 1.0, 1.0)).collect();
    pressure_rate(1.0, flux_divergence(p, &family), 1.0, 0.0)
}

#[test]
fn impulse_advances_one_site_per_step_with_quadratic_front_decay() {
    let mut p = [0.0; 15];
    p[7] = 1.0;

    for n in 1..=5 {
        let old = p;
        p = std::array::from_fn(|i| {
            let neighbors = [i.checked_sub(1), Some(i + 1)]
                .into_iter()
                .flatten()
                .filter_map(|j| old.get(j).copied());
            old[i] + 0.5 * rate(old[i], neighbors)
        });

        let expected = 2.0_f64.powi(-2 * ((1 << n) - 1));
        for (i, &value) in p.iter().enumerate() {
            let x = i as i32 - 7;
            assert!(value >= 0.0, "step {n}, x={x}: {value}");
            if x.abs() > n {
                assert_eq!(value, 0.0, "step {n}, x={x}");
            } else if x.abs() == n {
                assert!(
                    value > 0.0 && (value - expected).abs() <= 1e-12 * expected,
                    "step {n}, x={x}: {value:e}, expected {expected:e}"
                );
            }
        }
        let mass = p.iter().sum::<f64>();
        assert!((mass - 1.0).abs() <= 1e-13, "step {n}: mass={mass}");
    }
}

#[test]
fn square_lattice_rates_obey_moment_and_dissipation_identities() {
    let mut p = [[0.0_f64; 9]; 9];
    for (x, y, value) in [(0, 0, 1.0), (1, 0, 0.5), (-1, 2, 0.75), (2, -1, 0.25)] {
        p[(y + 4) as usize][(x + 4) as usize] = value;
    }

    let mut radial = 0.0;
    let mut mixed = 0.0;
    let mut weighted = 0.0;
    let mut squares = 0.0;
    let mut edge_sum = 0.0;
    for (j, row) in p.iter().enumerate() {
        for (i, &value) in row.iter().enumerate() {
            let neighbors =
                [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    .into_iter()
                    .filter_map(|(dx, dy)| {
                        p.get(j.checked_add_signed(dy)?)?
                            .get(i.checked_add_signed(dx)?)
                            .copied()
                    });
            let dp = rate(value, neighbors);
            let x = i as f64 - 4.0;
            let y = j as f64 - 4.0;
            radial += (x * x + y * y) * dp;
            mixed += x * y * dp;
            weighted += value * value * dp;
            squares += value * value;

            if i + 1 < 9 {
                edge_sum += (value.powi(2) - row[i + 1].powi(2)).powi(2);
            }
            if j + 1 < 9 {
                edge_sum += (value.powi(2) - p[j + 1][i].powi(2)).powi(2);
            }
        }
    }

    assert!(
        (radial - 2.0 * squares).abs() <= 1e-12,
        "radial={radial}, squares={squares}"
    );
    assert!(mixed.abs() <= 1e-12, "mixed={mixed}");
    assert!(
        (weighted + 0.5 * edge_sum).abs() <= 1e-12,
        "weighted={weighted}, edge_sum={edge_sum}"
    );
}
