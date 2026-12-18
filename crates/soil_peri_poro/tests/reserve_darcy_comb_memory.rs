use soil_peri_poro::darcy::{flux_divergence, pressure_rate};

const STEPS: usize = 32;
const MID: usize = 33;
const WIDTH: usize = 2 * MID + 1;

fn run_comb(mut check: impl FnMut(usize, &[[f64; WIDTH]])) {
    let mut pressure = vec![[0.0; WIDTH]; WIDTH];
    let mut next = pressure.clone();
    pressure[MID][MID] = 1.0;
    let mut family = Vec::with_capacity(4);

    for n in 1..=STEPS {
        for y in 0..WIDTH {
            for x in 0..WIDTH {
                family.clear();
                if y > 0 {
                    family.push((1.0, pressure[y - 1][x], 1.0, 1.0));
                }
                if y + 1 < WIDTH {
                    family.push((1.0, pressure[y + 1][x], 1.0, 1.0));
                }
                if y == MID && x > 0 {
                    family.push((1.0, pressure[y][x - 1], 1.0, 1.0));
                }
                if y == MID && x + 1 < WIDTH {
                    family.push((1.0, pressure[y][x + 1], 1.0, 1.0));
                }
                let p = pressure[y][x];
                let div = flux_divergence(p, &family);
                let rate = pressure_rate(1.0, div, 1.0, 0.0);
                next[y][x] = p + 0.25 * rate;
                assert!(
                    div.is_finite() && rate.is_finite() && next[y][x].is_finite(),
                    "step {n}, row {y}, column {x}"
                );
            }
        }
        std::mem::swap(&mut pressure, &mut next);
        check(n, &pressure);
    }
}

#[test]
fn comb_mass_and_longitudinal_moments() {
    let mut u = 1.0;
    run_comb(|n, pressure| {
        u *= (2 * n - 1) as f64 / (2 * n) as f64;
        let mut mass = 0.0;
        let mut backbone_mass = 0.0;
        let mut moment = 0.0;
        let mut backbone_moment = 0.0;
        for (y, row) in pressure.iter().enumerate() {
            for (x, &p) in row.iter().enumerate() {
                let weighted = (x.abs_diff(MID) as f64).powi(2) * p;
                mass += p;
                moment += weighted;
                if y == MID {
                    backbone_mass += p;
                    backbone_moment += weighted;
                }
            }
        }
        for (name, actual, expected) in [
            ("mass", mass, 1.0),
            ("backbone mass", backbone_mass, u),
            ("second moment", moment, n as f64 * u),
            ("backbone second moment", backbone_moment, 0.5),
        ] {
            assert!(
                actual.is_finite() && (actual - expected).abs() <= 1e-12,
                "step {n}, {name}: {actual} vs {expected}"
            );
        }
    });
}

#[test]
fn backbone_matches_tooth_memory() {
    // Scaling B_n by 4^n cancels the convolution denominators, leaving binomial weights.
    let mut central = [1_i128; STEPS + 1];
    let mut counts = vec![[0_i128; WIDTH]; STEPS + 1];
    counts[0][MID] = 1;
    for n in 1..=STEPS {
        central[n] = central[n - 1] * (4 * n - 2) as i128 / n as i128;
        counts[n][MID] = central[n];
        for x in MID - n..=MID + n {
            for j in 0..n {
                let row = &counts[j];
                let laplacian = row[x - 1] + row[x + 1] - 2 * row[x];
                counts[n][x] += central[n - 1 - j] * laplacian;
            }
        }
    }
    assert_eq!(counts[STEPS][MID], 392_813_537_040_611_328);

    run_comb(|n, pressure| {
        let scale = (1_i128 << (2 * n)) as f64;
        for (i, &actual) in pressure[MID].iter().enumerate() {
            let expected = counts[n][i] as f64 / scale;
            let x = i as isize - MID as isize;
            assert!(
                (actual - expected).abs() <= 1e-13,
                "step {n}, x={x}: {actual} vs {expected}"
            );
            if i.abs_diff(MID) > n {
                assert!(actual == 0.0, "step {n}, x={x}: outside support: {actual}");
            }
        }
    });
}
