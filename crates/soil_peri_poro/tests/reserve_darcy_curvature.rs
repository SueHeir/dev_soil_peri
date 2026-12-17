use soil_peri_poro::darcy::flux_divergence;

fn generator(graph: &[Vec<usize>], f: &[f64]) -> Vec<f64> {
    graph
        .iter()
        .enumerate()
        .map(|(i, neighbors)| {
            let family: Vec<_> = neighbors.iter().map(|&j| (1.0, f[j], 1.0, 1.0)).collect();
            flux_divergence(f[i], &family)
        })
        .collect()
}

fn gamma(graph: &[Vec<usize>], f: &[f64], g: &[f64]) -> Vec<f64> {
    let fg: Vec<_> = f.iter().zip(g).map(|(a, b)| a * b).collect();
    let lfg = generator(graph, &fg);
    let lf = generator(graph, f);
    let lg = generator(graph, g);
    (0..graph.len())
        .map(|i| (lfg[i] - f[i] * lg[i] - g[i] * lf[i]) / 2.0)
        .collect()
}

fn curvature_terms(graph: &[Vec<usize>], f: &[f64]) -> (f64, f64) {
    let energy = gamma(graph, f, f);
    let l_energy = generator(graph, &energy);
    let mixed = gamma(graph, f, &generator(graph, f));
    let gamma2: Vec<_> = l_energy
        .iter()
        .zip(mixed)
        .map(|(a, b)| a / 2.0 - b)
        .collect();
    assert!(
        energy.iter().chain(&gamma2).all(|x| x.is_finite()),
        "f={f:?}"
    );
    (energy[0], gamma2[0])
}

fn fields(n: usize, radius: i32) -> impl Iterator<Item = Vec<f64>> {
    let base = 2 * radius + 1;
    (0..base.pow((n - 1) as u32)).map(move |mut code| {
        let mut f = vec![0.0; n];
        for value in &mut f[1..] {
            *value = f64::from(code % base - radius);
            code /= base;
        }
        f
    })
}

#[test]
fn short_cycle_curvature_minima() {
    for (n, expected, eligible) in [(3, 2.5, 24), (4, 2.0, 120), (5, 0.0, 600)] {
        let graph: Vec<_> = (0..n).map(|i| vec![(i + n - 1) % n, (i + 1) % n]).collect();
        let mut minimum = f64::INFINITY;
        let mut count = 0;
        for f in fields(n, 2) {
            let (energy, gamma2) = curvature_terms(&graph, &f);
            if energy > 0.0 {
                let ratio = gamma2 / energy;
                assert!(ratio.is_finite(), "f={f:?}");
                minimum = minimum.min(ratio);
                count += 1;
            }
        }
        assert_eq!(count, eligible);
        let error = (minimum - expected).abs();
        assert!(
            error.is_finite() && error <= 1e-12,
            "cycle {n}: minimum={minimum}"
        );
    }
}

#[test]
fn five_leaf_star_sharp_center_bound() {
    let mut graph = vec![vec![0]; 6];
    graph[0] = (1..=5).collect();
    let mut negative = 0;
    let mut strict = 0;
    for f in fields(6, 1) {
        let leaves = &f[1..];
        let sum: f64 = leaves.iter().sum();
        let (energy, gamma2) = curvature_terms(&graph, &f);
        let error = (gamma2 + energy - sum * sum / 2.0).abs();
        assert!(
            error.is_finite() && error <= 1e-12,
            "f={f:?}, error={error}"
        );
        if sum != 0.0 {
            assert!(gamma2 > -energy, "f={f:?}");
            strict += 1;
        } else if leaves.iter().any(|&x| x != 0.0) {
            assert!(gamma2 < 0.0, "f={f:?}");
            negative += 1;
        }
    }
    assert_eq!((negative, strict), (50, 192));
}
