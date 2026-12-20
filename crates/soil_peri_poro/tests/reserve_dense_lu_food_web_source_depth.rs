use soil_peri_poro::fixed_stress::DenseLu;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn feedback_diet_levels_and_weighted_link_departure() {
    let lu = DenseLu::factor(2, vec![1.0, -0.5, -1.0, 1.0]);
    let mut levels = [0.0; 2];
    lu.solve_with_scratch(&[1.0 + 0.5, 1.0], &mut [0.0; 2], &mut levels);
    let [a, b] = levels;
    assert_close(a, 4.0);
    assert_close(b, 5.0);

    let basal = 1.0;
    let links = [(a, basal, 0.5), (a, b, 0.5), (b, a, 1.0)];
    let weighted_sum: f64 = links
        .into_iter()
        .map(|(predator, prey, weight)| weight * (predator - prey - 1.0).powi(2))
        .sum();
    assert_close(weighted_sum / 2.0, 2.0);
}

#[test]
fn basal_source_probabilities_and_conditional_link_counts() {
    let lu = DenseLu::factor(2, vec![1.0, -0.5, -0.5, 1.0]);

    // Each two-link return restarts the same choice before the final one or two links.
    let return_prob = 0.25;
    let near_prob = 0.5 / (1.0 - return_prob);
    let far_prob = 0.25 / (1.0 - return_prob);
    let extra_links = 2.0 * return_prob / (1.0 - return_prob);
    let near = 1.0 + extra_links;
    let far = 2.0 + extra_links;

    for (direct, probabilities, lengths) in [
        ([0.5, 0.0], [near_prob, far_prob], [near, far]),
        ([0.0, 0.5], [1.0 - near_prob, 1.0 - far_prob], [far, near]),
    ] {
        let mut scratch = [0.0; 2];
        let mut h = [0.0; 2];
        let mut m = [0.0; 2];
        lu.solve_with_scratch(&direct, &mut scratch, &mut h);
        lu.solve_with_scratch(&h, &mut scratch, &mut m);
        for i in 0..2 {
            assert_close(h[i], probabilities[i]);
            assert_close(m[i], probabilities[i] * lengths[i]);
            assert_close(m[i] / h[i], lengths[i]);
        }
    }
}
