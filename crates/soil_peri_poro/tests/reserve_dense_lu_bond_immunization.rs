use soil_peri_poro::fixed_stress::DenseLu;

const D: f64 = 0.9;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11,
        "expected {expected}, got {actual}"
    );
}

fn match_moments<const N: usize>(maturities: [i32; N], liability: i32) -> [f64; N] {
    let mut matrix = Vec::with_capacity(N * N);
    let mut rhs = [0.0; N];
    for (k, target) in rhs.iter_mut().enumerate() {
        for t in maturities {
            matrix.push(f64::from(t).powi(k as i32) * D.powi(t));
        }
        *target = f64::from(liability).powi(k as i32);
    }
    let mut faces = [0.0; N];
    DenseLu::factor(N, matrix).solve_with_scratch(&rhs, &mut [0.0; N], &mut faces);
    faces
}

#[test]
fn duration_match_has_positive_surplus_on_both_sides() {
    let [one, three] = match_moments([1, 3], 2);
    assert_close(one * D, 0.5);
    assert_close(three * D.powi(3), 0.5);

    let liability_face = 1.0 / D.powi(2);
    for z in [0.8, 1.2] {
        let discount = D * z;
        let assets = one * discount + three * discount.powi(3);
        let surplus = assets - liability_face * discount.powi(2);
        assert_close(surplus, z * (1.0 - z).powi(2) / 2.0);
        assert!(surplus > 0.0);
    }
}

#[test]
fn convexity_match_with_short_position_changes_surplus_sign() {
    let [one, two, three] = match_moments([1, 2, 3], 4);
    assert_close(one * D, 1.0);
    assert_close(two * D.powi(2), -3.0);
    assert_close(three * D.powi(3), 3.0);
    assert!(two < 0.0);

    let liability_face = 1.0 / D.powi(4);
    for z in [0.8, 1.2] {
        let discount = D * z;
        let assets = one * discount + two * discount.powi(2) + three * discount.powi(3);
        let surplus = assets - liability_face * discount.powi(4);
        assert_close(surplus, z * (1.0 - z).powi(3));
        assert!(if z < 1.0 {
            surplus > 0.0
        } else {
            surplus < 0.0
        });
    }
}
