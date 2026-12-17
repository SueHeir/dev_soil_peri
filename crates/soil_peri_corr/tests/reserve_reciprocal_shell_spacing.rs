use soil_peri_corr::tensor::{inverse, mul_vec, transpose};
use std::collections::{BTreeMap, BTreeSet};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-13,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn fcc_reciprocal_shells_match_equal_parity_triples() {
    let a = [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
    let reciprocal = transpose(&inverse(&a).expect("invertible FCC basis"));
    let mut actual = BTreeSet::new();
    let mut shells = BTreeMap::new();
    for i in -4..=4 {
        for j in -4..=4 {
            for k in -4..=4 {
                let h = [i, j, k];
                if h == [0; 3] {
                    continue;
                }
                let g = mul_vec(&reciprocal, &h.map(f64::from));
                let norm_sq = g.iter().map(|x| x * x).sum::<f64>();
                assert!(norm_sq.is_finite(), "h={h:?}, g={g:?}");
                if norm_sq > 8.0 {
                    continue;
                }
                let point = g.map(|x| {
                    assert_close(x, x.round());
                    x.round() as i32
                });
                assert!(actual.insert(point), "duplicate {point:?} at h={h:?}");
                let [x, y, z] = point;
                *shells.entry(x * x + y * y + z * z).or_insert(0) += 1;
            }
        }
    }

    let mut expected = BTreeSet::new();
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                if (x - y) % 2 == 0
                    && (y - z) % 2 == 0
                    && (1..=8).contains(&(x * x + y * y + z * z))
                {
                    expected.insert([x, y, z]);
                }
            }
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(shells, BTreeMap::from([(3, 8), (4, 6), (8, 12)]));
}

#[test]
fn skew_reciprocal_vector_matches_oriented_area_and_plane_spacing() {
    let a = [[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [0.0, 0.0, 2.0]];
    let reciprocal = transpose(&inverse(&a).expect("invertible skew basis"));
    let g = mul_vec(&reciprocal, &[1.0, -1.0, 2.0]);
    for (component, expected) in g.into_iter().zip([0.5, -0.5, 1.25]) {
        assert_close(component, expected);
    }

    let [ux, uy, uz] = mul_vec(&a, &[1.0, 1.0, 0.0]);
    let [vx, vy, vz] = mul_vec(&a, &[-2.0, 0.0, 1.0]);
    let area = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    for (component, normal) in area.into_iter().zip(g) {
        assert_close(component, 12.0 * normal);
    }

    let magnitude = area.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(magnitude.is_finite() && magnitude > 0.0);
    let unit_normal = area.map(|x| x / magnitude);
    let step = mul_vec(&a, &[1.0, 0.0, 0.0]);
    let spacing = step.into_iter().zip(unit_normal).map(|(x, n)| x * n).sum();
    assert_close(spacing, 4.0 / 33.0_f64.sqrt());
}
