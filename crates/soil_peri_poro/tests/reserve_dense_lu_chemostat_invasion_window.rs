use soil_peri_poro::fixed_stress::DenseLu;

const A: [[f64; 2]; 2] = [[2.0, 1.0], [1.0, 3.0]];
const TOL: f64 = 1e-11;

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

fn growth(resource: f64, half_saturation: f64) -> f64 {
    2.0 * resource / (half_saturation + resource)
}

#[test]
fn coexistence_matches_mutual_invasion_window() {
    // Species 2 alone fixes S=2, leaving R=1+u-x2. Species 1 alone
    // fixes R=1, leaving S=7-x1. An invader breaks even at R=1 or S=2.
    let resident2 = (7.0 - 2.0) / A[1][1];
    let lower = A[0][1] * resident2;
    let upper = A[0][0] * (7.0 - 2.0) / A[1][0];
    check(lower, 5.0 / 3.0);
    check(upper, 10.0);

    let lu = DenseLu::factor(2, A.concat());
    let mut scratch = [0.0; 2];
    for u in [1.0, 5.0 / 3.0, 5.0, 10.0, 12.0] {
        let resident1 = u / A[0][0];
        let invasion1 = growth(1.0 + u - A[0][1] * resident2, 1.0) - 1.0;
        let invasion2 = growth(7.0 - A[1][0] * resident1, 2.0) - 1.0;
        let mut x = [0.0; 2];
        lu.solve_with_scratch(&[u, 5.0], &mut scratch, &mut x);
        check(x[0], (3.0 * u - 5.0) / 5.0);
        check(x[1], (10.0 - u) / 5.0);
        assert_eq!(x[0] > TOL && x[1] > TOL, lower < u && u < upper);
        for (biomass, invasion) in [(x[0], invasion1), (x[1], invasion2)] {
            assert!(invasion.is_finite());
            if invasion.abs() <= TOL {
                check(biomass, 0.0);
            } else {
                assert!(biomass * invasion > 0.0, "u={u}, x={x:?}");
            }
        }
        if (u - 5.0).abs() <= TOL {
            check(x[0], 2.0);
            check(x[1], 1.0);
        }
    }
}

#[test]
fn shifted_jacobian_response_preserves_inventory_balances() {
    let feed = [6.0, 7.0];
    let r = [1.0, 2.0];
    let x = [2.0, 1.0];
    let half = [1.0, 2.0];
    let mut j = [[0.0; 4]; 4];
    for i in 0..2 {
        check(r[i] + A[i][0] * x[0] + A[i][1] * x[1], feed[i]);
        let g = growth(r[i], half[i]);
        check(g, 1.0);
        let slope = 2.0 * half[i] / (half[i] + r[i]).powi(2);
        j[i][i] = -1.0;
        j[2 + i][i] = x[i] * slope;
        j[2 + i][2 + i] = g - 1.0;
        for k in 0..2 {
            j[k][i] -= A[k][i] * x[i] * slope;
            j[k][2 + i] = -A[k][i] * g;
        }
    }
    let mut shifted = Vec::with_capacity(16);
    for (i, row) in j.iter().enumerate() {
        for (k, entry) in row.iter().enumerate() {
            let identity = if i == k { 1.0 } else { 0.0 };
            shifted.push(identity - entry);
        }
    }
    let mut y = [0.0; 4];
    DenseLu::factor(4, shifted).solve_with_scratch(&[1.0, 0.0, 0.0, 0.0], &mut [0.0; 4], &mut y);
    let [dr, ds, dx1, dx2] = y;

    // (r+Ax)' = F-(r+Ax), so the unit shift halves the inventory forcing.
    check(dr + 2.0 * dx1 + dx2, 0.5);
    check(ds + dx1 + 3.0 * dx2, 0.0);
    check(dx1, 2.0 * 0.5 * dr);
    check(dx2, 0.25 * ds);
    check(dr, 7.0 / 40.0);
    check(ds, -1.0 / 10.0);
    check(dx1, 7.0 / 40.0);
    check(dx2, -1.0 / 40.0);
    assert!(ds < 0.0 && dx2 < 0.0);
}
