use soil_peri_poro::fixed_stress::DenseLu;

const ALPHA: f64 = 0.75;
const BETA: f64 = 2.0;
const PHASES: [f64; 2] = [0.8, 2.1];

fn transfer(mu: f64) -> [[f64; 2]; 2] {
    let (s, c) = mu.sin_cos();
    [
        [c + ALPHA * s, BETA * s],
        [-(1.0 + ALPHA.powi(2)) * s / BETA, c - ALPHA * s],
    ]
}

#[test]
fn point_kick_closed_orbit() {
    for mu in PHASES {
        let [[a, b], [c, d]] = transfer(mu);
        let lu = DenseLu::factor(2, vec![1.0 - a, -b, -c, 1.0 - d]);
        let mut orbit = [0.0; 2];
        lu.solve_with_scratch(&[0.0, 1.0], &mut [0.0; 2], &mut orbit);
        let [x, p] = orbit;
        let expected_x = BETA / (2.0 * (mu / 2.0).tan());
        let expected_p = 0.5 - ALPHA * expected_x / BETA;
        assert!(
            x.is_finite() && (x - expected_x).abs() <= 1e-12,
            "mu={mu}, x={x}, expected {expected_x}"
        );
        assert!(
            p.is_finite() && (p - expected_p).abs() <= 1e-12,
            "mu={mu}, p={p}, expected {expected_p}"
        );
    }
}

#[test]
fn stationary_covariance_matches_damped_kick_determinant() {
    let r: f64 = 0.5;
    let basis = [
        [[1.0, 0.0], [0.0, 0.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
    ];
    for mu in PHASES {
        let m = transfer(mu);
        let mut system = vec![0.0; 9];
        for (col, e) in basis.iter().enumerate() {
            for (row, (i, j)) in [(0, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                let mut transported = 0.0;
                for (k, line) in e.iter().enumerate() {
                    for (l, value) in line.iter().enumerate() {
                        transported += m[i][k] * value * m[j][l];
                    }
                }
                system[3 * row + col] = e[i][j] - r * transported;
            }
        }
        let mut covariance = [0.0; 3];
        DenseLu::factor(3, system).solve_with_scratch(
            &[0.0, 0.0, 1.0],
            &mut [0.0; 3],
            &mut covariance,
        );
        let [xx, xp, pp] = covariance;
        let det = xx * pp - xp * xp;
        assert!(
            covariance.iter().all(|v| v.is_finite()) && xx > 0.0 && det.is_finite() && det > 0.0,
            "mu={mu}, S={covariance:?}, det={det}"
        );

        let expected = BETA.powi(2) / 4.0
            * ((1.0 - r).powi(-2) - 1.0 / (1.0 - 2.0 * r * (2.0 * mu).cos() + r.powi(2)));
        assert!(
            (det - expected).abs() <= 1e-12,
            "mu={mu}, det={det}, expected {expected}"
        );
    }
}
