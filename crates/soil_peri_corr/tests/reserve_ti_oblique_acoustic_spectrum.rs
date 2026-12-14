use soil_peri_corr::TransverselyIsotropic;

fn check(label: &str, theta: f64, actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-12,
        "{label} at theta={theta}: got {actual}, expected {expected}"
    );
}

#[test]
fn oblique_acoustic_invariants_match_christoffel_spectrum() {
    const VOIGT: [[usize; 3]; 3] = [[0, 5, 4], [5, 1, 3], [4, 3, 2]];
    const SCALE: f64 = 140e9;
    let material = TransverselyIsotropic::from_engineering(140e9, 10e9, 0.30, 0.40, 5e9).unwrap();
    let rho = 1600.0;
    let d = [1.0, 2.0, 2.0].map(|x| x / 3.0);
    let stiffness = material.stiffness_voigt(d).unwrap();

    for direction in [[2.0, -1.0, 2.0], [2.0, 2.0, -1.0]] {
        let n = direction.map(|x| x / 3.0);
        let theta = (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]).acos();
        let mut q = [[0.0; 3]; 3];
        for (i, row) in q.iter_mut().enumerate() {
            for (k, entry) in row.iter_mut().enumerate() {
                for (j, nj) in n.iter().enumerate() {
                    for (l, nl) in n.iter().enumerate() {
                        *entry += stiffness[VOIGT[i][j]][VOIGT[k][l]] * nj * nl;
                    }
                }
                *entry /= SCALE;
                assert!(entry.is_finite());
            }
        }

        let [[a, b, c], [d21, e, f], [g, h, i]] = q;
        let trace = a + e + i;
        let minors = (a * e - b * d21) + (a * i - c * g) + (e * i - f * h);
        let det = a * (e * i - f * h) - b * (d21 * i - f * g) + c * (d21 * h - e * g);

        let (ql, qt, sh) = material.christoffel_wave_speeds(theta, rho);
        let [x, y, z] = [ql, qt, sh].map(|v| rho * v * v / SCALE);
        check("trace", theta, trace, x + y + z);
        check("principal minors", theta, minors, x * y + x * z + y * z);
        check("determinant", theta, det, x * y * z);
    }
}

#[test]
fn isotropic_branches_match_lame_speeds_at_interior_angles() {
    let material = TransverselyIsotropic::from_engineering(100.0, 100.0, 0.25, 0.25, 40.0).unwrap();
    for theta in [0.2, 0.6, 1.0, 1.4] {
        let (ql, qt, sh) = material.christoffel_wave_speeds(theta, 2.0);
        check("qL", theta, ql, 60.0_f64.sqrt());
        check("qT", theta, qt, 20.0_f64.sqrt());
        check("SH", theta, sh, 20.0_f64.sqrt());
    }
}
