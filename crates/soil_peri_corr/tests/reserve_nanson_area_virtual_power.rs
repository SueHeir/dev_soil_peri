use soil_peri_corr::diagnostics::cauchy_from_f_and_pk1;

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[test]
fn nanson_area_preserves_force_componentwise() {
    let f = [[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 2.0]];
    let p = [[1.0, -2.0, 3.0], [4.0, 0.0, 1.0], [-1.0, 2.0, 5.0]];
    let sigma = cauchy_from_f_and_pk1(&f, &p).expect("det(F) = 4");
    assert!(sigma.iter().flatten().all(|x| x.is_finite()));

    let x = [1.0, 0.0, 0.0];
    let y = [0.0, 1.0, 0.0];
    let z = [0.0, 0.0, 1.0];
    for (a, b) in [(x, y), (y, z), (z, x), ([1.0, 2.0, -1.0], [2.0, 0.0, 3.0])] {
        let current = mat_vec(&sigma, cross(mat_vec(&f, a), mat_vec(&f, b)));
        let reference = mat_vec(&p, cross(a, b));
        for i in 0..3 {
            assert!(
                current[i].is_finite()
                    && reference[i].is_finite()
                    && (current[i] - reference[i]).abs() <= 1e-12,
                "a={a:?}, b={b:?}, component {i}: current={current:?}, reference={reference:?}"
            );
        }
    }
}

#[test]
fn virtual_power_matches_for_general_and_skew_velocity_gradients() {
    let f = [[1.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 1.0]];
    let jacobian = 3.0;
    let p = [[2.0, 1.0, -3.0], [0.0, 4.0, 2.0], [1.0, -2.0, 5.0]];
    let sigma = cauchy_from_f_and_pk1(&f, &p).expect("det(F) = 3");
    assert!(sigma.iter().flatten().all(|x| x.is_finite()));

    let general = [[1.0, 2.0, 0.0], [-1.0, 0.0, 3.0], [2.0, -2.0, 1.0]];
    let skew = [[0.0, -2.0, 1.0], [2.0, 0.0, -3.0], [-1.0, 3.0, 0.0]];
    for l in [general, skew] {
        let mut current = 0.0;
        let mut reference = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                current += sigma[i][j] * l[i][j];
                let lf = l[i][0] * f[0][j] + l[i][1] * f[1][j] + l[i][2] * f[2][j];
                reference += p[i][j] * lf;
            }
        }
        current *= jacobian;
        assert!(
            current.is_finite() && reference.is_finite() && (current - reference).abs() <= 1e-12,
            "L={l:?}: current={current}, reference={reference}"
        );
    }
}
