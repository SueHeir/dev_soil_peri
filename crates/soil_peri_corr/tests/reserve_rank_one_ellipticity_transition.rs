use soil_peri_corr::{tensor::det, NeoHookean};

const LAW: NeoHookean = NeoHookean {
    lambda: 4.0,
    mu: 1.0,
};

#[test]
fn longitudinal_pk1_curvature_changes_sign_with_stretch() {
    // At these stress scales, h² truncation and f64 roundoff (~eps/h)
    // are both small compared with the 1e-8 absolute tolerance.
    let h = 1e-5;
    let curvature = |s: f64| {
        let p11 = |t: f64| {
            let f = [[1.0 + t, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, s]];
            assert!(det(&f) > 0.0);
            let p = LAW.pk1(&f).expect("PK1 at positive J");
            assert!(p.iter().flatten().all(|x| x.is_finite()));
            p[0][0]
        };
        let measured = (p11(h) - p11(-h)) / (2.0 * h);
        let expected = 1.0 + 5.0 - 4.0 * (2.0 * s).ln();
        assert!(
            measured.is_finite() && (measured - expected).abs() <= 1e-8,
            "s={s}: PK1 curvature {measured}, expected {expected}"
        );
        measured
    };

    assert!(curvature(1.0) > 0.0);
    assert!(curvature(3.0) < 0.0);
}

#[test]
fn oblique_energy_curvature_is_negative_parallel_and_positive_transverse() {
    let f = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
    let n = [0.6, 0.8, 0.0];
    let b = [0.6_f64, 0.4, 0.0]; // F^-T n
    let norm = b[0].hypot(b[1]);
    let parallel = [b[0] / norm, b[1] / norm, 0.0];
    let transverse = [-parallel[1], parallel[0], 0.0];

    let curvature = |a: [f64; 3]| {
        let energy = |t: f64| {
            let mut perturbed = f;
            for (i, ai) in a.iter().enumerate() {
                for (j, nj) in n.iter().enumerate() {
                    perturbed[i][j] += t * ai * nj;
                }
            }
            assert!(det(&perturbed) > 0.0);
            let w = LAW.energy(&perturbed).expect("energy at positive J");
            assert!(w.is_finite());
            w
        };
        let w0 = energy(0.0);
        let second = |h: f64| ((energy(h) - w0) + (energy(-h) - w0)) / (h * h);
        // Richardson cancels the h² term; h=1e-3 keeps eps*W/h²
        // near 1e-9 while leaving only O(h⁴) truncation.
        let h = 1e-3;
        let measured = (4.0 * second(h) - second(2.0 * h)) / 3.0;
        // J(t) = 6 (1 + t a·b) along this rank-one perturbation.
        let projection = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let expected = 1.0 + (5.0 - 4.0 * 6.0_f64.ln()) * projection.powi(2);
        assert!(
            measured.is_finite() && (measured - expected).abs() <= 1e-7,
            "a={a:?}: energy curvature {measured}, expected {expected}"
        );
        measured
    };

    assert!(curvature(parallel) < 0.0);
    assert!(curvature(transverse) > 0.0);
}
