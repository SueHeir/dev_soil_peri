use soil_peri_corr::Orthotropic;
use std::f64::consts::FRAC_1_SQRT_2;

type Tensor = [[f64; 3]; 3];

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn solve_strain(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Tensor {
    assert!(a.iter().flatten().all(|x| x.is_finite()));
    for k in 0..6 {
        let pivot = (k..6)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        a.swap(k, pivot);
        b.swap(k, pivot);
        assert!(a[k][k].is_finite() && a[k][k] != 0.0);
        for i in k + 1..6 {
            let factor = a[i][k] / a[k][k];
            for j in k + 1..6 {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }

    for i in (0..6).rev() {
        let known: f64 = (i + 1..6).map(|j| a[i][j] * b[j]).sum();
        b[i] = (b[i] - known) / a[i][i];
        assert!(b[i].is_finite());
    }
    let [xx, yy, zz, gyz, gxz, gxy] = b;
    [
        [xx, gxy / 2.0, gxz / 2.0],
        [gxy / 2.0, yy, gyz / 2.0],
        [gxz / 2.0, gyz / 2.0, zz],
    ]
}

fn project(e: &Tensor, u: [f64; 3], v: [f64; 3]) -> f64 {
    let mut value = 0.0;
    for (i, ui) in u.iter().enumerate() {
        for (j, vj) in v.iter().enumerate() {
            value += ui * e[i][j] * vj;
        }
    }
    value
}

#[test]
fn diagonal_tension_changes_poisson_sign_with_transverse_direction() {
    let law =
        Orthotropic::from_engineering(10.0, 10.0, 10.0, 0.2, 0.2, 0.2, 10.0, 10.0, 10.0).unwrap();
    let c = law
        .stiffness_voigt([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .unwrap();
    let s = FRAC_1_SQRT_2;
    let n = [s, s, 0.0];
    let m = [s, -s, 0.0];
    let z = [0.0, 0.0, 1.0];
    let e = solve_strain(c, [0.5, 0.5, 0.0, 0.0, 0.0, 0.5]);

    // Compliance gives exx = eyy = (1 - nu)/(2E), exy = 1/(4G), ezz = -nu/E.
    let axial = project(&e, n, n);
    close(axial, 13.0 / 200.0);
    close(-project(&e, m, m) / axial, -3.0 / 13.0);
    close(-project(&e, z, z) / axial, 4.0 / 13.0);
    let neutral =
        std::array::from_fn(|i| (4.0_f64 / 7.0).sqrt() * m[i] + (3.0_f64 / 7.0).sqrt() * z[i]);
    close(project(&e, neutral, neutral), 0.0);
}

#[test]
fn hydrostatic_compression_contracts_volume_even_with_two_expanding_axes() {
    let a = [1.0, 2.0, 2.0].map(|x| x / 3.0);
    let b = [2.0, 1.0, -2.0].map(|x| x / 3.0);
    let d = [-2.0, 2.0, -1.0].map(|x| x / 3.0);

    // Negative compliance row sums: e1 = (2*0.125 - 1)/10, e2 = e3 = 0.125/10 + (v - 1)/40.
    for (v, lateral, volume) in [
        (0.4, -1.0 / 400.0, -2.0 / 25.0),
        (0.5, 0.0, -3.0 / 40.0),
        (0.6, 1.0 / 400.0, -7.0 / 100.0),
    ] {
        let law = Orthotropic::from_engineering(10.0, 40.0, 40.0, 0.125, 0.125, v, 7.0, 8.0, 9.0)
            .unwrap();
        let c = law.stiffness_voigt(a, b).unwrap();
        let e = solve_strain(c, [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0]);
        close(project(&e, a, a), -3.0 / 40.0);
        close(project(&e, b, b), lateral);
        close(project(&e, d, d), lateral);
        close(project(&e, a, b), 0.0);
        close(project(&e, a, d), 0.0);
        close(project(&e, b, d), 0.0);
        let trace = e[0][0] + e[1][1] + e[2][2];
        close(trace, volume);
        assert!(trace < 0.0);
    }
}
