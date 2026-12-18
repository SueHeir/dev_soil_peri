use soil_peri_poro::fixed_stress::DenseLu;

struct Medium {
    rho: f64,
    lambda: f64,
    qp: f64,
    qs: f64,
}

const A: Medium = Medium {
    rho: 5.0,
    lambda: 6.0 / 5.0,
    qp: 0.75,
    qs: 2.0,
};
const B: Medium = Medium {
    rho: 10.0,
    lambda: 3.0,
    qp: 1.0,
    qs: 3.0,
};

impl Medium {
    fn columns(&self, sign: f64) -> [[f64; 4]; 2] {
        let wave =
            |q: f64, x: f64, z: f64| [x, z, q * x + z, self.lambda * (x + q * z) + 2.0 * q * z];
        let p = sign * self.qp;
        let s = sign * self.qs;
        [wave(p, 1.0, p), wave(s, -s, 1.0)]
    }

    fn weights(&self) -> [f64; 2] {
        [self.qp, self.qs].map(|q| 4.0 * self.rho * q.abs())
    }
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "expected {expected}, got {actual}"
    );
}

fn check_flux<const N: usize>(p: [f64; N], sv: [f64; N], weights: [f64; N]) {
    let product =
        |a: &[f64; N], b: &[f64; N]| (0..N).map(|i| a[i] * weights[i] * b[i]).sum::<f64>();
    check(product(&p, &p), 15.0);
    check(product(&p, &sv), 0.0);
    check(product(&sv, &sv), 40.0);
}

#[test]
fn free_surface_conversion() {
    let [rp, rs] = A.columns(-1.0);
    let lu = DenseLu::factor(2, vec![rp[2], rs[2], rp[3], rs[3]]);
    let mut scratch = [0.0; 2];
    let [p, sv] = A.columns(1.0).map(|incident| {
        let mut out = [0.0; 2];
        lu.solve_with_scratch(&[-incident[2], -incident[3]], &mut scratch, &mut out);
        out
    });

    check(p[0], -1.0 / 5.0);
    check(p[1], 3.0 / 5.0);
    check(sv[0], -8.0 / 5.0);
    check(sv[1], -1.0 / 5.0);
    check_flux(p, sv, A.weights());
}

#[test]
fn welded_interface_conversion() {
    let [rp, rs] = A.columns(-1.0);
    let [tp, ts] = B.columns(1.0);
    let matrix = (0..4)
        .flat_map(|i| [rp[i], rs[i], -tp[i], -ts[i]])
        .collect();
    let lu = DenseLu::factor(4, matrix);
    let mut scratch = [0.0; 4];
    let [p, sv] = A.columns(1.0).map(|incident| {
        let mut out = [0.0; 4];
        lu.solve_with_scratch(&incident.map(|v| -v), &mut scratch, &mut out);
        out
    });

    for (actual, numerator) in p.into_iter().zip([5.0, -6.0, 21.0, -3.0]) {
        check(actual, numerator / 37.0);
    }
    for (actual, numerator) in sv.into_iter().zip([16.0, 3.0, 8.0, 20.0]) {
        check(actual, numerator / 37.0);
    }
    let [ap, a_s] = A.weights();
    let [bp, bs] = B.weights();
    check_flux(p, sv, [ap, a_s, bp, bs]);
}
