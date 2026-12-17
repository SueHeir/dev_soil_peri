use soil_peri_corr::{
    tensor::{det, dot, inverse, mul_vec, outer, scale, sub, transpose, Mat3, Vec3},
    ConstitutiveLaw,
};

struct FrozenFlux {
    a: Vec3,
}

impl FrozenFlux {
    fn state(&self, f: &Mat3) -> Option<(Vec3, f64)> {
        let j = det(f);
        if !j.is_finite() || j <= 0.0 {
            return None;
        }
        let b = mul_vec(f, &self.a).map(|x| x / j);
        let w = 0.5 * j * dot(&b, &b);
        w.is_finite().then_some((b, w))
    }
}

impl ConstitutiveLaw for FrozenFlux {
    fn energy(&self, f: &Mat3) -> Option<f64> {
        self.state(f).map(|(_, w)| w)
    }

    fn pk1(&self, f: &Mat3) -> Option<Mat3> {
        let (b, w) = self.state(f)?;
        let inv_t = transpose(&inverse(f)?);
        Some(sub(&outer(&b, &self.a), &scale(&inv_t, w)))
    }
}

fn assert_vector(actual: Vec3, expected: Vec3) {
    for (i, (x, y)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            x.is_finite() && (x - y).abs() <= 1e-13,
            "component {i}: got {x}, expected {y}"
        );
    }
}

#[test]
fn cauchy_has_opposite_axial_and_transverse_eigenvalues() {
    let law: &dyn ConstitutiveLaw = &FrozenFlux {
        a: [1.0, 2.0, -1.0],
    };
    let f = [[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 2.0]];
    let sigma = law.cauchy(&f).expect("valid frozen-flux stress");
    let lambda = 21.0 / 32.0;
    for (v, eigenvalue) in [
        ([4.0, 1.0, -2.0], lambda),
        ([1.0, -4.0, 0.0], -lambda),
        ([2.0, 0.0, 4.0], -lambda),
    ] {
        assert_vector(mul_vec(&sigma, &v), v.map(|x| eigenvalue * x));
    }
}

#[test]
fn shear_reverses_normal_traction_on_e3() {
    let law: &dyn ConstitutiveLaw = &FrozenFlux {
        a: [2.0, -1.0, 2.0],
    };
    let traction = |s| {
        let f = [[1.0, 0.0, s], [0.0, 1.0, -0.5], [0.0, 0.0, 2.0]];
        let sigma = law.cauchy(&f).expect("valid frozen-flux stress");
        mul_vec(&sigma, &[0.0, 0.0, 1.0])
    };
    let initial = traction(0.0);
    let sheared = traction(1.0);
    assert_vector(initial, [2.0, -2.0, 1.0]);
    assert_vector(sheared, [4.0, -2.0, -0.5]);
    assert!(initial[2] > 0.0 && sheared[2] < 0.0);
}
