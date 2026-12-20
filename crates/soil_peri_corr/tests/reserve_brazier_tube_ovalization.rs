use soil_peri_corr::Orthotropic;
use std::f64::consts::{PI, SQRT_2, TAU};

const T: f64 = 0.03;
const E: f64 = 1000.0;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(E, E, E, 0.0, 0.0, 0.0, 500.0, 500.0, 500.0)
        .expect("valid isotropic constants")
}

fn normal_stress(mat: &Orthotropic, axis: usize, strain: f64) -> f64 {
    let mut e = [[0.0; 3]; 3];
    e[axis][axis] = strain;
    mat.pk2_from_strain(&e, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("Cartesian frame")[axis][axis]
}

fn integral(f: impl Fn(f64) -> f64) -> f64 {
    let dp = TAU / 64.0;
    dp * (0..64).map(|i| f(f64::from(i) * dp)).sum::<f64>()
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "actual={actual}, expected={expected}"
    );
}

#[test]
fn hoop_stiffness_balances_axial_ovalization_drive() {
    let mat = material();
    let k = 0.009;
    let drive = T
        * k
        * integral(|p| {
            let s = p.sin();
            normal_stress(&mat, 2, k * s) * s.powi(3)
        });

    let node = T / (2.0 * 3.0_f64.sqrt());
    let stiffness = integral(|p| {
        let h = 3.0 * (2.0 * p).cos();
        [-node, node]
            .into_iter()
            .map(|z| (T / 2.0) * z * h * normal_stress(&mat, 0, z * h))
            .sum()
    });

    assert_close(stiffness, 9.0 * PI * E * T.powi(3) / 12.0);
    assert!(drive.is_finite());
    assert_close(drive / stiffness, (k / T).powi(2));
}

#[test]
fn first_order_brazier_moment_peaks_at_k0_among_samples() {
    let mat = material();
    let k0 = T * SQRT_2 / 3.0;
    let moments = [0.75, 1.0, 1.25].map(|x| {
        let k = x * k0;
        let a = (k / T).powi(2);
        let stress = |u| normal_stress(&mat, 2, k * u);
        let moment = T * integral(|p| {
            let s = p.sin();
            let offset = a * s.powi(3);
            s * stress(s - offset) - offset * stress(s)
        });
        assert_close(moment / (PI * E * T * k0), x - x.powi(3) / 3.0);
        moment
    });
    assert!(moments[1] > moments[0] && moments[1] > moments[2]);
}
