use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::PI;

fn isotropic() -> Orthotropic {
    Orthotropic::from_engineering(5.0, 5.0, 5.0, 0.25, 0.25, 0.25, 2.0, 2.0, 2.0)
        .expect("valid isotropic constants")
}

// Cylindrical basis (r, theta, z), with positive z downward.
fn point_stress(material: &Orthotropic, r: f64, z: f64) -> Mat3 {
    let distance = r.hypot(z);
    let d3 = distance.powi(3);
    let d5 = distance.powi(5);
    let h = 1.0 / (distance * (distance + z));
    let t = z / d3 - h / 2.0;
    let rr = t - 3.0 * r * r * z / d5 + r * r * (2.0 * distance + z) * h * h / (2.0 * distance);
    let zz = z / (2.0 * d3) - 3.0 * z.powi(3) / d5;
    let rz = -3.0 * r * z * z / d5;
    let strain =
        [[rr, 0.0, rz], [0.0, t, 0.0], [rz, 0.0, zz]].map(|row| row.map(|v| v / (8.0 * PI)));
    material
        .pk2_from_strain(&strain, [1.0, 2.0, 3.0], [2.0, -1.0, 0.0])
        .expect("independent material axes")
}

#[derive(Default)]
struct Kahan {
    sum: f64,
    correction: f64,
}

impl Kahan {
    fn add(&mut self, value: f64) {
        let adjusted = value - self.correction;
        let next = self.sum + adjusted;
        self.correction = (next - self.sum) - adjusted;
        self.sum = next;
    }
}

fn simpson(end: f64, panels: u32) -> impl Iterator<Item = (f64, f64)> {
    let step = end / f64::from(panels);
    (0..=panels).map(move |i| {
        let weight = if i == 0 || i == panels {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        (f64::from(i) * step, weight * step / 3.0)
    })
}

fn check(component: &str, z: f64, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "{component} at z={z}: got {actual}, expected {expected}, absolute error {error:e}"
    );
}

#[test]
fn unit_disk_center_vertical_influence() {
    let material = isotropic();
    for z in [1.0, 2.0] {
        let mut vertical = Kahan::default();
        for (r, weight) in simpson(1.0, 2048) {
            let stress = point_stress(&material, r, z);
            vertical.add(-stress[2][2] * 2.0 * PI * r * weight);
        }
        let expected = 1.0 - z.powi(3) / (1.0 + z * z).powf(1.5);
        check("disk -S_zz", z, vertical.sum, expected);
    }
}

#[test]
fn rectangle_corner_shear_and_vertical_influence() {
    let material = isotropic();
    let (a, b) = (1.0_f64, 1.5_f64);
    for z in [1.0, 2.0] {
        let mut shear = Kahan::default();
        let mut vertical = Kahan::default();
        for (x, wx) in simpson(a, 512) {
            for (y, wy) in simpson(b, 512) {
                let r = x.hypot(y);
                let stress = point_stress(&material, r, z);
                let xz = if r == 0.0 { 0.0 } else { -stress[0][2] * x / r };
                shear.add(xz * wx * wy);
                vertical.add(-stress[2][2] * wx * wy);
            }
        }
        let d = a.hypot(b).hypot(z);
        let az2 = a * a + z * z;
        let bz2 = b * b + z * z;
        let expected_shear = b * (1.0 / b.hypot(z) - z * z / (az2 * d)) / (2.0 * PI);
        let expected_vertical =
            ((a * b / (z * d)).atan() + a * b * z / d * (1.0 / az2 + 1.0 / bz2)) / (2.0 * PI);
        check("rectangle -S_xz", z, shear.sum, expected_shear);
        check("rectangle -S_zz", z, vertical.sum, expected_vertical);
    }
}
