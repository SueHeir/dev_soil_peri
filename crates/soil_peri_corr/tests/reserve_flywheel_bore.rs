use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::PI;

const E: f64 = 10.0;
const NU: f64 = 0.25;
const C: f64 = (1.0 - NU * NU) / (8.0 * E);

fn material() -> Orthotropic {
    Orthotropic::from_engineering(E, E, E, NU, NU, NU, 4.0, 4.0, 4.0).unwrap()
}

fn check_stress(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11,
        "stress {actual}, expected {expected}"
    );
}

fn stress(law: &Orthotropic, radial: f64, hoop: f64) -> (Mat3, Mat3) {
    let axial = -NU * (radial + hoop) / (1.0 - NU);
    let strain = [[radial, 0.0, 0.0], [0.0, hoop, 0.0], [0.0, 0.0, axial]];
    let s = law
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("Cartesian axes define a valid frame");
    assert!(s.iter().flatten().all(|v| v.is_finite()));
    for (i, row) in s.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if i != j || i == 2 {
                check_stress(value, 0.0);
            }
        }
    }
    (strain, s)
}

struct Disk {
    linear: f64,
    inverse: f64,
}

impl Disk {
    fn solve(law: &Orthotropic, a: f64) -> Self {
        // Radial stress from the Ar, B/r and -Cr³ modes scales as 1, r^-2 and r².
        let radial = |du, ratio| stress(law, du, ratio).1[0][0];
        let constant = radial(1.0, 1.0);
        let forcing = radial(-3.0 * C, -C);
        let inverse = if a == 0.0 {
            0.0
        } else {
            forcing * (1.0 - a * a) / (radial(-1.0, 1.0) * (1.0 / (a * a) - 1.0))
        };
        let linear = -(forcing + inverse * radial(-1.0, 1.0)) / constant;
        let disk = Self { linear, inverse };
        check_stress(disk.state(law, 1.0).1[0][0], 0.0);
        if a > 0.0 {
            check_stress(disk.state(law, a).1[0][0], 0.0);
        }
        disk
    }

    fn state(&self, law: &Orthotropic, r: f64) -> (Mat3, Mat3) {
        let b = if r == 0.0 {
            assert_eq!(self.inverse, 0.0);
            0.0
        } else {
            self.inverse / (r * r)
        };
        stress(
            law,
            self.linear - b - 3.0 * C * r * r,
            self.linear + b - C * r * r,
        )
    }
}

#[test]
fn vanishing_bore_doubles_solid_center_hoop_stress() {
    let law = material();
    let center = Disk::solve(&law, 0.0).state(&law, 0.0).1[1][1];
    check_stress(center, 13.0 / 32.0);
    for a in [0.5, 0.25, 0.125] {
        let hoop = Disk::solve(&law, a).state(&law, a).1[1][1];
        check_stress(hoop - 2.0 * center, 3.0 * a * a / 16.0);
    }
}

fn energy(law: &Orthotropic, a: f64) -> f64 {
    const N: usize = 1024;
    let disk = Disk::solve(law, a);
    let h = (1.0 - a) / N as f64;
    let mut sum = 0.0;
    for i in 0..=N {
        let r = a + i as f64 * h;
        let (strain, s) = disk.state(law, r);
        let contraction: f64 = (0..3).map(|j| strain[j][j] * s[j][j]).sum();
        let weight = match i {
            0 | N => 1.0,
            _ if i % 2 == 0 => 2.0,
            _ => 4.0,
        };
        sum += weight * r * contraction;
    }
    PI * h * sum / 3.0
}

#[test]
fn energy_per_added_bore_area_accounts_for_removed_body_load() {
    let law = material();
    let step = 1e-5;
    for a in [0.4_f64, 0.6] {
        let (strain, s) = Disk::solve(&law, a).state(&law, a);
        let displacement = a * strain[1][1];
        let expected = s[1][1].powi(2) / (2.0 * E) - a * displacement;
        let plus = energy(&law, (a * a + step).sqrt());
        let minus = energy(&law, (a * a - step).sqrt());
        let derivative = (plus - minus) / (2.0 * step * PI);
        assert!(
            (derivative - expected).abs() <= 1e-9,
            "a={a}: derivative {derivative}, expected {expected}"
        );
    }
}
