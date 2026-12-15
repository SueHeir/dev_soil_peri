use soil_peri_corr::Orthotropic;
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

fn shear(material: &Orthotropic, gamma_x: f64, gamma_y: f64) -> [f64; 2] {
    let e13 = gamma_x / 2.0;
    let e23 = gamma_y / 2.0;
    let strain = [[0.0, 0.0, e13], [0.0, 0.0, e23], [e13, e23, 0.0]];
    let stress = material
        .pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("valid Cartesian axes");
    assert!(stress.iter().flatten().all(|v| v.is_finite()));
    [stress[0][2], stress[1][2]]
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn warped_orthotropic_ellipse_has_free_boundary_and_exact_torque() {
    let material = Orthotropic::from_engineering(20.0, 24.0, 30.0, 0.0, 0.0, 0.0, 5.0, 8.0, 3.0)
        .expect("valid orthotropic constants");
    let t = 0.01;
    let tau = |x: f64, y: f64| shear(&material, -6.0 * t * y / 5.0, 4.0 * t * x / 5.0);

    for a in [-1.0, 1.0] {
        for b in [-1.0, 1.0] {
            for (x, y) in [(1.2 * a, 0.8 * b), (1.6 * a, 0.6 * b)] {
                let [tx, ty] = tau(x, y);
                assert_close(tx * x / 4.0 + ty * y, 0.0);
            }
        }
    }

    let mut torque = 0.0;
    for (x, y) in [
        (SQRT_2, 0.0),
        (-SQRT_2, 0.0),
        (0.0, FRAC_1_SQRT_2),
        (0.0, -FRAC_1_SQRT_2),
    ] {
        let [tx, ty] = tau(x, y);
        torque += (2.0 * PI / 4.0) * (x * ty - y * tx);
    }
    assert_close(torque, 48.0 * PI * t / 5.0);
}

#[test]
fn warped_isotropic_equilateral_triangle_has_free_edges_and_exact_torque() {
    let g = 4.0;
    let material = Orthotropic::from_engineering(10.0, 10.0, 10.0, 0.25, 0.25, 0.25, g, g, g)
        .expect("valid isotropic constants");
    let t = -0.02;
    let tau = |x: f64, y: f64| shear(&material, t * (-y - x * y), t * (x - (x * x - y * y) / 2.0));

    let root3 = 3.0_f64.sqrt();
    let vertices: [(f64, f64); 3] = [(2.0, 0.0), (-1.0, root3), (-1.0, -root3)];
    for i in 0..3 {
        let (ax, ay) = vertices[i];
        let (bx, by) = vertices[(i + 1) % 3];
        let (dx, dy) = (bx - ax, by - ay);
        let length = dx.hypot(dy);
        for u in [0.25, 0.5, 0.75] {
            let [tx, ty] = tau(ax + u * dx, ay + u * dy);
            assert_close((tx * dy - ty * dx) / length, 0.0);
        }
    }

    let moment = |x, y| {
        let [tx, ty] = tau(x, y);
        x * ty - y * tx
    };
    let mut mean = -9.0 / 16.0 * moment(0.0, 0.0);
    for (x, y) in vertices {
        mean += 25.0 / 48.0 * moment(2.0 * x / 5.0, 2.0 * y / 5.0);
    }
    let area = 3.0 * root3;
    assert_close(area * mean, area * 3.0 * g * t / 5.0);
}
