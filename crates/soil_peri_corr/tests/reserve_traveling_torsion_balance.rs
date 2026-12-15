use soil_peri_corr::{tensor::Mat3, NeoHookean};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 5.0,
    mu: 4.0,
};

fn motion(x: f64, y: f64, u: f64) -> ([f64; 2], Mat3) {
    let (s, c) = u.sin().sin_cos();
    let q = [c * x - s * y, s * x + c * y];
    let f = [
        [c, -s, -u.cos() * q[1]],
        [s, c, u.cos() * q[0]],
        [0.0, 0.0, 1.0],
    ];
    (q, f)
}

fn stress(f: &Mat3) -> Mat3 {
    let p = MATERIAL.pk1(f).expect("torsion must admit PK1 stress");
    assert!(p.iter().flatten().all(|v| v.is_finite()));
    p
}

fn divergence(x: f64, y: f64, u: f64) -> [f64; 3] {
    const H: f64 = 0.001;
    let mut div = [0.0; 3];
    for j in 0..3 {
        // At fixed time, a reference Z increment shifts u by the same amount.
        let [mm, m, p, pp] = [-2.0, -1.0, 1.0, 2.0].map(|offset| {
            let mut point = [x, y, u];
            point[j] += offset * H;
            let [x, y, u] = point;
            stress(&motion(x, y, u).1)
        });
        for (i, value) in div.iter_mut().enumerate() {
            *value += (8.0 * (p[i][j] - m[i][j]) - (pp[i][j] - mm[i][j])) / (12.0 * H);
        }
    }
    div
}

#[test]
fn traction_free_wall_and_unit_density_momentum_balance() {
    for u in [0.4, -0.9, 1.7] {
        for (x, y) in [(0.6, 0.8), (-0.8, 0.6)] {
            let ([qx, qy], f) = motion(x, y, u);
            for (i, row) in stress(&f).iter().enumerate() {
                let traction = row[0] * x + row[1] * y;
                assert!(
                    traction.abs() <= 1e-12,
                    "wall traction[{i}]={traction} at ({x},{y},{u})"
                );
            }

            let c2 = u.cos().powi(2);
            let acceleration = [
                4.0 * (u.sin() * qy - c2 * qx),
                4.0 * (-u.sin() * qx - c2 * qy),
                0.0,
            ];
            for (i, actual) in divergence(x, y, u).iter().enumerate() {
                let expected = acceleration[i];
                assert!(
                    (actual - expected).abs() <= 1e-9,
                    "div P[{i}]={actual}, expected {expected} at ({x},{y},{u})"
                );
            }
        }
    }
}

#[test]
fn reference_disk_strain_energy_and_axial_power_flux() {
    let r = FRAC_1_SQRT_2;
    for u in [0.0, 0.7, 2.1] {
        let mut energy = 0.0;
        let mut flux = 0.0;
        for (x, y) in [(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)] {
            let ([qx, qy], f) = motion(x, y, u);
            let w = MATERIAL
                .energy(&f)
                .expect("torsion must admit strain energy");
            assert!(w.is_finite());
            let p = stress(&f);
            let vx = 2.0 * u.cos() * qy;
            let vy = -2.0 * u.cos() * qx;
            energy += (PI / 4.0) * w;
            flux -= (PI / 4.0) * (vx * p[0][2] + vy * p[1][2]);
        }
        let expected = PI * u.cos().powi(2);
        assert!(
            (energy - expected).abs() <= 1e-12,
            "energy={energy} at u={u}"
        );
        assert!(
            (flux - 4.0 * expected).abs() <= 1e-12,
            "flux={flux} at u={u}"
        );
    }
}
