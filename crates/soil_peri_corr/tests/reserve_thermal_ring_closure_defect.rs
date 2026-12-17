use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::TAU;

const E: f64 = 30.0;
const NU: f64 = 0.25;
const D: f64 = 1.0 / 64.0;

fn material() -> Orthotropic {
    Orthotropic::from_engineering(E, E, E, NU, NU, NU, 12.0, 12.0, 12.0).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() < tol,
        "{actual:e} != {expected:e} within {tol:e}"
    );
}

fn stress(law: &Orthotropic, r: f64, xx: f64, yy: f64, xy: f64) -> Mat3 {
    let free = D * r.ln();
    let (exx, eyy) = (xx - free, yy - free);
    let ezz = -NU * (exx + eyy) / (1.0 - NU);
    let strain = [[exx, xy, 0.0], [xy, eyy, 0.0], [0.0, 0.0, ezz]];
    law.pk2_from_strain(&strain, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .unwrap()
}

fn displacement(x: f64, y: f64, theta: f64) -> [f64; 2] {
    let l = x.hypot(y).ln() - 1.0;
    [D * (x * l - y * theta), D * (y * l + x * theta)]
}

#[test]
fn slit_ring_rotates_freely_but_has_a_displacement_jump() {
    let law = material();
    for (x, y) in [(1.2_f64, 0.5_f64), (-0.8, 1.1), (-1.4, -0.7), (0.6, -1.5)] {
        let derivative = |dx: f64, dy: f64| {
            let h = 0.0005;
            let sample = |t: f64| {
                let (a, b) = (x + t * h * dx, y + t * h * dy);
                displacement(a, b, b.atan2(a))
            };
            let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(sample);
            [0, 1].map(|i| (8.0 * (c[i] - b[i]) - (d[i] - a[i])) / (12.0 * h))
        };
        let [ux, vx] = derivative(1.0, 0.0);
        let [uy, vy] = derivative(0.0, 1.0);
        let spin = (vx - uy) / 2.0;
        assert!(spin.abs() > 0.001);
        close(spin, D * y.atan2(x), 1e-13);
        for component in stress(&law, x.hypot(y), ux, vy, (uy + vx) / 2.0)
            .into_iter()
            .flatten()
        {
            close(component, 0.0, 2e-12);
        }
    }

    // The oblique cut starts the branch below every sampled atan2 angle.
    for r in [1.0, 1.5, 2.0] {
        let (x, y): (f64, f64) = (-0.96 * r, -0.28 * r);
        let theta = y.atan2(x);
        let lower = displacement(x, y, theta);
        let upper = displacement(x, y, theta + TAU);
        close(upper[0] - lower[0], -TAU * D * y, 1e-15);
        close(upper[1] - lower[1], TAU * D * x, 1e-15);
    }
}

#[test]
fn intact_ring_has_opposite_rim_hoops_and_zero_cut_resultant() {
    let law = material();
    let response = |r: f64, a: f64, b: f64| {
        let k = (1.0 + NU) * D / 2.0;
        let radial = a - b / (r * r) + k * (r.ln() + 1.0);
        let hoop = a + b / (r * r) + k * r.ln();
        let (c, s) = (0.6, 0.8);
        let t = stress(
            &law,
            r,
            c * c * radial + s * s * hoop,
            s * s * radial + c * c * hoop,
            c * s * (radial - hoop),
        );
        close(t[2][2], 0.0, 1e-13);
        let project =
            |x: f64, y: f64| x * x * t[0][0] + x * y * (t[0][1] + t[1][0]) + y * y * t[1][1];
        (project(c, s), project(-s, c))
    };

    // Remove the common thermal response from each unit mode.
    let [[a1, b1, f1], [a2, b2, f2]] = [1.0, 2.0].map(|r| {
        let base = response(r, 0.0, 0.0).0;
        [
            response(r, 1.0, 0.0).0 - base,
            response(r, 0.0, 1.0).0 - base,
            -base,
        ]
    });
    let det = a1 * b2 - a2 * b1;
    assert!(det.abs() > 1.0);
    let a = (f1 * b2 - f2 * b1) / det;
    let b = (a1 * f2 - a2 * f1) / det;

    for r in [1.0, 2.0] {
        let (radial, hoop) = response(r, a, b);
        close(radial, 0.0, 1e-13);
        let expected =
            E * D / 2.0 * (2.0_f64.ln() / (1.0 - 0.25) * (1.0 + 1.0 / (r * r)) - r.ln() - 1.0);
        close(hoop, expected, 1e-13);
        assert!(if r < 1.5 { hoop > 0.0 } else { hoop < 0.0 });
    }

    let simpson = |pairs: u32| {
        let h = 0.5 / f64::from(pairs);
        let hoop = |r| response(r, a, b).1;
        (0..pairs)
            .map(|i| {
                let r = 1.0 + 2.0 * h * f64::from(i);
                hoop(r) + 4.0 * hoop(r + h) + hoop(r + 2.0 * h)
            })
            .sum::<f64>()
            * h
            / 3.0
    };
    let coarse = simpson(512);
    let fine = simpson(1024);
    close(coarse, fine, 1e-13);
    close(fine, 0.0, 1e-13);
}
