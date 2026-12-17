use soil_peri_corr::NeoHookean;

const INNER_RADII: [f64; 2] = [0.8, 2.0 / 3.0];

fn sector_stresses(r: f64, c: f64) -> (f64, f64) {
    let material = NeoHookean {
        lambda: 3.0,
        mu: 2.0,
    };
    let f = [[1.0 / r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, 1.0]];
    let sigma = material.cauchy(&f).expect("positive unit determinant");

    // Radial equilibrium fixes the incompressible pressure only in this fixture.
    let radial = r * r + 1.0 / (r * r) - c;
    let hoop = (sigma[1][1] - sigma[0][0]) + radial;
    assert!(hoop.is_finite(), "nonfinite hoop stress at r={r}");
    (radial, hoop)
}

fn assert_close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-11,
        "actual={actual}, expected={expected}, error={error}"
    );
}

#[test]
fn free_radial_faces_and_hoop_neutral_radius() {
    for a in INNER_RADII {
        let b = 1.0 / a;
        let c = a * a + b * b;
        let (inner_radial, inner_hoop) = sector_stresses(a, c);
        let (outer_radial, outer_hoop) = sector_stresses(b, c);
        assert_close(inner_radial, 0.0);
        assert_close(outer_radial, 0.0);
        assert!(inner_hoop < 0.0 && outer_hoop > 0.0);

        let (mut lo, mut hi) = (a, b);
        for _ in 0..60 {
            let mid = (lo + hi) / 2.0;
            if sector_stresses(mid, c).1 < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let neutral = (lo + hi) / 2.0;
        assert_close(neutral, ((c + (c * c + 12.0).sqrt()) / 6.0).sqrt());
        assert_close(sector_stresses(neutral, c).1, 0.0);
    }
}

#[test]
fn zero_hoop_force_and_pure_bending_moment() {
    const PANELS: usize = 2048;
    for a in INNER_RADII {
        let b = 1.0 / a;
        let c = a * a + b * b;
        let h = (b - a) / PANELS as f64;
        let (mut force, mut moment) = (0.0, 0.0);
        for i in 0..=PANELS {
            let r = a + i as f64 * h;
            let weight = match i {
                0 | PANELS => 1.0,
                _ if i % 2 == 0 => 2.0,
                _ => 4.0,
            };
            let hoop = sector_stresses(r, c).1;
            force += weight * hoop;
            moment += weight * r * hoop;
        }
        force *= h / 3.0;
        moment *= h / 3.0;
        assert_close(force, 0.0);
        assert!(moment > 0.0);
        assert_close(moment, (b.powi(4) - a.powi(4)) / 4.0 - (b / a).ln());
    }
}
