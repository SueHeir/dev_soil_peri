use soil_peri_corr::NeoHookean;
use std::f64::consts::LN_2;

const MATERIAL: NeoHookean = NeoHookean {
    lambda: 3.0 / LN_2,
    mu: 1.0,
};

type Matrix = [[f64; 3]; 3];

fn diag(x: f64, y: f64, z: f64) -> Matrix {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]
}

fn stress(f: Matrix) -> Matrix {
    let p = MATERIAL.pk1(&f).expect("expected PK1 stress");
    assert!(
        p.iter().flatten().all(|v| v.is_finite()),
        "F={f:?}, P={p:?}"
    );
    p
}

fn check_load(f: Matrix) {
    let p = stress(f);
    let expected = diag(3.0, 3.0, 3.0);
    for (actual, target) in p.iter().flatten().zip(expected.iter().flatten()) {
        assert!((actual - target).abs() <= 1e-12, "F={f:?}, P={p:?}");
    }
}

#[test]
fn equal_dead_load_admits_anisotropic_and_isotropic_stretches() {
    for f in [
        diag(2.0, 1.0, 1.0),
        diag(1.0, 2.0, 1.0),
        diag(1.0, 1.0, 2.0),
    ] {
        check_load(f);
    }

    let n = [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];
    let mut f = diag(1.0, 1.0, 1.0);
    for (i, row) in f.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry += n[i] * n[j];
        }
    }
    check_load(f);

    let residual = |s| stress(diag(s, s, s))[0][0] - 3.0;
    let (mut lo, mut hi) = (1.0, 2.0);
    assert!(residual(lo) < 0.0 && residual(hi) > 0.0);
    for _ in 0..55 {
        let mid = (lo + hi) / 2.0;
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = (lo + hi) / 2.0;
    assert!((s - 1.2796193444069592).abs() <= 1e-12, "s={s}");
    check_load(diag(s, s, s));
}

#[test]
fn anisotropic_dead_load_potential_has_a_directional_saddle() {
    for (sign, expected) in [(-1.0, -2.0), (1.0, -2.0 + 12.0 / LN_2)] {
        let potential = |t: f64| {
            let f = diag(1.0 + t, 1.0 + sign * t, 2.0);
            let energy = MATERIAL.energy(&f).expect("expected strain energy");
            assert!(energy.is_finite(), "F={f:?}, energy={energy}");
            energy - 3.0 * (f[0][0] + f[1][1] + f[2][2])
        };
        let center = potential(0.0);
        let second = |h: f64| (potential(h) - 2.0 * center + potential(-h)) / (h * h);
        let h = 0.001;
        let curvature = (4.0 * second(h / 2.0) - second(h)) / 3.0;
        assert!(
            (curvature - expected).abs() <= 1e-7,
            "H=diag(1,{sign},0): curvature={curvature}, expected={expected}"
        );
    }
}
