use soil_peri_corr::{tensor::Mat3, Orthotropic};
use std::f64::consts::PI;

const TOL: f64 = 1e-9;

fn close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= TOL,
        "got {actual}, expected {expected}, error {error}"
    );
}

fn material() -> Orthotropic {
    Orthotropic::from_engineering(12.0, 48.0, 24.0, 0.0, 0.0, 0.0, 3.0, 5.0, 6.0).unwrap()
}

// Integral of sin(a t) cos(b t) over [0, pi].
fn sin_cos(a: i32, b: i32) -> f64 {
    if (a + b) % 2 == 0 {
        0.0
    } else {
        1.0 / f64::from(a + b) + 1.0 / f64::from(a - b)
    }
}

#[derive(Clone, Copy)]
struct Mode(i32, i32);

impl Mode {
    // Hessian coefficients of sin*sin and cos*cos, respectively.
    fn curvatures(self, l: f64) -> [Mat3; 2] {
        let k = f64::from(self.0) / l;
        let n = f64::from(self.1);
        [
            [[-k * k, 0.0, 0.0], [0.0, -n * n, 0.0], [0.0; 3]],
            [[0.0, k * n, 0.0], [k * n, 0.0, 0.0], [0.0; 3]],
        ]
    }
}

fn bending(law: &Orthotropic, l: f64, f: Mode, g: Mode) -> f64 {
    let [fnormal, fshear] = f.curvatures(l);
    let [gnormal, gshear] = g.curvatures(l);
    let stress = |h: &Mat3| {
        law.pk2_from_strain(h, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap()
    };
    let sn = stress(&gnormal);
    let ss = stress(&gshear);
    let contract = |a: Mat3, b: Mat3| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| x * y)
            .sum::<f64>()
    };

    let same = if f.0 == g.0 && f.1 == g.1 {
        PI * PI / 4.0
    } else {
        0.0
    };
    let mixed = |a: Mode, b: Mode| sin_cos(a.0, b.0) * sin_cos(a.1, b.1);
    l / 12.0
        * (same * (contract(fnormal, sn) + contract(fshear, ss))
            + mixed(f, g) * contract(fnormal, ss)
            + mixed(g, f) * contract(fshear, sn))
}

#[test]
fn uniaxial_minimum_exchanges_between_first_two_modes() {
    let law = material();
    for (l, expected_modes) in [(0.9, &[1][..]), (1.0, &[1, 2][..]), (1.1, &[2][..])] {
        let loads = [1, 2, 3].map(|m| {
            let k = f64::from(m) / l;
            let mode = Mode(m, 1);
            let slope_work = k * k * l * PI * PI / 4.0;
            let load = bending(&law, l, mode, mode) / slope_work;
            close(load, k * k + 1.0 + 4.0 / (k * k));
            load
        });
        let minimum = loads.into_iter().fold(f64::INFINITY, f64::min);
        let modes: Vec<_> = (1..=3)
            .filter(|&m| (loads[m - 1] - minimum).abs() <= TOL)
            .collect();
        assert_eq!(modes, expected_modes, "L={l}, loads={loads:?}");
        if l == 1.0 {
            close(loads[0], 6.0);
            close(loads[1], 6.0);
        }
    }
}

fn square_shear_work(f: Mode, g: Mode) -> f64 {
    let xy = |a: Mode, b: Mode| f64::from(a.0 * b.1) * sin_cos(b.0, a.0) * sin_cos(a.1, b.1);
    xy(f, g) + xy(g, f)
}

#[test]
fn square_two_mode_ritz_shear_load() {
    let law = material();
    let modes = [Mode(1, 1), Mode(2, 2)];
    let b = modes.map(|f| modes.map(|g| bending(&law, 1.0, f, g)));
    let g = modes.map(|f| modes.map(|g| square_shear_work(f, g)));
    close(g[0][0], 0.0);
    close(g[1][1], 0.0);
    close(g[0][1], -32.0 / 9.0);
    close(g[1][0], -32.0 / 9.0);
    close(b[0][1], 0.0);
    close(b[1][0], 0.0);
    close(b[0][0], 1.5 * PI * PI);
    close(b[1][1], 24.0 * PI * PI);

    let det = |load: f64| {
        let entry = |i: usize, j: usize| b[i][j] - load * g[i][j];
        let value = entry(0, 0) * entry(1, 1) - entry(0, 1) * entry(1, 0);
        assert!(value.is_finite());
        value
    };
    let (mut lo, mut hi) = (0.0, 25.0);
    assert!(det(lo) > 0.0 && det(hi) < 0.0);
    for _ in 0..55 {
        let mid = (lo + hi) / 2.0;
        if det(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    close((lo + hi) / 2.0, 27.0 * PI * PI / 16.0);
}
