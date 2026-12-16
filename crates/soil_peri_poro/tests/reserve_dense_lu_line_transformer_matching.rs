use soil_peri_poro::fixed_stress::DenseLu;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, FRAC_PI_6, SQRT_2};

const ANGLES: [f64; 6] = [
    0.0,
    FRAC_PI_6,
    FRAC_PI_4,
    FRAC_PI_3,
    FRAC_PI_2,
    2.0 * FRAC_PI_3,
];

fn solve_line(impedances: &[f64], theta: f64) -> (f64, [f64; 2]) {
    let (s, c) = theta.sin_cos();
    // Each half of the solution is ordered V0, I0, ..., Vn, In.
    let m = 2 * (impedances.len() + 1);
    let dim = 2 * m;
    let mut a = vec![0.0; dim * dim];
    let mut put = |row: usize, col: usize, re: f64, im: f64| {
        a[row * dim + col] = re;
        a[row * dim + m + col] = -im;
        a[(m + row) * dim + col] = im;
        a[(m + row) * dim + m + col] = re;
    };

    put(0, 0, 1.0, 0.0);
    put(0, 1, 1.0, 0.0);
    for (j, &z) in impedances.iter().enumerate() {
        let left = 2 * j;
        let right = left + 2;
        let row = left + 1;
        put(row, left, 1.0, 0.0);
        put(row, right, -c, 0.0);
        put(row, right + 1, 0.0, -z * s);
        put(row + 1, left + 1, 1.0, 0.0);
        put(row + 1, right, 0.0, -s / z);
        put(row + 1, right + 1, -c, 0.0);
    }
    put(m - 1, m - 2, 1.0, 0.0);
    put(m - 1, m - 1, -4.0, 0.0);

    let mut rhs = vec![0.0; dim];
    rhs[0] = 2.0;
    let mut scratch = vec![0.0; dim];
    let mut x = vec![0.0; dim];
    DenseLu::factor(dim, a).solve_with_scratch(&rhs, &mut scratch, &mut x);

    let reflected = (x[0] - 1.0).powi(2) + x[m].powi(2);
    (reflected, [x[m - 2], x[dim - 2]])
}

fn check(theta: f64, quantity: &str, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "{quantity} at theta={theta}: got {actual}, expected {expected}, absolute error {error}"
    );
}

// For [p,q]^T = M [4,1]^T, the source gives Vn = 8/(p+q)
// and V0-1 = (p-q)/(p+q). M(Z) = [[c,iZs],[is/Z,c]].
#[test]
fn single_section_matching() {
    // M(2) gives p-q = 3c, p+q = 5c+4is, with |p+q|² = 16+9c².
    for theta in ANGLES {
        let (r, [re, im]) = solve_line(&[2.0], theta);
        let numerator = 9.0 * theta.cos().powi(2);
        check(theta, "R", r, numerator / (16.0 + numerator));
        check(theta, "power", r + (re * re + im * im) / 4.0, 1.0);
        if theta == FRAC_PI_2 {
            check(theta, "Re Vn", re, 0.0);
            check(theta, "Im Vn", im, -2.0);
        }
    }
}

#[test]
fn two_section_matching() {
    // M(√2) M(2√2) has diagonal c²-s²/2, c²-2s² and off-diagonals
    // 3i√2cs, 3ics/(2√2). Thus p-q = 3c² and p+q = 5c²-4s²+6i√2cs,
    // whose squared magnitude is 16+9c⁴.
    for theta in ANGLES {
        let (r, [re, im]) = solve_line(&[SQRT_2, 2.0 * SQRT_2], theta);
        let numerator = 9.0 * theta.cos().powi(4);
        check(theta, "R", r, numerator / (16.0 + numerator));
        check(theta, "power", r + (re * re + im * im) / 4.0, 1.0);
        if theta == FRAC_PI_2 {
            check(theta, "Re Vn", re, -2.0);
            check(theta, "Im Vn", im, 0.0);
        }
    }
}
