use soil_peri_poro::darcy::{flux_divergence, pressure_rate};

const RADIUS: i32 = 12;
const CENTER: i32 = RADIUS + 1;
const SIDE: usize = (2 * CENTER + 1) as usize;
type Grid = [[f64; SIDE]; SIDE];

fn index(x: i32) -> usize {
    (x + CENTER) as usize
}

fn sites() -> impl Iterator<Item = (i32, i32)> {
    (-RADIUS..=RADIUS).flat_map(|x| (-RADIUS..=RADIUS).map(move |y| (x, y)))
}

fn run_impulse<const N: usize>(bonds: [(i32, i32, f64); N], check: impl Fn(i32, &Grid)) {
    // The outer ring of both buffers stays at zero.
    let mut current = [[0.0; SIDE]; SIDE];
    let mut next = current;
    current[index(0)][index(0)] = 1.0;

    for n in 1..=10 {
        for (x, y) in sites() {
            let p = current[index(x)][index(y)];
            let family = bonds.map(|(dx, dy, w)| {
                let r = f64::from(dx * dx + dy * dy).sqrt();
                let neighbor = current[index(x + dx)][index(y + dy)];
                (r * w, neighbor, r, 1.0)
            });
            let div = flux_divergence(p, &family);
            let updated = p + pressure_rate(1.0, div, 1.0, 0.0);
            assert!(updated.is_finite(), "step {n}, ({x},{y}): {updated}");
            next[index(x)][index(y)] = updated;
        }
        std::mem::swap(&mut current, &mut next);
        check(n, &current);
    }
}

fn walk_count(n: i32, k: i32) -> i32 {
    if k.abs() > n || (n + k) % 2 != 0 {
        return 0;
    }
    (1..=(n + k) / 2).fold(1, |count, i| count * (n - i + 1) / i)
}

#[test]
fn axial_impulse_matches_independent_diagonal_walks() {
    let w = 0.25;
    let bonds = [(1, 0, w), (-1, 0, w), (0, 1, w), (0, -1, w)];
    run_impulse(bonds, |n, grid| {
        for (x, y) in sites() {
            let paths = walk_count(n, x + y) * walk_count(n, x - y);
            let expected = f64::from(paths) / 4.0_f64.powi(n);
            let actual = grid[index(x)][index(y)];
            assert!(
                (actual - expected).abs() <= 1e-13,
                "step {n}, ({x},{y}): got {actual}, expected {expected}"
            );
        }
    });
}

#[test]
fn lazy_impulse_has_fourth_order_isotropy_and_sixth_order_defect() {
    let a = 1.0 / 9.0;
    let d = 1.0 / 36.0;
    let bonds = [
        (1, 0, a),
        (-1, 0, a),
        (0, 1, a),
        (0, -1, a),
        (1, 1, d),
        (-1, 1, d),
        (1, -1, d),
        (-1, -1, d),
    ];
    run_impulse(bonds, |n, grid| {
        let (mut m40, mut m22, mut m60, mut m42) = (0.0, 0.0, 0.0, 0.0);
        for (x, y) in sites() {
            let p = grid[index(x)][index(y)];
            let x2 = f64::from(x * x);
            let y2 = f64::from(y * y);
            m40 += p * x2 * x2;
            m22 += p * x2 * y2;
            m60 += p * x2 * x2 * x2;
            m42 += p * x2 * x2 * y2;
        }

        let n = f64::from(n);
        let fourth = n * n / 3.0;
        for (name, actual, expected) in [
            ("M40", m40, fourth),
            ("3*M22", 3.0 * m22, fourth),
            ("M40 - 3*M22", m40 - 3.0 * m22, 0.0),
            ("M60 - 5*M42", m60 - 5.0 * m42, -2.0 * n / 9.0),
        ] {
            assert!(
                actual.is_finite() && (actual - expected).abs() <= 2e-10,
                "step {n}, {name}: got {actual}, expected {expected}"
            );
        }
    });
}
