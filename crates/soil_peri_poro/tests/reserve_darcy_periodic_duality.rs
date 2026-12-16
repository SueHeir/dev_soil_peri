use soil_peri_poro::{darcy::flux_divergence, fixed_stress::DenseLu};

const N: usize = 9;
const FREE: usize = N - 1;
type Cell = [[f64; 2]; N];
type Tensor = [[f64; 2]; 2];

fn node(x: usize, y: usize) -> usize {
    x % 3 + 3 * (y % 3)
}

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn bonds(g: &Cell, i: usize, u: &[f64; N], e: [f64; 2]) -> [(f64, f64, f64, f64); 4] {
    let (x, y) = (i % 3, i / 3);
    let west = node(x + 2, y);
    let south = node(x, y + 2);
    // Wrap the corrector index, not the signed step of the imposed gradient.
    [
        (g[i][0], u[node(x + 1, y)] + e[0], 1.0, 1.0),
        (g[i][1], u[node(x, y + 1)] + e[1], 1.0, 1.0),
        (g[west][0], u[west] - e[0], 1.0, 1.0),
        (g[south][1], u[south] - e[1], 1.0, 1.0),
    ]
}

fn effective(g: &Cell) -> Tensor {
    let mut matrix = vec![0.0; FREE * FREE];
    for j in 1..N {
        let mut basis = [0.0; N];
        basis[j] = 1.0;
        for i in 1..N {
            matrix[(i - 1) * FREE + (j - 1)] =
                flux_divergence(basis[i], &bonds(g, i, &basis, [0.0; 2]));
        }
    }
    let lu = DenseLu::factor(FREE, matrix);
    let mut k = [[0.0; 2]; 2];
    for (col, e) in [[1.0, 0.0], [0.0, 1.0]].into_iter().enumerate() {
        let rhs: [f64; FREE] =
            std::array::from_fn(|row| -flux_divergence(0.0, &bonds(g, row + 1, &[0.0; N], e)));
        let mut u = [0.0; N];
        lu.solve_with_scratch(&rhs, &mut [0.0; FREE], &mut u[1..]);
        assert!(u.iter().all(|v| v.is_finite()));
        for i in 0..N {
            let family = bonds(g, i, &u, e);
            close(flux_divergence(u[i], &family), 0.0);
            for axis in 0..2 {
                k[axis][col] += flux_divergence(u[i], &[family[axis]]) / N as f64;
            }
        }
    }
    assert!(k.iter().flatten().all(|v| v.is_finite()));
    k
}

fn check_spd(k: Tensor) -> f64 {
    close(k[0][1], k[1][0]);
    let det = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    assert!(k[0][0] > 0.0 && det.is_finite() && det > 0.0, "{k:?}");
    det
}

#[test]
fn layers_conduct_in_series_across_and_in_parallel_along() {
    let layers = std::array::from_fn(|i| [[1.0, 2.0, 4.0][i % 3]; 2]);
    let k = effective(&layers);
    close(k[0][0], 12.0 / 7.0);
    close(k[1][1], 7.0 / 3.0);
    close(k[0][1], 0.0);
    close(k[1][0], 0.0);
}

#[test]
fn reciprocal_crossing_bonds_obey_planar_current_stream_duality() {
    let primal: Cell = std::array::from_fn(|i| {
        let (x, y) = (i % 3, i / 3);
        [
            1.0 + ((x + 2 * y) % 3) as f64,
            1.0 + ((2 * x + y + 1) % 4) as f64,
        ]
    });
    let dual = std::array::from_fn(|i| {
        let (x, y) = (i % 3, i / 3);
        [
            1.0 / primal[node(x + 1, y)][1],
            1.0 / primal[node(x, y + 1)][0],
        ]
    });
    let k = effective(&primal);
    let kd = effective(&dual);
    let det = check_spd(k);
    check_spd(kd);
    for row in 0..2 {
        for col in 0..2 {
            close(kd[row][col], k[row][col] / det);
        }
    }
}
