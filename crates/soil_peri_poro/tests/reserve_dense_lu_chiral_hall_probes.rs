use soil_peri_poro::fixed_stress::DenseLu;
use std::array::from_fn;

const G: f64 = 3.0;
type Operator = [[f64; 6]; 6];

fn forward(t: f64) -> Operator {
    let mut p = [[0.0; 6]; 6];
    p[0][5] = 1.0;
    p[1][0] = 1.0;
    p[2][1] = t;
    p[2][4] = 1.0 - t;
    p[3][2] = 1.0;
    p[4][3] = 1.0;
    p[5][1] = 1.0 - t;
    p[5][4] = t;
    from_fn(|i| from_fn(|j| G * (f64::from(i == j) - p[i][j])))
}

fn grounded(op: &Operator, ground: usize) -> impl Fn(usize, usize) -> [f64; 6] {
    let free: [usize; 5] = from_fn(|i| if i < ground { i } else { i + 1 });
    let mut matrix = Vec::with_capacity(25);
    for i in free {
        matrix.extend(free.map(|j| op[i][j]));
    }
    let lu = DenseLu::factor(5, matrix);
    move |a, b| {
        let rhs = free.map(|i| f64::from(i == a) - f64::from(i == b));
        let mut x = [0.0; 5];
        lu.solve_with_scratch(&rhs, &mut [0.0; 5], &mut x);
        let mut v = [0.0; 6];
        for (i, value) in free.into_iter().zip(x) {
            v[i] = value;
        }
        v
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "got {actual}, expected {expected}"
    );
}

#[test]
fn forward_hall_longitudinal_and_source_drops_recover_drain_current() {
    for t in [1.0, 2.0 / 3.0, 1.0 / 4.0] {
        let op = forward(t);
        let v = grounded(&op, 3)(0, 3);
        close(v[1] - v[5], 1.0 / G);
        close(v[1] - v[2], (1.0 - t) / (G * t));
        close(v[0] - v[3], 1.0 / (G * t));
        let drain = op[3].iter().zip(v).map(|(k, u)| k * u).sum();
        close(drain, -1.0);
    }
}

#[test]
fn disjoint_probes_obey_onsager_casimir_only_with_field_reversal_in_general() {
    let op = forward(3.0 / 5.0);
    let transpose: Operator = from_fn(|i| from_fn(|j| op[j][i]));
    let plus = grounded(&op, 3);
    let minus = grounded(&transpose, 1);
    let pairs = (0..6).flat_map(|a| (0..6).filter(move |&b| b != a).map(move |b| (a, b)));
    let responses: Vec<_> = pairs
        .map(|(a, b)| (a, b, plus(a, b), minus(a, b)))
        .collect();
    let mut checked = 0;
    for &(a, b, v, _) in &responses {
        for &(c, d, _, w) in &responses {
            if a == c || a == d || b == c || b == d {
                continue;
            }
            let direct = v[c] - v[d];
            let reciprocal = w[a] - w[b];
            assert!(
                (direct - reciprocal).abs() < 1e-12,
                "R_{a}{b},{c}{d}(+) = {direct}, R_{c}{d},{a}{b}(-) = {reciprocal}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 360);

    let v = plus(0, 3);
    let w = plus(1, 5);
    close((v[1] - v[5]) - (w[0] - w[3]), 2.0 / G);
}
