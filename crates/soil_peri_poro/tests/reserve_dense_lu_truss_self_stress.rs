use soil_peri_poro::fixed_stress::DenseLu;

type Vector = [f64; 2];
type Bars = [(Vector, f64); 3];

fn rotate([x, y]: Vector) -> Vector {
    [(3.0 * x - 4.0 * y) / 5.0, (4.0 * x + 3.0 * y) / 5.0]
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn check_displacement([x, y]: Vector, expected: Vector) {
    check((3.0 * x + 4.0 * y) / 5.0, expected[0]);
    check((-4.0 * x + 3.0 * y) / 5.0, expected[1]);
}

fn truss() -> (Bars, DenseLu) {
    let bars = [
        (rotate([-3.0 / 5.0, 4.0 / 5.0]), 25.0),
        (rotate([0.0, 1.0]), 18.0),
        (rotate([3.0 / 5.0, 4.0 / 5.0]), 25.0),
    ];
    let mut stiffness = vec![0.0; 4];
    for (n, k) in bars {
        for i in 0..2 {
            for j in 0..2 {
                stiffness[2 * i + j] += k * n[i] * n[j];
            }
        }
    }
    (bars, DenseLu::factor(2, stiffness))
}

#[test]
fn unit_loads_share_factorization_and_match_compliance_and_work() {
    let (bars, lu) = truss();
    let mut scratch = [0.0; 2];
    let mut u = [0.0; 2];
    for (load, expected) in [
        (rotate([1.0, 0.0]), [1.0 / 18.0, 0.0]),
        (rotate([0.0, 1.0]), [0.0, 1.0 / 50.0]),
    ] {
        lu.solve_with_scratch(&load, &mut scratch, &mut u);
        check_displacement(u, expected);
        let mut energy = 0.0;
        for (n, k) in bars {
            let extension = dot(n, u);
            energy += 0.5 * k * extension * extension;
        }
        check(energy, 0.5 * dot(load, u));
    }
}

#[test]
fn middle_bar_free_length_increment_creates_balanced_self_stress() {
    let (bars, lu) = truss();
    let increments = [0.0, 1.0 / 10.0, 0.0];
    let (middle, k_middle) = bars[1];
    let rhs = middle.map(|component| k_middle * increments[1] * component);
    let mut u = [0.0; 2];
    lu.solve_with_scratch(&rhs, &mut [0.0; 2], &mut u);
    check_displacement(u, [0.0, 9.0 / 250.0]);

    let expected = [18.0 / 25.0, -144.0 / 125.0, 18.0 / 25.0];
    let mut resultant = [0.0; 2];
    let mut energy = 0.0;
    for (i, (n, k)) in bars.into_iter().enumerate() {
        let elastic = dot(n, u) - increments[i];
        let tension = k * elastic;
        check(tension, expected[i]);
        resultant[0] -= tension * n[0];
        resultant[1] -= tension * n[1];
        energy += 0.5 * tension * elastic;
    }
    check(resultant[0], 0.0);
    check(resultant[1], 0.0);
    check(energy, 36.0 / 625.0);
}
