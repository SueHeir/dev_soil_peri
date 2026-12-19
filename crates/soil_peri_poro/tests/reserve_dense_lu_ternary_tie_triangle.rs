use soil_peri_poro::fixed_stress::DenseLu;

const TOL: f64 = 1e-11;
type Vector = [f64; 3];
const BULK: Vector = [0.4, 0.35, 0.25];

#[derive(Clone, Copy)]
struct Phase {
    name: &'static str,
    sixths: [i32; 3],
    energy: f64,
}

impl Phase {
    fn composition(self) -> Vector {
        self.sixths.map(|x| f64::from(x) / 6.0)
    }
}

fn phases() -> Vec<Phase> {
    [
        ("A", [6, 0, 0], 0.0),
        ("B", [0, 6, 0], 0.0),
        ("C", [0, 0, 6], 0.0),
        ("AB", [3, 3, 0], -1.0),
        ("AC", [3, 0, 3], -1.0),
        ("BC", [0, 3, 3], -1.0),
    ]
    .map(|(name, sixths, energy)| Phase {
        name,
        sixths,
        energy,
    })
    .to_vec()
}

fn determinant([[a, b, c], [d, e, f], [g, h, i]]: [[i32; 3]; 3]) -> i32 {
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

fn solve(rows: [Vector; 3], rhs: Vector) -> Vector {
    let lu = DenseLu::factor(3, rows.into_iter().flatten().collect());
    let mut result = [f64::NAN; 3];
    lu.solve_with_scratch(&rhs, &mut [0.0; 3], &mut result);
    assert!(result.iter().all(|x| x.is_finite()));
    for (row, target) in rows.into_iter().zip(rhs) {
        close(dot(row, result), target);
    }
    result
}

#[derive(Debug)]
struct Tie {
    names: [&'static str; 3],
    fractions: Vector,
    mu: Vector,
    energy: f64,
}

impl Tie {
    fn check(&self, names: [&str; 3], fractions: Vector, mu: Vector, energy: f64) {
        assert_eq!(self.names, names);
        for (actual, expected) in self
            .fractions
            .into_iter()
            .zip(fractions)
            .chain(self.mu.into_iter().zip(mu))
        {
            close(actual, expected);
        }
        close(self.energy, energy);
    }
}

fn stable(phases: &[Phase], bulk: Vector) -> Vec<Tie> {
    let mut ties = Vec::new();
    for i in 0..phases.len() {
        for j in i + 1..phases.len() {
            for k in j + 1..phases.len() {
                let triple = [phases[i], phases[j], phases[k]];
                if determinant(triple.map(|p| p.sixths)) == 0 {
                    continue;
                }
                let vt = triple.map(Phase::composition);
                let v = std::array::from_fn(|axis| vt.map(|column| column[axis]));
                let g = triple.map(|p| p.energy);
                let fractions = solve(v, bulk);
                let mu = solve(vt, g);
                close(fractions.iter().sum(), 1.0);
                let energy = dot(fractions, g);
                close(energy, dot(mu, bulk));
                if fractions.iter().all(|&x| x >= 0.0)
                    && phases
                        .iter()
                        .all(|p| dot(mu, p.composition()) <= p.energy + TOL)
                {
                    ties.push(Tie {
                        names: triple.map(|p| p.name),
                        fractions,
                        mu,
                        energy,
                    });
                }
            }
        }
    }
    ties
}

#[test]
fn bulk_selects_midpoint_or_corner_triangle() {
    let phases = phases();
    let central = stable(&phases, BULK);
    assert_eq!(central.len(), 1, "{central:?}");
    central[0].check(["AB", "AC", "BC"], [0.5, 0.3, 0.2], [-1.0; 3], -1.0);

    let corner = stable(&phases, [0.6, 0.25, 0.15]);
    assert_eq!(corner.len(), 1, "{corner:?}");
    corner[0].check(["A", "AB", "AC"], [0.2, 0.5, 0.3], [0.0, -2.0, -2.0], -0.8);
}

#[test]
fn centroid_energy_crossing_preserves_bulk_at_coexistence() {
    let mut phases = phases();
    phases.push(Phase {
        name: "M",
        sixths: [2; 3],
        energy: -1.0,
    });
    let at = |p: f64| {
        let mut shifted = phases.clone();
        shifted.last_mut().unwrap().energy += p;
        stable(&shifted, BULK)
    };
    let low = at(-0.25);
    assert_eq!(low.len(), 1, "{low:?}");
    low[0].check(
        ["AB", "AC", "M"],
        [0.3, 0.1, 0.6],
        [-0.25, -1.75, -1.75],
        -1.15,
    );
    let high = at(0.25);
    assert_eq!(high.len(), 1, "{high:?}");
    high[0].check(["AB", "AC", "BC"], [0.5, 0.3, 0.2], [-1.0; 3], -1.0);

    let ties = at(0.0);
    assert_eq!(ties.len(), 2, "{ties:?}");
    ties[0].check(["AB", "AC", "BC"], [0.5, 0.3, 0.2], [-1.0; 3], -1.0);
    ties[1].check(["AB", "AC", "M"], [0.3, 0.1, 0.6], [-1.0; 3], -1.0);

    let mut mixture = [0.0; 7];
    for tie in &ties {
        for (name, fraction) in tie.names.into_iter().zip(tie.fractions) {
            let index = phases.iter().position(|p| p.name == name).unwrap();
            mixture[index] += 0.5 * fraction;
        }
    }
    assert_eq!(mixture.iter().filter(|&&x| x > 0.0).count(), 4);
    close(mixture.iter().sum(), 1.0);
    let mut composition = [0.0; 3];
    let mut energy = 0.0;
    for ((phase, x), expected) in phases
        .iter()
        .zip(mixture)
        .zip([0.0, 0.0, 0.0, 0.4, 0.2, 0.1, 0.3])
    {
        close(x, expected);
        for (total, component) in composition.iter_mut().zip(phase.composition()) {
            *total += x * component;
        }
        energy += x * phase.energy;
    }
    for (actual, expected) in composition.into_iter().zip(BULK) {
        close(actual, expected);
    }
    close(energy, -1.0);
    close(energy, dot(ties[0].mu, BULK));
}
