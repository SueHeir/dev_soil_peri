use soil_peri_poro::fixed_stress::DenseLu;

fn check_inverse<T>(
    labels: &[T],
    loops: fn(&T, &T) -> usize,
    class_counts: [usize; 3],
    d: f64,
    coefficients: [f64; 3],
) {
    let n = labels.len();
    let mut gram = Vec::with_capacity(n * n);
    for a in labels {
        let mut counts = [0; 3];
        for b in labels {
            let l = loops(a, b);
            counts[l - 1] += 1;
            gram.push(d.powi(l as i32));
        }
        assert_eq!(counts, class_counts);
    }

    let lu = DenseLu::factor(n, gram);
    let mut rhs = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    let mut solution = vec![0.0; n];
    for (col, b) in labels.iter().enumerate() {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        lu.solve_with_scratch(&rhs, &mut scratch, &mut solution);
        for (row, a) in labels.iter().enumerate() {
            let l = loops(a, b);
            let expected = coefficients[l - 1];
            let actual = solution[row];
            let error = (actual - expected).abs();
            assert!(
                error.is_finite() && error <= 1e-13,
                "d={d}, ({row}, {col}), L={l}: got {actual}, expected {expected}, error={error:e}"
            );
        }
    }
}

fn relative_cycles(a: &[usize; 3], b: &[usize; 3]) -> usize {
    let mut inverse = [0; 3];
    for (i, &image) in a.iter().enumerate() {
        inverse[image] = i;
    }
    let mut seen = [false; 3];
    let mut cycles = 0;
    for start in 0..3 {
        if !seen[start] {
            cycles += 1;
            let mut i = start;
            while !seen[i] {
                seen[i] = true;
                i = inverse[b[i]];
            }
        }
    }
    cycles
}

#[test]
fn permutation_gram_inverse_matches_unitary_weingarten() {
    let mut permutations = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                permutations.push([i, j, 3 - i - j]);
            }
        }
    }
    assert_eq!(permutations.len(), 6);

    for d in [4.0, 7.0] {
        let denominator = d * (d * d - 1.0) * (d * d - 4.0);
        let coefficients = [2.0, -d, d * d - 2.0].map(|x| x / denominator);
        check_inverse(&permutations, relative_cycles, [2, 3, 1], d, coefficients);
    }
}

type Pairing = [usize; 6];

fn enumerate_pairings(partners: Pairing, pairings: &mut Vec<Pairing>) {
    let Some(i) = partners.iter().position(|&p| p == 6) else {
        pairings.push(partners);
        return;
    };
    for j in i + 1..6 {
        if partners[j] == 6 {
            let mut next = partners;
            next[i] = j;
            next[j] = i;
            enumerate_pairings(next, pairings);
        }
    }
}

fn union_components(a: &Pairing, b: &Pairing) -> usize {
    let mut seen = [false; 6];
    let mut components = 0;
    for start in 0..6 {
        if !seen[start] {
            components += 1;
            let mut i = start;
            while !seen[i] {
                seen[i] = true;
                seen[a[i]] = true;
                i = b[a[i]];
            }
        }
    }
    components
}

#[test]
fn pairing_gram_inverse_matches_orthogonal_weingarten() {
    let mut pairings = Vec::new();
    enumerate_pairings([6; 6], &mut pairings);
    assert_eq!(pairings.len(), 15);

    for d in [4.0, 7.0] {
        let denominator = d * (d - 1.0) * (d - 2.0) * (d + 2.0) * (d + 4.0);
        let coefficients = [2.0, -d - 2.0, d * d + 3.0 * d - 2.0].map(|x| x / denominator);
        check_inverse(&pairings, union_components, [8, 6, 1], d, coefficients);
    }
}
