use soil_peri_poro::fixed_stress::DenseLu;

#[track_caller]
fn check(actual: f64, expected: f64, i: usize, j: usize) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "({i}, {j}): expected {expected}, got {actual}"
    );
}

#[test]
fn fano_unit_line_readings_recover_point_weights() {
    let mut incidence = vec![0.0; 49];
    for line in 0..7 {
        for offset in [0, 1, 3] {
            incidence[7 * line + (line + offset) % 7] = 1.0;
        }
    }
    let lu = DenseLu::factor(7, incidence);
    let mut scratch = [0.0; 7];
    let mut weights = [0.0; 7];
    for line in 0..7 {
        let mut readings = [0.0; 7];
        readings[line] = 1.0;
        lu.solve_with_scratch(&readings, &mut scratch, &mut weights);

        // Every other line intersects this one once, so its reading is 1/3 - 2/6.
        for (point, &weight) in weights.iter().enumerate() {
            let expected = match (point + 7 - line) % 7 {
                0 | 1 | 3 => 1.0 / 3.0,
                _ => -1.0 / 6.0,
            };
            check(weight, expected, line, point);
        }
        check(weights.iter().sum(), 1.0 / 3.0, line, 7);
    }
}

#[test]
fn heawood_pair_voltage_drops_and_foster_sum() {
    let incident = |point: usize, line: usize| {
        ((point + 1) & (line - 6))
            .count_ones()
            .is_multiple_of(2)
    };
    let mut reduced = vec![0.0; 13 * 13];
    for point in 0..7 {
        for line in 7..14 {
            if !incident(point, line) {
                continue;
            }
            let l = line - 1;
            reduced[13 * l + l] += 1.0;
            if point != 0 {
                let p = point - 1;
                reduced[13 * p + p] += 1.0;
                reduced[13 * p + l] -= 1.0;
                reduced[13 * l + p] -= 1.0;
            }
        }
    }
    let lu = DenseLu::factor(13, reduced);
    let mut scratch = [0.0; 13];
    let mut voltage = [0.0; 14];
    let mut counts = [0; 3];
    let mut edge_sum = 0.0;
    for source in 0..14 {
        for sink in source + 1..14 {
            let mut rhs = [0.0; 13];
            if source != 0 {
                rhs[source - 1] = 1.0;
            }
            rhs[sink - 1] = -1.0;
            lu.solve_with_scratch(&rhs, &mut scratch, &mut voltage[1..]);
            let drop = voltage[source] - voltage[sink];
            let expected = if sink < 7 || source >= 7 {
                counts[1] += 1;
                6.0 / 7.0
            } else if incident(source, sink) {
                counts[0] += 1;
                edge_sum += drop;
                13.0 / 21.0
            } else {
                counts[2] += 1;
                19.0 / 21.0
            };
            check(drop, expected, source, sink);
        }
    }
    assert_eq!(counts, [21, 42, 28]);
    check(edge_sum, 13.0, 0, 14);
}
