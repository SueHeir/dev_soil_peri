use soil_peri_poro::fixed_stress::DenseLu;

// Simply supported unit-load flexibilities at x=1,3 and unpropped sag.
const DIRECT: f64 = 3.0 / 4.0;
const CROSS: f64 = 7.0 / 12.0;
const SAG: f64 = 19.0 / 8.0;

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10,
        "got {actual}, expected {expected}"
    );
}

fn cubic(x: f64) -> f64 {
    x.max(0.0).powi(3) / 6.0
}

fn displacement_row(x: f64) -> [f64; 4] {
    [x, -cubic(x), -cubic(x - 1.0), -cubic(x - 3.0)]
}

fn solve(first_settlement: Option<f64>) -> [f64; 4] {
    let (first_row, first_rhs) = match first_settlement {
        Some(s) => (displacement_row(1.0), s - 1.0 / 24.0),
        None => ([0.0, 0.0, 1.0, 0.0], 0.0),
    };
    // Columns: C, R0, R1, R3. Rows: y(4), y''(4), first prop, y(3).
    let rows = [
        displacement_row(4.0),
        [0.0, -4.0, -3.0, -1.0],
        first_row,
        displacement_row(3.0),
    ];
    let rhs = [-256.0 / 24.0, -8.0, first_rhs, -81.0 / 24.0];
    let mut solution = [f64::NAN; 4];
    DenseLu::factor(4, rows.concat()).solve_with_scratch(&rhs, &mut [0.0; 4], &mut solution);
    assert!(solution.iter().all(|v| v.is_finite()));
    solution
}

fn deflection([c, r0, r1, r3]: [f64; 4], x: f64) -> f64 {
    x.powi(4) / 24.0 + c * x - r0 * cubic(x) - r1 * cubic(x - 1.0) - r3 * cubic(x - 3.0)
}

#[test]
fn level_props_balance_reactions_and_work() {
    let beam = solve(Some(0.0));
    let [_, r0, r1, r3] = beam;
    let r4 = 4.0 - r0 - r1 - r3;
    let prop = SAG / (DIRECT + CROSS);
    let end = 2.0 - prop;
    close(prop, 57.0 / 32.0);
    close(end, 7.0 / 32.0);
    close(r1, prop);
    close(r3, prop);
    close(r0, end);
    close(r4, end);

    let node = (3.0_f64 / 5.0).sqrt();
    let mut bending = 0.0;
    let mut work = 0.0;
    for (a, b) in [(0.0, 1.0), (1.0, 3.0), (3.0, 4.0)] {
        let half = (b - a) / 2.0;
        for (t, w) in [(-node, 5.0 / 9.0), (0.0, 8.0 / 9.0), (node, 5.0 / 9.0)] {
            let x = (a + b) / 2.0 + half * t;
            let curvature =
                x * x / 2.0 - r0 * x - r1 * (x - 1.0).max(0.0) - r3 * (x - 3.0).max(0.0);
            bending += half * w * curvature.powi(2);
            work += half * w * deflection(beam, x);
        }
    }
    close(bending, work);
}

#[test]
fn settling_prop_lifts_off_before_three_quarters() {
    let (mut lo, mut hi) = (0.0, 1.0);
    assert!(solve(Some(lo))[2] > 0.0 && solve(Some(hi))[2] < 0.0);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if solve(Some(mid))[2] > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = (lo + hi) / 2.0;
    let remaining = SAG / DIRECT;
    let lift = SAG - CROSS * remaining;
    close(lift, 19.0 / 36.0);
    close(root, lift);
    close(solve(Some(root))[2], 0.0);

    let s = 3.0 / 4.0;
    assert!(
        solve(Some(s))[2] < 0.0,
        "two-prop solution requires tension"
    );
    let released = solve(None);
    close(released[2], 0.0);
    close(released[3], 19.0 / 6.0);
    close(deflection(released, 3.0), 0.0);
    let clearance = s - deflection(released, 1.0);
    assert!(clearance > 0.0);
    close(clearance, s - 19.0 / 36.0);
}
