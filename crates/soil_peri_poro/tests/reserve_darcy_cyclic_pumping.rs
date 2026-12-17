//! Independent rational oracles: with weighted triangle Laplacian L(c),
//! T_t = I - L(c_t) diag(1/S_t). Solve T_2 T_1 T_0 m = m with sum(m) = 1.
//! Sum c_i (p_i - p_{i+1}) over the three pre-step states m, T_0 m, T_1 T_0 m.

use soil_peri_poro::darcy;

const TOL: f64 = 1e-12;
const NODES: [usize; 3] = [0, 1, 2];

fn close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= TOL,
        "got {actual}, expected {expected}"
    );
}

fn cycle(mass: &mut [f64; 3], rotate: bool) -> [[f64; 3]; 3] {
    NODES.map(|t| {
        let shifted = NODES.map(|i| (i + 3 - t) % 3);
        let storage = shifted.map(|k| [6.0, 8.0, 10.0][k]);
        let c = NODES.map(|i| [1.0, 2.0, 3.0][if rotate { shifted[i] } else { i }]);
        let p = NODES.map(|i| mass[i] / storage[i]);
        let forward = NODES.map(|i| (c[i], p[(i + 1) % 3], 1.0, 1.0));
        let current = NODES.map(|i| -darcy::flux_divergence(p[i], &[forward[i]]));

        *mass = NODES.map(|i| {
            let prev = (i + 2) % 3;
            let family = [forward[i], (c[prev], p[prev], 1.0, 1.0)];
            let div = darcy::flux_divergence(p[i], &family);
            mass[i] + storage[i] * darcy::pressure_rate(storage[i], div, 0.0, 0.0)
        });
        assert!(mass.iter().all(|&m| m.is_finite() && m > 0.0), "{mass:?}");
        close(mass.iter().sum(), 1.0);
        current
    })
}

fn measure(rotate: bool, expected_start: [f64; 3], expected_net: f64) {
    let mut mass = [1.0 / 3.0; 3];
    for _ in 0..32 {
        cycle(&mut mass, rotate);
    }
    let start = mass;
    let currents = cycle(&mut mass, rotate);
    for i in NODES {
        close(start[i], expected_start[i]);
        close(mass[i], start[i]);
        for phase in currents {
            assert!(
                phase[i].is_finite() && phase[i].abs() > TOL,
                "edge {i}: {phase:?}"
            );
        }
        close(currents.iter().map(|phase| phase[i]).sum(), expected_net);
    }
}

#[test]
fn fixed_mobilities_give_transient_flow_but_no_net_circulation() {
    // Closure makes all integrated currents equal to Q. Pressure drops telescope
    // each phase, so fixed resistances give Q * sum_i(1/c_i) = 0.
    measure(false, [3435.0, 3322.0, 2270.0].map(|n| n / 9027.0), 0.0);
}

#[test]
fn co_rotating_mobilities_pump_against_edge_orientation() {
    measure(true, [111.0, 124.0, 75.0].map(|n| n / 310.0), -7.0 / 155.0);
}
