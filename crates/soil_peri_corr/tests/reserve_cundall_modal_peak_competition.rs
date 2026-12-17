use soil_peri_corr::cundall_relax::{
    cundall_update, kinetic_energy_soa, CundallRelaxConfig, CundallRelaxState,
};
use std::f64::consts::FRAC_1_SQRT_2;

fn assert_ke(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-14,
        "expected KE {expected}, got {actual}"
    );
}

#[test]
fn modal_amplitude_shifts_the_first_global_peak() {
    let cfg = CundallRelaxConfig::default();
    let modes = [
        (0.0, 0.0),
        (FRAC_1_SQRT_2, 1.0),
        (1.0, 0.0),
        (FRAC_1_SQRT_2, -1.0),
    ];
    for (a, trace) in [
        (1.0, &[0.0, 1.5, 1.0][..]),
        (2.0, &[0.0, 3.0, 4.0, 3.0][..]),
    ] {
        let mut state = CundallRelaxState::default();
        for (n, &expected) in trace.iter().enumerate() {
            let (slow, fast) = modes[n];
            let incoming = [[a * slow, fast, 0.0]];
            let mut vel = incoming;
            let ke = kinetic_energy_soa(&vel, &[2.0], 1);
            assert_ke(ke, expected);
            let reset = cundall_update(&mut vel, ke, 1, &cfg, &mut state);
            assert_eq!(reset, n + 1 == trace.len(), "a={a}, n={n}");
            assert_ke(state.last_ke, expected);
            if reset {
                assert_ke(state.last_peak_ke, trace[n - 1]);
                assert_eq!(state.reset_count, 1);
                assert_eq!(vel, [[0.0; 3]]);
            } else {
                assert_eq!(state.reset_count, 0);
                assert_eq!(vel, incoming);
            }
        }
    }
}

#[test]
fn partitions_reset_together_only_on_global_decline() {
    let cfg = CundallRelaxConfig::default();
    let mut states = [CundallRelaxState::default(); 2];
    for (speeds, expected, should_reset) in [
        ([5.0, 0.0], 25.0, false),
        ([4.0, 3.0], 25.0, false),
        ([0.0, 5.0], 25.0, false),
        ([-3.0, 4.0], 25.0, false),
        ([-5.0, 0.0], 25.0, false),
        ([-4.0, -3.0], 25.0, false),
        ([-3.0, -2.0], 13.0, true),
    ] {
        let incoming = speeds.map(|v| [[v, 0.0, 0.0]]);
        let [left, right] = incoming.map(|vel| kinetic_energy_soa(&vel, &[2.0], 1));
        let global_ke = left + right;
        assert_eq!(global_ke, expected);
        for (state, original) in states.iter_mut().zip(incoming) {
            let mut vel = original;
            let reset = cundall_update(&mut vel, global_ke, 1, &cfg, state);
            assert_eq!(reset, should_reset, "speeds={speeds:?}");
            assert_eq!(state.last_ke, expected);
            assert_eq!(state.reset_count, usize::from(should_reset));
            if should_reset {
                assert_eq!(state.last_peak_ke, 25.0);
                assert_eq!(vel, [[0.0; 3]]);
            } else {
                assert_eq!(vel, original);
            }
        }
    }
}
