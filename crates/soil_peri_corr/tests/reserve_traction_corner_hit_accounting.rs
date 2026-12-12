use soil_core::Real;
use soil_peri_corr::traction::{apply_traction_layers, TractionLayer, TractionSide};

const NLOCAL: usize = 4;
const POSITIONS: [[f64; 3]; 5] = [
    [0.0, 10.0, 1.0], // corner
    [1.0, 5.0, 1.0],  // low x only
    [3.0, 7.0, 1.0],  // high y only
    [3.0, 5.0, 1.0],  // miss
    [0.0, 10.0, 1.0], // ghost at the corner
];
const VOLUMES: [f64; 5] = [0.5, 2.0, 3.0, 4.0, 5.0];
const PRELOAD: [[Real; 3]; 5] = [
    [1.0, -2.0, 3.0],
    [-4.0, 5.0, 6.0],
    [7.0, 8.0, -9.0],
    [10.0, -11.0, 12.0],
    [-13.0, 14.0, 15.0],
];

fn layers() -> [TractionLayer; 2] {
    [
        TractionLayer::new(0, TractionSide::Low, 0.0, 2.0, [8.0, -4.0, 12.0]),
        TractionLayer::new(1, TractionSide::High, 10.0, 4.0, [-8.0, 20.0, 4.0]),
    ]
}

fn check_load(
    layers: [TractionLayer; 2],
    scale: f64,
    increments: [[Real; 3]; 3],
    expected_net: [f64; 3],
) {
    let mut force = PRELOAD;
    let (hits, net) =
        apply_traction_layers(&mut force, &POSITIONS, &VOLUMES, NLOCAL, &layers, scale);

    assert_eq!(hits, 4);
    assert_eq!(net, expected_net);
    for (i, expected) in increments.iter().enumerate() {
        let actual = std::array::from_fn(|c| force[i][c] - PRELOAD[i][c]);
        assert_eq!(&actual, expected, "increment at local point {i}");
    }
    assert_eq!(force[3], PRELOAD[3], "local miss");
    assert_eq!(force[NLOCAL], PRELOAD[NLOCAL], "corner ghost");
}

#[test]
fn corner_counts_twice_in_four_hits_on_three_local_points() {
    // Scaled densities are [6, -3, 9] and [-3, 7.5, 1.5] before volume weighting.
    check_load(
        layers(),
        1.5,
        [[1.5, 2.25, 5.25], [12.0, -6.0, 18.0], [-9.0, 22.5, 4.5]],
        [4.5, 18.75, 27.75],
    );
}

#[test]
fn reversed_layers_with_negative_scale_reverse_increments_and_net() {
    let [x, y] = layers();
    check_load(
        [y, x],
        -1.5,
        [
            [-1.5, -2.25, -5.25],
            [-12.0, 6.0, -18.0],
            [9.0, -22.5, -4.5],
        ],
        [-4.5, -18.75, -27.75],
    );
}
