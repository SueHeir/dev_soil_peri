use soil_peri_corr::traction::{apply_traction_layers, TractionLayer, TractionSide};

type Vector = [f64; 3];

const DEPTH: f64 = 2.0;
const AREA: f64 = 3.0;
const WIDTH: f64 = 8.0;
const SHEAR: f64 = 5.0;
const ROW_VOLUME: f64 = AREA * DEPTH / 2.0;
const POSITIONS: [Vector; 4] = [
    [0.5, 0.0, -0.5],
    [1.5, 0.0, 0.5],
    [6.5, 0.0, -0.5],
    [7.5, 0.0, 0.5],
];

fn load<const N: usize>(positions: &[Vector; N], volumes: &[f64; N]) -> [Vector; N] {
    let layers = [
        TractionLayer::new(0, TractionSide::Low, 0.0, DEPTH, [0.0, SHEAR, 0.0]),
        TractionLayer::new(0, TractionSide::High, WIDTH, DEPTH, [0.0, -SHEAR, 0.0]),
    ];
    let mut forces = [[0.0; 3]; N];
    let (count, net) = apply_traction_layers(&mut forces, positions, volumes, N, &layers, 1.0);
    assert_eq!(count, N);
    assert_eq!(net, [0.0; 3]);
    forces.map(|force| force.map(f64::from))
}

fn moment<const N: usize>(positions: &[Vector; N], forces: &[Vector; N]) -> Vector {
    let mut torque = [0.0; 3];
    for (&[x, y, z], &[fx, fy, fz]) in positions.iter().zip(forces) {
        torque[0] += y * fz - z * fy;
        torque[1] += z * fx - x * fz;
        torque[2] += x * fy - y * fx;
    }
    torque
}

#[test]
fn opposing_shear_has_zero_resultant_and_signed_slab_centroid_moment() {
    let forces = load(&POSITIONS, &[ROW_VOLUME; 4]);
    let resultant: Vector = std::array::from_fn(|i| forces.iter().map(|f| f[i]).sum());
    assert_eq!(resultant, [0.0; 3]);

    let separation = (WIDTH - DEPTH / 2.0) - DEPTH / 2.0;
    assert_eq!(
        moment(&POSITIONS, &forces),
        [0.0, 0.0, -separation * SHEAR * AREA]
    );
}

#[test]
fn symmetric_volume_split_preserves_parent_force_and_couple_moment() {
    let original = load(&POSITIONS, &[ROW_VOLUME; 4]);
    let [a, b, c, [x, y, z]] = POSITIONS;
    let split = [a, b, c, [x - 0.25, y, z], [x + 0.25, y, z]];
    let half = ROW_VOLUME / 2.0;
    let forces = load(&split, &[ROW_VOLUME, ROW_VOLUME, ROW_VOLUME, half, half]);

    assert_eq!(&forces[..3], &original[..3]);
    assert_eq!(forces[3], [0.0, -SHEAR * AREA / 4.0, 0.0]);
    assert_eq!(forces[4], forces[3]);
    let combined: Vector = std::array::from_fn(|i| forces[3][i] + forces[4][i]);
    assert_eq!(combined, original[3]);
    assert_eq!(moment(&split, &forces), moment(&POSITIONS, &original));
    assert_eq!(
        moment(&split, &forces),
        [0.0, 0.0, -(WIDTH - DEPTH) * SHEAR * AREA]
    );
}
