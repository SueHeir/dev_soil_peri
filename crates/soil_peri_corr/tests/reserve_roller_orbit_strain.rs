use soil_peri_corr::{
    roller_symmetry::{
        apply_roller_symmetry_pairs_soa, apply_roller_symmetry_remote_soa,
        pack_partner_positions_soa,
    },
    shape,
};

type Point = [f64; 3];
const CENTER: Point = [3.0, -2.0, 5.0];

fn position(offset: Point) -> Point {
    std::array::from_fn(|i| CENTER[i] + offset[i])
}

fn bond(pos: Point) -> Point {
    std::array::from_fn(|i| pos[i] - CENTER[i])
}

fn check_gradient<const N: usize>(
    reference: [Point; N],
    deformed: [Point; N],
    expected: [[f64; 3]; 3],
) {
    let f = shape::deformation_gradient(
        &reference.map(bond),
        &deformed.map(bond),
        &[1.0; N],
        &[1.0; N],
    )
    .expect("completed reference bonds must span three dimensions");
    for (i, row) in expected.iter().enumerate() {
        for (j, &target) in row.iter().enumerate() {
            let actual = f[i][j];
            let error = (actual - target).abs();
            assert!(
                error.is_finite() && error <= 1e-12,
                "F[{i}][{j}]: expected {target}, got {actual}, absolute error {error}"
            );
        }
    }
}

#[test]
fn x_reflection_decouples_x_but_preserves_yz_shear() {
    fn complete(offsets: [Point; 3]) -> [Point; 6] {
        let mut pos = [[0.0; 3]; 6];
        pos[..3].copy_from_slice(&offsets.map(position));
        apply_roller_symmetry_pairs_soa(
            &mut pos,
            &mut [[0.0; 3]; 6],
            &[3, 4, 5],
            &[0, 1, 2],
            0,
            CENTER[0],
        );
        pos
    }

    let reference = complete([[1.0, 1.0, 0.0], [2.0, 0.0, 1.0], [1.0, 1.0, 1.0]]);
    let deformed = complete([[2.0, 3.0, 1.0], [1.0, 2.0, 4.0], [3.0, 0.0, 2.0]]);
    check_gradient(
        reference,
        deformed,
        [
            [7.0 / 6.0, 0.0, 0.0],
            [0.0, 4.0 / 3.0, 1.0 / 3.0],
            [0.0, 0.0, 3.0],
        ],
    );
}

#[test]
fn x_and_y_reflections_give_a_diagonal_gradient() {
    fn complete(offsets: [Point; 2]) -> [Point; 8] {
        let mut pos = [[0.0; 3]; 8];
        pos[..2].copy_from_slice(&offsets.map(position));
        let mut vel = [[0.0; 3]; 8];
        apply_roller_symmetry_pairs_soa(&mut pos, &mut vel, &[2, 3], &[0, 1], 0, CENTER[0]);
        let mut packed = [0.0; 12];
        pack_partner_positions_soa(&pos, &[0, 1, 2, 3], &mut packed);
        apply_roller_symmetry_remote_soa(&mut pos, &mut vel, &[4, 5, 6, 7], &packed, 1, CENTER[1]);
        pos
    }

    let reference = complete([[1.0, 2.0, 1.0], [2.0, 1.0, 3.0]]);
    let deformed = complete([[2.0, 1.0, 4.0], [3.0, 2.0, 1.0]]);
    check_gradient(
        reference,
        deformed,
        [
            [8.0 / 5.0, 0.0, 0.0],
            [0.0, 4.0 / 5.0, 0.0],
            [0.0, 0.0, 7.0 / 10.0],
        ],
    );
}
