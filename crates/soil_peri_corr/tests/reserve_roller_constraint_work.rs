use soil_core::Real;
use soil_peri_corr::roller_symmetry::{
    apply_roller_symmetry_on_plane_soa, zero_roller_collar_forces_soa,
};

#[test]
fn intersecting_rollers_count_each_constrained_component_once() {
    let loads = [
        [1., -2., 3.],
        [-4., 5., 8.],
        [7., 11., -9.],
        [10., -10., 12.],
        [-13., 14., 15.],
        [16., 17., -18.],
    ];
    let velocities = [
        [-1., 2., -3.],
        [4., -5., 6.],
        [-7., 8., 9.],
        [10., 11., -12.],
        [13., -14., 15.],
        [-16., 17., 18.],
    ];
    let free = [(3, 2), (4, 1), (4, 2), (5, 0), (5, 1), (5, 2)];
    let mut expected_force = [[0.; 3]; 6];
    let mut expected_velocity = [[0.; 3]; 6];
    for (i, a) in free {
        expected_force[i][a] = loads[i][a];
        expected_velocity[i][a] = velocities[i][a];
    }

    let x = (0, [0, 1], &[2, 3, 4][..]);
    let y = (1, [0, 2], &[1, 3][..]);
    for order in [[x, y], [y, x]] {
        let mut force = loads;
        let mut velocity = velocities;
        for sweep in 0..2 {
            let mut total = [0.; 3];
            for (axis, collar, plane) in order {
                let reaction =
                    zero_roller_collar_forces_soa(&mut force, &mut velocity, &collar, plane, axis);
                if sweep == 1 {
                    assert_eq!(reaction, [0.; 3], "second sweep, axis {axis}");
                }
                for a in 0..3 {
                    total[a] += reaction[a];
                }
            }
            if sweep == 0 {
                assert_eq!(total, [1., 4., 2.], "order {order:?}");
            }
            assert_eq!(force, expected_force, "order {order:?}, sweep {sweep}");
            assert_eq!(
                velocity, expected_velocity,
                "order {order:?}, sweep {sweep}"
            );
        }
    }
}

#[test]
fn projected_load_and_velocity_match_clamped_virtual_work_and_motion() {
    let loads = [[2., -3., 5.], [-7., 4., 1.], [3., 6., -2.], [-4., 5., -6.]];
    let q = [[-1., 2., 4.], [5., -3., 1.], [2., 4., -5.], [-6., 1., 3.]];
    let trial = [[3., -1., 2.], [-2., 5., -4.], [1., -6., 3.], [4., 2., -5.]];
    let h = 0.25;
    let clamp = |mut pos: [[Real; 3]; 4]| {
        let mut scratch = [[0.; 3]; 4];
        apply_roller_symmetry_on_plane_soa(&mut pos, &mut scratch, &[0, 1], 0, 3.);
        apply_roller_symmetry_on_plane_soa(&mut pos, &mut scratch, &[1, 2], 2, -2.);
        pos
    };
    let potential = |pos| {
        let clamped = clamp(pos);
        let mut u = 0.;
        for i in 0..4 {
            for a in 0..3 {
                u -= loads[i][a] * clamped[i][a];
            }
        }
        u
    };

    let mut force = loads;
    let mut velocity = trial;
    zero_roller_collar_forces_soa(&mut force, &mut velocity, &[], &[0, 1], 0);
    zero_roller_collar_forces_soa(&mut force, &mut velocity, &[], &[1, 2], 2);

    for i in 0..4 {
        for a in 0..3 {
            let mut plus = q;
            let mut minus = q;
            plus[i][a] += h;
            minus[i][a] -= h;
            let load = (potential(minus) - potential(plus)) / (2. * h);
            assert_eq!(force[i][a], load, "point {i}, axis {a}");
        }
    }

    let displaced = |step| {
        let mut pos = q;
        for i in 0..4 {
            for a in 0..3 {
                pos[i][a] += step * trial[i][a];
            }
        }
        clamp(pos)
    };
    let plus = displaced(h);
    let minus = displaced(-h);
    for i in 0..4 {
        for a in 0..3 {
            let rate = (plus[i][a] - minus[i][a]) / (2. * h);
            assert_eq!(velocity[i][a], rate, "point {i}, axis {a}");
        }
    }
}
