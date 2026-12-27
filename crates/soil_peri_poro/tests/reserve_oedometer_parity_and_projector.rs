use soil_core::{Atom, AtomDataRegistry, ParticleStore, Real};
use soil_peri_atom::PeriAtom;
use soil_peri_poro::{
    enforce_oedometer_kinematics, sync_oedometer_theta, ColumnSlices, OedometerDrainage,
};
use soil_peri_state::PeriStateAtom;

const AREA: usize = 9;
const N: usize = 12 * AREA;

fn column() -> (Atom, PeriAtom, ColumnSlices) {
    let mut atoms = Atom::new();
    let registry = AtomDataRegistry::new();
    let mut pd = PeriAtom::new();
    for z in -1..=10 {
        for y in 0..3 {
            for x in 0..3 {
                let i = pd.ref_pos.len();
                ParticleStore::new(&mut atoms, &registry)
                    .push_default_local(i as u64 + 1)
                    .unwrap();
                let pos = [f64::from(x), f64::from(y), f64::from(z)];
                pd.ref_pos.push(pos);
                pd.displacement.push([f64::NAN; 3]);
                atoms.pos[i] = pos.map(|v| v as Real);
            }
        }
    }
    let cols = ColumnSlices::from_centerline_column(N, &pd, 2, 8.0, 1.0);
    (atoms, pd, cols)
}

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "got {actual}, expected {expected}"
    );
}

fn theta(x: f64) -> f64 {
    3.0 * x * x / 256.0 + 1.0 / 16.0
}

#[test]
fn single_drainage_preserves_cubic_derivative_across_base() {
    let (mut atoms, pd, cols) = column();
    let mut state = PeriStateAtom::new();
    for (i, &[a, b, z]) in pd.ref_pos.iter().enumerate() {
        let x = z - 8.0;
        let (u, th) = if a == 1.0 && b == 1.0 && z <= 8.0 {
            (x * x * x / 256.0 + x / 16.0, theta(x))
        } else {
            (32.0 + i as f64, -64.0 - i as f64)
        };
        atoms.pos[i][2] = (z + u) as Real;
        state.theta.push(th);
    }
    enforce_oedometer_kinematics(&mut atoms, &pd, &cols, OedometerDrainage::Single);
    sync_oedometer_theta(&mut state, &cols, OedometerDrainage::Single);

    for line in 0..AREA {
        let index = |z: usize| (z + 1) * AREA + line;
        let u = |z| atoms.pos[index(z)][2] - pd.ref_pos[index(z)][2];
        for z in 6..=8 {
            let derivative = (u(z - 2) - 8.0 * u(z - 1) + 8.0 * u(z + 1) - u(z + 2)) / 12.0;
            close(derivative, state.theta[index(z)]);
            close(derivative, theta(z as f64 - 8.0));
        }
        for z in 9..=10 {
            close(state.theta[index(z)], theta(z as f64 - 8.0));
        }
    }
}

#[test]
fn double_drainage_velocity_projector_has_centerline_gram_weights() {
    let mut columns = Vec::with_capacity(N);
    for j in 0..N {
        let (mut atoms, pd, cols) = column();
        for i in 0..N {
            atoms.vel[i] = [2.0, -4.0, 0.0];
            atoms.pos[i][2] += 0.5;
        }
        atoms.vel[j][2] = 1.0;
        enforce_oedometer_kinematics(&mut atoms, &pd, &cols, OedometerDrainage::Double);

        let mut column = [0.0; N];
        for (i, value) in column.iter_mut().enumerate() {
            let [vx, vy, vz] = atoms.vel[i];
            close(vx, 0.0);
            close(vy, 0.0);
            if pd.ref_pos[i][2] == 4.0 {
                close(vz, 0.0);
                close(atoms.pos[i][2], 4.0);
            }
            *value = vz;
        }
        columns.push(column);
    }

    close((0..N).map(|i| columns[i][i]).sum(), 11.0);
    for i in 0..N {
        for j in 0..N {
            let square = (0..N).map(|k| columns[k][i] * columns[j][k]).sum();
            close(square, columns[j][i]);

            let gram = (0..N).map(|k| columns[i][k] * columns[j][k]).sum();
            // Plane zero is z = -1; lateral slot four is (1, 1).
            let weighted = i == j && i % AREA == 4 && i / AREA != 5;
            close(gram, if weighted { 9.0 } else { 0.0 });
        }
    }
}
