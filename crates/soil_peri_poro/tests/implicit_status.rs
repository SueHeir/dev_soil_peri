use soil_core::{Atom, AtomDataRegistry, BondEntry, BondStore, ParticleStore};
use soil_peri_atom::{PeriAtom, PeriMaterialTable};
use soil_peri_poro::plugin::{PcgError, PcgReport};
use soil_peri_poro::{step_darcy_pressure_implicit, PeriPoroAtom, PoroConfig, PoroCouplingScheme};
use soil_peri_state::{tag_index_map, PeriStateAtom, StateConfig, BOND_INTACT};

fn solve(
    pairs: &[usize],
    nan: bool,
    limit: usize,
    sum: impl Fn(f64) -> f64,
) -> (Result<PcgReport, PcgError>, Vec<f64>) {
    let mut atoms = Atom::new();
    let mut data = AtomDataRegistry::new();
    data.register_for_atoms(PeriAtom::new(), &atoms).unwrap();
    data.register_for_atoms(PeriPoroAtom::new(), &atoms)
        .unwrap();
    data.register_for_atoms(PeriStateAtom::new(), &atoms)
        .unwrap();
    data.register_for_atoms(BondStore::new(), &atoms).unwrap();
    for (k, &pair) in pairs.iter().enumerate() {
        for j in 0..2 {
            let i = 2 * k + j;
            let tag = 2 * pair + 1;
            ParticleStore::new(&mut atoms, &data)
                .push_default_local((tag + j) as u64)
                .unwrap();
            atoms.tag[i] = (tag + j) as u32;
            data.expect_mut::<PeriAtom>("fixture").volume[i] = 1.0;
            let mut p = data.expect_mut::<PeriPoroAtom>("fixture");
            p.storage[i] = 1.0 + pair as f64;
            p.mobility[i] = 1.0;
            data.expect_mut::<PeriStateAtom>("fixture").theta[i] = if nan && i == 0 {
                f64::NAN
            } else {
                (1 - j) as f64
            };
            data.expect_mut::<BondStore>("fixture").bonds[i].push(BondEntry {
                partner_tag: (tag + 1 - j) as u32,
                bond_type: BOND_INTACT,
                r0: 1.0,
            });
        }
    }
    let map = tag_index_map(&atoms);
    let result = step_darcy_pressure_implicit(
        &mut atoms,
        &data,
        &PeriMaterialTable {
            horizon: 3.0,
            ..Default::default()
        },
        &StateConfig::default(),
        &PoroConfig {
            coupling_scheme: PoroCouplingScheme::FixedStressImplicit,
            stabilization_modulus: Some(1.0),
            biot_alpha: 1.0,
            implicit_max_iters: limit,
            ..Default::default()
        },
        &map,
        1.0,
        |_| {},
        sum,
    );
    let pressure = data.expect::<PeriPoroAtom>("check").pore_pressure.clone();
    (result, pressure)
}

#[test]
fn iteration_limit_is_error() {
    let (status, p) = solve(&[0], false, 1, |x| x);
    assert_eq!(
        status,
        Err(PcgError::MaxIterations(PcgReport {
            iterations: 1,
            residual: 1.0 / 3.0,
        }))
    );
    assert_eq!(p, [0.0; 2]);
}

#[test]
fn nan_rhs_is_error() {
    let (status, _) = solve(&[0], true, 200, |x| x);
    check_nan(status);
}

fn check_nan(status: Result<PcgReport, PcgError>) {
    let Err(PcgError::NonFinite(report)) = status else {
        panic!("expected non-finite RHS error, got {status:?}");
    };
    assert_eq!(report.iterations, 0);
    assert!(report.residual.is_nan());
}

#[test]
fn converged_pressure_bits() {
    let (status, p) = solve(&[0], false, 200, |x| x);
    assert_eq!(
        status.unwrap(),
        PcgReport {
            iterations: 2,
            residual: 0.0
        }
    );
    assert_eq!(
        p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [-0.375f64, -0.125].map(f64::to_bits)
    );
}

#[cfg(feature = "mpi_backend")]
#[test]
fn mpi_app_cases() {
    use grass_app::prelude::*;
    use grass_scheduler::prelude::*;
    use soil_core::{CommResource, CommunicationPlugin, Config, RunPlugin, ScheduleSetupSet};
    use std::process::Command;
    const CHILD: &str = "PERI_DARCY_CHILD";
    if let Ok(n) = std::env::var(CHILD) {
        let _session = soil_peri_mpi_session::MpiSession::init();
        let mut app = App::new();
        app.add_resource(Config::from_str(&format!(
            "[comm]\nprocessors_x = {n}\nprocessors_y = 1\nprocessors_z = 1\n\
             [domain]\nx_low = 0.0\nx_high = 16.0\ny_low = 0.0\ny_high = 6.0\nz_low = 0.0\nz_high = 6.0\n\
             boundary_x = \"fixed\"\nboundary_y = \"fixed\"\nboundary_z = \"fixed\"\n\
             [neighbor]\nskin_fraction = 1.1\nbin_size = 1.0\nevery = 1\nsort_every = 0\n[run]\nsteps = 0\ndt = 1.0"
        )));
        app.add_plugins(CommunicationPlugin)
            .add_plugins(soil_core::DomainPlugin)
            .add_plugins(soil_core::NeighborPlugin)
            .add_plugins(RunPlugin)
            .add_plugins(soil_core::AtomPlugin);
        app.add_setup_system(
            |comm: Res<CommResource>| {
                let size = comm.size() as usize;
                let rank = comm.rank() as usize;
                println!("rank-test size={size}");
                assert!(size > 1);
                let sum = |v| comm.all_reduce_sum_f64(v);
                let (serial, reference) = solve(&[0, 1, 2], false, 200, |v| v);
                serial.unwrap();
                for fault in [0, size - 1] {
                    // Rotate the empty rank so the fault always has a local row.
                    let pairs: Vec<_> = (0..3)
                        .filter(|i| (i % (size - 1) + fault) % size == rank)
                        .collect();
                    let (status, p) = solve(&pairs, false, 200, sum);
                    status.unwrap();
                    assert_eq!(p.len(), 2 * pairs.len());
                    for (&pair, values) in pairs.iter().zip(p.as_chunks::<2>().0) {
                        for j in 0..2 {
                            assert!((values[j] - reference[2 * pair + j]).abs() <= 1e-12);
                        }
                    }
                    let (status, _) = solve(&pairs, rank == fault, 200, sum);
                    check_nan(status);
                    println!("fault={fault} rank={rank} {status:?}");
                }
            },
            ScheduleSetupSet::PostSetup,
        );
        app.start();
        return;
    }
    for n in [2, 4] {
        let output = Command::new("mpirun")
            .args(["--timeout", "60", "--oversubscribe", "-np", &n.to_string()])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "mpi_app_cases", "--nocapture"])
            .env(CHILD, n.to_string())
            .output()
            .expect("mpirun required");
        let out = String::from_utf8_lossy(&output.stdout);
        print!("{out}");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            out.lines()
                .filter(|l| *l == format!("rank-test size={n}"))
                .count(),
            n
        );
        for fault in [0, n - 1] {
            for rank in 0..n {
                assert!(out.contains(&format!("fault={fault} rank={rank} Err(NonFinite")));
            }
        }
    }
}
