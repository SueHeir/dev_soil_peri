#![cfg(feature = "mpi_backend")]

use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use soil_core::{
    register_atom_data, Atom, AtomDataRegistry, CommResource, CommunicationPlugin, Config,
    ParticleStore, RunPlugin, ScheduleSetupSet,
};
use soil_peri_atom::PeriAtom;
use soil_peri_poro::{
    MirrorCollarConfig, MirrorCollarPlugin, MirrorCollarState, MirrorFaceBc, PeriPoroAtom,
    PoroConfig,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::Command;

const CASE: &str = "PERI_MIRROR_CASE";

fn worker(case: &str) {
    let _session = soil_peri_mpi_session::MpiSession::init();
    let rank: u32 = std::env::var("OMPI_COMM_WORLD_RANK")
        .unwrap()
        .parse()
        .unwrap();
    let n: u32 = std::env::var("OMPI_COMM_WORLD_SIZE")
        .unwrap()
        .parse()
        .unwrap();
    let last = n - 1;
    let missing = (rank == 0 && matches!(case, "first" | "both"))
        || (rank == last && matches!(case, "last" | "both"));
    let empty = n > 1 && rank == if case == "last" { 0 } else { 1 };
    let tag = 41 + 2 * rank;

    let mut app = App::new();
    app.add_resource(Config::from_str(&format!(
        "[comm]\nprocessors_x = 1\nprocessors_y = {n}\nprocessors_z = 1\n\
         [domain]\nx_low = -2.0\nx_high = 2.0\ny_low = 0.0\ny_high = 6.0\nz_low = -2.0\nz_high = 2.0\n\
         boundary_x = \"fixed\"\nboundary_y = \"fixed\"\nboundary_z = \"fixed\"\n\
         [neighbor]\nskin_fraction = 1.1\nbin_size = 1.0\nevery = 1\nsort_every = 0\n[run]\nsteps = 0\ndt = 1.0"
    )));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(soil_core::DomainPlugin)
        .add_plugins(soil_core::NeighborPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(soil_core::AtomPlugin);
    app.add_resource(PoroConfig::default());
    register_atom_data!(&mut app, PeriAtom::new());
    register_atom_data!(&mut app, PeriPoroAtom::new());
    let init =
        move |mut atoms: ResMut<Atom>, data: Res<AtomDataRegistry>, comm: Res<CommResource>| {
            assert_eq!((comm.rank() as u32, comm.size() as u32), (rank, n));
            if empty {
                return;
            }
            for i in 0..if missing { 1 } else { 2 } {
                ParticleStore::new(&mut atoms, &data)
                    .push_default_local(i as u64 + 1)
                    .unwrap();
                atoms.tag[i] = tag + i as u32;
                let mut pd = data.expect_mut::<PeriAtom>("fixture");
                let y = (f64::from(rank) + 0.5) * 6.0 / f64::from(n);
                pd.ref_pos[i] = [i as f64 - 0.5, y, 0.0];
                atoms.pos[i] = pd.ref_pos[i].map(|x| x as soil_core::Real);
                pd.volume[i] = 1.0;
                data.expect_mut::<PeriPoroAtom>("fixture").pore_pressure[i] = 6.0 + i as f64;
            }
        };
    app.add_setup_system(init.label("peri_poro_init"), ScheduleSetupSet::PostSetup);
    MirrorCollarPlugin::new(MirrorCollarConfig {
        box_max: [1.0, 6.0, 1.0],
        low_faces: [
            MirrorFaceBc::Neumann,
            MirrorFaceBc::None,
            MirrorFaceBc::None,
        ],
        ..Default::default()
    })
    .build(&mut app);
    let check = move |state: Res<MirrorCollarState>, data: Res<AtomDataRegistry>| {
        assert_eq!(state.pairs.len(), usize::from(!empty));
        if !empty {
            let pair = &state.pairs[0];
            assert_eq!((pair.collar_tag, pair.mirror_tag), (tag, tag + 1));
            let poro = data.expect::<PeriPoroAtom>("check");
            assert_eq!(poro.pore_pressure[0].to_bits(), 7.0f64.to_bits());
        }
    };
    if case == "valid" {
        app.add_setup_system(
            check.after("peri_poro_mirror_setup"),
            ScheduleSetupSet::PostSetup,
        );
    }
    let result = catch_unwind(AssertUnwindSafe(|| app.start()));
    if case == "valid" {
        result.unwrap();
    } else {
        let err = result.expect_err("missing mirror accepted");
        let msg = err
            .downcast_ref::<String>()
            .expect("expected collar diagnostic");
        let count = if case == "both" { 2 } else { 1 };
        let example = if case == "last" { 41 + 2 * last } else { 41 };
        assert!(
            msg.contains(&format!(
                "{count} unmatched mirror collar point(s); example tag {example}"
            )),
            "{msg}"
        );
    }
    println!("checked rank={rank} case={case}");
}

#[test]
fn mirror_collar_agreement() {
    if let Ok(case) = std::env::var(CASE) {
        return worker(&case);
    }
    for n in [1, 2, 4] {
        for case in ["valid", "first", "last", "both"] {
            if (n == 1 && case != "valid") || (n < 4 && case == "both") {
                continue;
            }
            let output = Command::new("mpirun")
                .args(["--timeout", "60", "--oversubscribe", "-np", &n.to_string()])
                .arg(std::env::current_exe().unwrap())
                .arg("--nocapture")
                .env(CASE, case)
                .output()
                .expect("mpirun required");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "np={n} case={case}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            for rank in 0..n {
                assert!(
                    stdout.contains(&format!("checked rank={rank} case={case}")),
                    "{stdout}"
                );
            }
            println!("np={n} case={case} verified on all ranks");
        }
    }
}
