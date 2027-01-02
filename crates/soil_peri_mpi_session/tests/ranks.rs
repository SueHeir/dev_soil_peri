//! Ranks that run at different speeds, or fail alone, under `mpirun`.

#![cfg(feature = "mpi_backend")]

use soil_peri_mpi_session::{cases, run_cases, shared_dir};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn rank() -> u32 {
    std::env::var("OMPI_COMM_WORLD_RANK").map_or(0, |rank| rank.parse().unwrap())
}

/// Runs the ignored test `name` on 4 ranks.
fn mpirun(name: &str) -> Output {
    let mut child = Command::new("mpirun")
        .args(["--oversubscribe", "-np", "4"])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", name, "--ignored"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("mpirun is required");
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(60) {
            // `mpirun` ends its ranks on this signal, but not on the one of `Child::kill`.
            Command::new("kill")
                .arg(child.id().to_string())
                .status()
                .unwrap();
            child.wait().unwrap();
            panic!("{name}: still running after 60 s");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    child.wait_with_output().unwrap()
}

/// The ranks meet while they use a directory, as in a run, but not between two directories.
fn a_slow_rank_removes_its_directory_late() {
    for _ in 0..3 {
        let dir = shared_dir("late");
        let own = dir.join(rank().to_string());
        std::fs::write(&own, "").unwrap();
        all_ranks_meet();
        assert!(own.exists(), "another rank removed {}", own.display());
        all_ranks_meet();
        if rank() == 2 {
            std::thread::sleep(Duration::from_millis(200));
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}

fn rank_2_fails_while_the_others_wait() {
    assert!(rank() != 2, "only this rank fails");
    all_ranks_meet();
}

fn all_ranks_meet() {
    use mpi::traits::CommunicatorCollectives;
    mpi::topology::SimpleCommunicator::world().barrier();
}

#[test]
#[ignore = "started under mpirun by another test"]
fn child_directories() {
    run_cases(cases![a_slow_rank_removes_its_directory_late]);
}

#[test]
#[ignore = "started under mpirun by another test"]
fn child_failure() {
    run_cases(cases![rank_2_fails_while_the_others_wait]);
}

#[test]
fn ranks_may_remove_a_shared_directory_at_any_time() {
    let output = mpirun("child_directories");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn a_case_that_fails_on_one_rank_ends_all_ranks() {
    let output = mpirun("child_failure");
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        text.contains("wait failed on rank 2: only this rank fails"),
        "{text}"
    );
}
