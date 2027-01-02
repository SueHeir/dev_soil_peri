//! One MPI initialize / finalize per test binary.
//!
//! Every `App` built with `soil_core::CommunicationPlugin` registers
//! `grass_mpi::finalize_mpi` as a cleanup, and `App::start` runs that cleanup.
//! With `mpi_backend` enabled (the workspace default), the first `App` to
//! finish therefore calls `MPI_Finalize`. MPI cannot be re-initialised, so the
//! next `App` in the same process falls through to `MPI_COMM_WORLD` and aborts
//! with "MPI_Comm_rank called after MPI_FINALIZE". libtest also runs `#[test]`
//! functions on parallel threads, which would put concurrent MPI calls on
//! several threads.
//!
//! This crate gives each test binary a single owner of the MPI lifecycle,
//! the same shape as `dev_couple_peri_cfd`'s MPI tests (one `#[test]` per
//! binary, cases run in sequence, finalize once at the end):
//!
//! * [`MpiSession::init`] calls `MPI_Init` itself before any `App` exists.
//!   `grass_mpi::get_mpi_world` then sees MPI already initialised and wraps
//!   `MPI_COMM_WORLD` without taking ownership, so each `App`'s
//!   `finalize_mpi` cleanup has nothing to drop and does nothing.
//! * Dropping the session calls `MPI_Finalize`, exactly once.
//! * [`run_cases`] runs every case on the calling thread, in order, inside
//!   one session, and reports every failing case rather than only the first. On
//!   several ranks the first failure ends the run.
//!
//! Without `mpi_backend` the session is an empty value and `run_cases` simply
//! runs the cases. [`run_independent_cases`] then runs them on several threads.
//!
//! See the crate README for how to wire it into a crate's tests.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Owner of this process's MPI environment for the lifetime of a test binary.
pub struct MpiSession {
    #[cfg(feature = "mpi_backend")]
    _universe: mpi::environment::Universe,
}

impl MpiSession {
    /// Initialise MPI. Must be called once, before the first `App` is built.
    ///
    /// # Panics
    ///
    /// Panics if MPI is already initialised, because then some other code owns
    /// `MPI_Finalize` and the single-owner guarantee does not hold.
    pub fn init() -> Self {
        #[cfg(feature = "mpi_backend")]
        {
            let universe = mpi::initialize().expect(
                "MpiSession::init: MPI is already initialised. Create the session \
                 before any App, and create only one per test binary.",
            );
            Self {
                _universe: universe,
            }
        }
        #[cfg(not(feature = "mpi_backend"))]
        {
            Self {}
        }
    }
}

/// A new directory for the ranks of one `mpirun`; each of them may remove it
/// once all have used it.
///
/// All ranks must ask for their directories in the same order. No two calls of a rank get the same
/// one, so a slower rank never removes the directory that another rank has just created.
pub fn shared_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let id = std::os::unix::process::parent_id();
    let dir = std::env::temp_dir().join(format!("{name}_{id}_{call}"));
    std::fs::create_dir_all(&dir).expect("create the shared directory");
    dir
}

/// Build the `&[(&str, fn())]` case list for [`run_cases`] from function
/// paths, naming each case after its path.
#[macro_export]
macro_rules! cases {
    ($($case:path),* $(,)?) => {
        &[$((stringify!($case), $case as fn())),*]
    };
}

/// On several ranks, reports the failed case and aborts the process, so that `mpirun` ends the run.
///
/// The other ranks may still be waiting for this one inside the case, and would wait for ever.
#[cfg(feature = "mpi_backend")]
fn end_all_ranks(name: &str, payload: &(dyn std::any::Any + Send)) {
    use mpi::traits::Communicator;
    use std::io::Write;
    let world = mpi::topology::SimpleCommunicator::world();
    if world.size() == 1 {
        return;
    }
    let text = payload.downcast_ref::<String>().map(String::as_str);
    let text = text
        .or(payload.downcast_ref::<&str>().copied())
        .unwrap_or("no message");
    // Not `eprintln!`, whose output libtest would keep and never show.
    let _ = writeln!(
        std::io::stderr(),
        "case {name} failed on rank {}: {text}",
        world.rank()
    );
    std::process::abort();
}

/// Run each named case in order on the calling thread inside one
/// [`MpiSession`], then finalize MPI once. Panics after all cases have run if
/// any of them failed, naming every failure. On several ranks the first failure
/// ends the run at once.
pub fn run_cases(cases: &[(&str, fn())]) {
    // The session lives exactly as long as this block, so MPI is finalized
    // once, after the last case and before the failure assertion. A scope is
    // used instead of `drop(session)` because without `mpi_backend` the session
    // has no `Drop` glue and `drop` would trip `clippy::drop_non_drop`.
    let failed = {
        let _session = MpiSession::init();
        let mut failed = Vec::new();
        for (name, case) in cases {
            eprintln!("case {name} ...");
            match std::panic::catch_unwind(*case) {
                Ok(()) => eprintln!("case {name} ... ok"),
                Err(_payload) => {
                    eprintln!("case {name} ... FAILED");
                    #[cfg(feature = "mpi_backend")]
                    end_all_ranks(name, &*_payload);
                    failed.push(*name);
                }
            }
        }
        failed
    };
    assert!(
        failed.is_empty(),
        "{} of {} cases failed: {failed:?}",
        failed.len(),
        cases.len()
    );
}

/// Like [`run_cases`], but without `mpi_backend` the cases run on as many threads as the CPU offers.
///
/// The cases must share nothing, such as files in a directory named after the process.
pub fn run_independent_cases(cases: &[(&str, fn())]) {
    #[cfg(feature = "mpi_backend")]
    run_cases(cases);
    #[cfg(not(feature = "mpi_backend"))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let next = AtomicUsize::new(0);
        let worker = || {
            let mut failed = Vec::new();
            while let Some((name, case)) = cases.get(next.fetch_add(1, Ordering::Relaxed)) {
                eprintln!("case {name} ...");
                let passed = std::panic::catch_unwind(*case).is_ok();
                eprintln!("case {name} ... {}", if passed { "ok" } else { "FAILED" });
                if !passed {
                    failed.push(*name);
                }
            }
            failed
        };
        let failed: Vec<&str> = std::thread::scope(|scope| {
            let workers = 0..threads.min(cases.len());
            let workers: Vec<_> = workers.map(|_| scope.spawn(worker)).collect();
            let failed = workers.into_iter().flat_map(|w| w.join().expect("panics are caught"));
            failed.collect()
        });
        assert!(
            failed.is_empty(),
            "{} of {} cases failed: {failed:?}",
            failed.len(),
            cases.len()
        );
    }
}

#[cfg(all(test, not(feature = "mpi_backend")))]
mod tests {
    use super::run_independent_cases;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RUNS: AtomicUsize = AtomicUsize::new(0);

    fn good() {
        RUNS.fetch_add(1, Ordering::Relaxed);
    }

    fn bad() {
        good();
        panic!("expected failure");
    }

    #[test]
    fn every_independent_case_runs_once_and_each_failure_is_named() {
        let cases: [(&str, fn()); 5] =
            [("a", good), ("b", bad), ("c", good), ("d", bad), ("e", good)];
        let error = std::panic::catch_unwind(|| run_independent_cases(&cases)).unwrap_err();
        let message = error.downcast_ref::<String>().unwrap();
        assert!(message.starts_with("2 of 5 cases failed"), "{message}");
        assert!(message.contains("\"b\"") && message.contains("\"d\""), "{message}");
        assert_eq!(RUNS.load(Ordering::Relaxed), 5);
    }
}
