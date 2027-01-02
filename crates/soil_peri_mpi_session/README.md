# soil_peri_mpi_session

Test-only helper (`publish = false`). It lets one test binary run many GRASS
`App`s that use `soil_core::CommunicationPlugin` with MPI initialised and
finalised exactly once.

Why: with `mpi_backend` on (the workspace default), `CommunicationPlugin`
registers `grass_mpi::finalize_mpi` as an `App` cleanup and `App::start` runs
it. A second `App` in the same process then calls MPI after `MPI_Finalize`
and the binary aborts ("MPI_Comm_rank called after MPI_FINALIZE"). libtest
also runs `#[test]`s on parallel threads, which puts concurrent MPI calls on
several threads.

Use: turn each `App`-driven `#[test]` into a plain `fn`, and give the binary
one `#[test]` that runs them all:

```rust
#[test]
fn mpi_app_cases() {
    soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![
        my_first_app_case,
        my_second_app_case,
    ]);
}
```

On several ranks, a case that panics on one rank ends the whole run with its
message; the other ranks could otherwise wait for that rank for ever. Cases that
share files take their directory from `shared_dir`, which gives a new one at
every call.

Add it as a path-only dev-dependency (no `version`, so `cargo publish`
strips it) and forward the feature:

```toml
[dev-dependencies]
soil_peri_mpi_session = { path = "../soil_peri_mpi_session" }

[features]
mpi_backend = [..., "soil_peri_mpi_session/mpi_backend"]
```

Tests that never build an `App` with `CommunicationPlugin` can stay as
ordinary `#[test]`s.

Every `App`-driven test in the binary must be a case, including ones that
reach `CommunicationPlugin` only through a helper. A single `App` test left as
its own `#[test]` runs on another libtest thread alongside `mpi_app_cases`.
The failure is intermittent and worse under load. MPI is initialised
single-threaded, so concurrent `MPI_Allreduce`s corrupt Open MPI state, which
shows up as `free(): invalid size` / SIGABRT, `MPI_ERR_OP` ("MPI_MIN is not
defined on the MPI_DOUBLE datatype") or SIGSEGV. If the stray `App` calls
`MPI_Init` first, `MpiSession::init` panics, the stray `App` finalizes MPI, and
the next case aborts with "called after MPI_FINALIZE". Plain `cargo test -p
<crate>` does not enable `mpi_backend`, so it cannot show this. Reproduce with
`--features mpi_backend`, or with `cargo test --workspace`, which unifies the
feature on. The `*_mpi_invariance` tests that spawn `mpirun` on a
worker process do not need this.

CI enforces this with `check_app_tests.py` (in this directory). For every test
binary that names `soil_peri_mpi_session` it finds each `#[test]` other than
`mpi_app_cases` whose body reaches `CommunicationPlugin`, directly, through a
helper `fn`, or through a plugin / plugin group that adds it (including
non-test workspace groups such as `soil_peri_core::CorePlugins`), and fails
with the call chain. Run it locally with

```sh
python3 crates/soil_peri_mpi_session/check_app_tests.py
```

The analysis matches names, so it errs towards false positives; fix one by
renaming the helper or by moving the test into `mpi_app_cases`. CI also runs
each user crate's lib tests and clippy with `--features mpi_backend`, and
clippy per crate without it.
