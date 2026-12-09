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

Add it as a path-only dev-dependency (no `version`, so `cargo publish`
strips it) and forward the feature:

```toml
[dev-dependencies]
soil_peri_mpi_session = { path = "../soil_peri_mpi_session" }

[features]
mpi_backend = [..., "soil_peri_mpi_session/mpi_backend"]
```

Tests that never build an `App` with `CommunicationPlugin` can stay as
ordinary `#[test]`s. The `*_mpi_invariance` tests that spawn `mpirun` on a
worker process do not need this.
