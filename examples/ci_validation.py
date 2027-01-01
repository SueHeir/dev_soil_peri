#!/usr/bin/env python3
"""Run the dev_soil_peri validation drivers expected to be green in stock CI.

The examples directory also contains MPI-only decomposition invariance gates
that run in dedicated OpenMPI CI jobs. Keeping those exclusions explicit here
ensures every runnable `verify.py` / `sweep.py` driver is accounted for and
reviewable.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

Driver = tuple[str, tuple[str, ...]]

# Drivers that support `--check`: run every case and apply every gate, but
# write reports under the driver's gitignored out/ and skip plotting, so a CI
# or local validation run never rewrites committed reports/plots and leaves
# the worktree clean.
CHECK: tuple[str, ...] = ("--check",)
# Without the slowest case, which only the full suite runs.
SMOKE_CHECK: tuple[str, ...] = ("--check", "--smoke")

# Representative bounded smoke suite run on every PR in the no-MPI CI job.
SMOKE_DRIVERS: list[Driver] = [
    ("examples/bb_plate_fracture/verify.py", ()),
    ("examples/st_moduli_recovery/verify.py", ()),
    ("examples/st_bond_based_equivalence/verify.py", ()),
    ("examples/st_bar_convergence/sweep.py", SMOKE_CHECK),
    ("examples/pd_corr_zero_energy/verify.py", CHECK),
    ("examples/pd_strain_permeability/verify.py", CHECK),
]

# Full green no-MPI validation suite for scheduled/manual runs.
FULL_DRIVERS: list[Driver] = [
    ("examples/bb_plate_fracture/verify.py", ()),
    ("examples/bench_peri_thermal_thermomech/sweep.py", ()),
    ("examples/pd_anisotropic_lamina/verify.py", ()),
    ("examples/pd_anisotropic_off_axis/verify.py", ()),
    ("examples/pd_anisotropic_response/verify.py", ()),
    ("examples/pd_anisotropic_stiffness/verify.py", ()),
    ("examples/pd_corr_finite_strain/verify.py", ()),
    ("examples/pd_corr_orthotropic/sweep.py", ()),
    ("examples/pd_corr_uniaxial_compression/sweep.py", ()),
    ("examples/pd_corr_zero_energy/verify.py", CHECK),
    ("examples/pd_heat_conduction_1d/verify.py", ()),
    ("examples/pd_heat_kt_slab/verify.py", ()),
    ("examples/pd_poroelastic_mandel/verify.py", ()),
    ("examples/pd_pressure_diffusion_1d/verify.py", ()),
    ("examples/pd_strain_permeability/verify.py", CHECK),
    ("examples/pd_terzaghi_consolidation/verify.py", ()),
    ("examples/pd_terzaghi_undrained/verify.py", ()),
    ("examples/pd_thermal_expansion/verify.py", ()),
    ("examples/pd_thermal_shock_fracture/sweep.py", ()),
    ("examples/st_bar_convergence/sweep.py", CHECK),
    ("examples/st_bond_based_equivalence/verify.py", ()),
    ("examples/st_moduli_recovery/verify.py", ()),
    ("examples/st_plate_fracture/sweep.py", ()),
    ("examples/th_insulated_block/verify.py", ()),
]

# MPI-only verification drivers run in dedicated OpenMPI CI jobs rather than
# the stock no-MPI quickstart job.
DOCUMENTED_EXCLUSIONS: dict[str, str] = {
    "examples/pd_aniso_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance-corr-aniso CI job"
    ),
    "examples/pd_corr_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance-corr-aniso CI job"
    ),
    "examples/pd_fire_relaxation/sweep.py": (
        "Part A requires OpenMPI (mpi_backend) for 1/2/4-rank FIRE invariance"
    ),
    "examples/pd_poro_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
    "examples/pd_state_damage_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
    "examples/pd_state_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
    "examples/pd_thermal_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
    "examples/pd_thermal_shock_fracture_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
    "examples/pd_thermomech_mpi_invariance/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
    "examples/peri_family_consistency/sweep.py": (
        "requires OpenMPI (mpi_backend); gated in the dedicated "
        "mpi-invariance CI job"
    ),
}


def format_driver(driver: Driver) -> str:
    path, extra_args = driver
    if extra_args:
        return " ".join((path, *extra_args))
    return path


def driver_paths(drivers: list[Driver]) -> set[str]:
    return {path for path, _ in drivers}


def discover_drivers() -> set[str]:
    examples_dir = REPO_ROOT / "examples"
    discovered: set[str] = set()
    for name in ("sweep.py", "verify.py"):
        for path in examples_dir.rglob(name):
            discovered.add(path.relative_to(REPO_ROOT).as_posix())
    return discovered


def validate_manifest() -> bool:
    discovered = discover_drivers()
    run_paths = driver_paths(FULL_DRIVERS)
    excluded_paths = set(DOCUMENTED_EXCLUSIONS)
    accounted = run_paths | excluded_paths

    missing = sorted(discovered - accounted)
    stale = sorted(accounted - discovered)
    duplicate_runs = sorted(
        path
        for path in run_paths
        if sum(1 for driver_path, _ in FULL_DRIVERS if driver_path == path) > 1
    )
    smoke_not_in_full = sorted(driver_paths(SMOKE_DRIVERS) - run_paths)

    if not missing and not stale and not duplicate_runs and not smoke_not_in_full:
        return True

    print("CI validation manifest is inconsistent:")
    for path in missing:
        print(f"  MISSING {path}")
    for path in stale:
        print(f"  STALE {path}")
    for path in duplicate_runs:
        print(f"  DUPLICATE {path}")
    for path in smoke_not_in_full:
        print(f"  SMOKE_NOT_IN_FULL {path}")
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("smoke", "full"),
        default="smoke",
        help="validation suite to run (default: smoke)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list selected drivers, documented exclusions, and accounting",
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--only", action="append", default=[], metavar="EXAMPLE", help="run only this example (repeatable)")
    choice.add_argument("--skip", action="append", default=[], metavar="EXAMPLE", help="run all but this one (repeatable)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    drivers = SMOKE_DRIVERS if args.suite == "smoke" else FULL_DRIVERS

    if not validate_manifest():
        return 2

    named = set(args.only + args.skip)
    unknown = named - {Path(path).parent.name for path, _ in drivers}
    if unknown:
        print(f"not in the {args.suite} suite: {', '.join(sorted(unknown))}")
        return 2
    if named:
        drivers = [d for d in drivers if (Path(d[0]).parent.name in named) == bool(args.only)]

    if args.list:
        for driver in drivers:
            print(format_driver(driver))
        print("\nDocumented exclusions from stock no-MPI green CI:")
        for driver, reason in DOCUMENTED_EXCLUSIONS.items():
            print(f"{driver}: {reason}")
        print(
            "\nAccounting: "
            f"{len(FULL_DRIVERS)} run + {len(DOCUMENTED_EXCLUSIONS)} excluded = "
            f"{len(discover_drivers())} discovered sweep.py/verify.py drivers"
        )
        return 0

    python = os.environ.get("BENCH_PYTHON", sys.executable)
    timeout_s = int(os.environ.get("PERI_CI_BENCH_TIMEOUT", "14400"))
    timeout_arg = None if timeout_s <= 0 else timeout_s
    failures: list[str] = []

    print(f"dev_soil_peri CI validation ({args.suite}):")
    for driver in drivers:
        driver_path, extra_args = driver
        print(f"  RUN {format_driver(driver)}")
        try:
            proc = subprocess.run(
                [python, driver_path, *extra_args],
                cwd=REPO_ROOT,
                timeout=timeout_arg,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT {format_driver(driver)} after {timeout_s}s")
            failures.append(f"{format_driver(driver)} (timeout)")
            continue

        if proc.returncode == 0:
            print(f"  PASS {format_driver(driver)}")
        else:
            print(f"  FAIL {format_driver(driver)} exit={proc.returncode}")
            failures.append(f"{format_driver(driver)} (exit {proc.returncode})")

    print("\nDocumented exclusions from stock no-MPI green CI:")
    for driver, reason in DOCUMENTED_EXCLUSIONS.items():
        print(f"  SKIP {driver}: {reason}")

    if failures:
        print("\nCI VALIDATION FAILED")
        for failure in failures:
            print(f"  {failure}")
        return 1

    print("\nCI VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
