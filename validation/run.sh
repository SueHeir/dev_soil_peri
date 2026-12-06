#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${BENCH_PYTHON:=python3}"

echo "=== dev_soil_peri validation set ==="
"$BENCH_PYTHON" examples/bb_plate_fracture/verify.py
"$BENCH_PYTHON" examples/peri_family_consistency/sweep.py
"$BENCH_PYTHON" examples/st_moduli_recovery/verify.py
"$BENCH_PYTHON" examples/st_bond_based_equivalence/verify.py
"$BENCH_PYTHON" examples/st_bar_convergence/sweep.py
"$BENCH_PYTHON" examples/pd_corr_zero_energy/verify.py
"$BENCH_PYTHON" examples/pd_strain_permeability/verify.py
echo "ALL VALIDATIONS PASSED"
