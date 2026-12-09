#!/usr/bin/env python3
"""Coarse-rung (dx = 2.25 mm) sensitivity diagnostic for the Kalthoff-Winkler
crack angle. NOT a gate: it explains the gated result by varying one modelling
input at a time against the committed baseline (nu = 0.30, s0 from G0,
damage_weighted_volume = "reference", surface_correction = "none").

Variants:
  baseline   - the gated configuration
  nu025      - nu = 0.25 (LPS reduces to the bond-based model), s0 from G0 at that K
  s0match    - nu = 0.30 but with the nu = 0.25 critical stretch
  dwv_current- damage_weighted_volume = "current"
  surf_energy- surface_correction = "energy"
  v32        - loading: 32 m/s on the same two rows (Silling's 2002 rigid-impactor
               speed instead of the 16.5 m/s equal-impedance half speed)
  v22_rows3  - loading: 22 m/s on three rows (the PeriPy, arXiv 2105.04150, setup)

  --case picks the base rung (default "coarse"); results for a non-default
  base rung go to sensitivity_<case>.json.

Usage:
  python3 examples/bench_kalthoff_winkler/sensitivity.py [--binary PATH]
Writes sensitivity.json next to this script.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import sweep  # noqa: E402
from _common import build_example, run_cmd, run_mpi_example  # noqa: E402


LOADING = {"v32": (32.0, 2), "v22_rows3": (22.0, 3)}


def config_for(variant: str, field_csv: Path, case: str = "coarse") -> str:
    spec = sweep.CASES[case]
    nu_saved, k_saved = sweep.POISSON_RATIO, sweep.BULK_MOD
    try:
        if variant == "nu025":
            sweep.POISSON_RATIO = 0.25
            sweep.BULK_MOD = sweep.YOUNGS_MOD / (3.0 * (1.0 - 2.0 * 0.25))
        text = sweep.render_config(spec, grid=tuple(spec.get("grid", (1, 1, 1))), field_csv=str(field_csv))
    finally:
        sweep.POISSON_RATIO, sweep.BULK_MOD = nu_saved, k_saved
    if variant == "s0match":
        k25 = sweep.YOUNGS_MOD / (3.0 * (1.0 - 2.0 * 0.25))
        s0 = sweep.lps_critical_stretch(sweep.FRACTURE_ENERGY, k25, spec["m"] * spec["dx"])
        text = re.sub(r"(?m)^critical_stretch = .*$", f"critical_stretch = {s0:.16e}", text)
    elif variant == "dwv_current":
        text = text.replace('damage_weighted_volume = "reference"', 'damage_weighted_volume = "current"')
    elif variant == "surf_energy":
        text = text.replace('surface_correction = "none"', 'surface_correction = "energy"')
    elif variant in LOADING:
        vel, rows = LOADING[variant]
        text = re.sub(r"(?m)^impact_vel = .*$", f"impact_vel = {vel}", text)
        text = re.sub(r"(?m)^impact_depth = .*$", f"impact_depth = {rows * spec['dx']:.8f}", text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, default=None)
    ap.add_argument("--case", default="coarse", choices=list(sweep.CASES))
    ap.add_argument("--variants", nargs="+", default=None)
    args = ap.parse_args()
    variants = args.variants or [
        "baseline", "nu025", "s0match", "dwv_current", "surf_energy", "v32", "v22_rows3"
    ]
    spec = sweep.CASES[args.case]
    ranks = 1
    for g in spec.get("grid", (1, 1, 1)):
        ranks *= g
    if ranks == 1:
        binary = args.binary or build_example(
            sweep.EXAMPLE, release=True, no_default_features=True, features=["precision-double"]
        )
    else:
        binary = args.binary or build_example(sweep.EXAMPLE, release=True)
    out_dir = sweep.OUT_DIR / f"sensitivity_{args.case}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = HERE / ("sensitivity.json" if args.case == "coarse" else f"sensitivity_{args.case}.json")
    results = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    for variant in variants:
        csv_path = out_dir / f"{variant}.csv"
        cfg = out_dir / f"{variant}.toml"
        cfg.write_text(config_for(variant, csv_path, args.case), encoding="utf-8")
        if ranks == 1:
            proc = run_cmd([str(binary), str(cfg)], timeout=int(spec["max_secs"]) + 300)
        else:
            proc = run_mpi_example(
                binary, cfg, ranks, oversubscribe=True, timeout=int(spec["max_secs"]) + 300
            )
        if proc.returncode != 0:
            raise SystemExit(f"variant {variant} failed: {proc.stderr[-1000:]}")
        setup, history = sweep.parse_log(proc.stdout)
        if ranks > 1:
            with csv_path.open("w", encoding="utf-8") as out:
                for r in range(ranks):
                    part = Path(f"{csv_path}.rank{r}")
                    lines = part.read_text(encoding="utf-8").splitlines(keepends=True)
                    out.writelines(lines if r == 0 else lines[1:])
                    part.unlink()
        a = sweep.analyze_crack_field(csv_path, setup)
        _, v = sweep.estimate_crack_speed(history, setup["delta"])
        results[variant] = {
            "nu": setup["nu"],
            "s0": setup["s0"],
            "angle_origin_deg": a["mean_origin_deg"],
            "angle_pca_deg": a["mean_pca_deg"],
            "r_max_m": a["r_left_max"],
            "v_crack_m_s": v,
        }
        print(
            f"{variant:12s} nu={setup['nu']:.2f} s0={setup['s0']:.4e} "
            f"angle={a['mean_origin_deg']:.2f} pca={a['mean_pca_deg']:.2f} v={v:.0f}"
        )
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
