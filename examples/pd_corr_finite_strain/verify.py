#!/usr/bin/env python3
"""Validation gate for non-ordinary state-based (correspondence) peridynamics
under homogeneous finite strain and small-strain reduction to LPS.

Compares interior-point Cauchy stress and strain energy from `soil_peri_corr`
(compressible Bonet & Wood neo-Hookean hyperelasticity) against the independent
closed-form analytic reference in `reference.py` for:

  - homogeneous finite uniaxial stretch (confined and unconfined, compression
    and tension up to 50% stretch) across four Poisson ratios;
  - homogeneous finite simple shear up to gamma = 0.50 (including the finite-
    strain Poynting normal stress sigma_11 = mu * gamma^2);
  - finite rigid-body rotation (frame indifference / objectivity);
  - small-strain agreement with the ordinary state-based LPS model
    (`soil_peri_state`) on the same lattice and bond family, including m-convergence
    and O(eps) asymptotic convergence to linear elasticity.

CHECKS, with every band stated here and derived *before* the run:

  A. DEFORMATION GRADIENT RECOVERY.  max_i ||F_i - F_exact||_F <= 1e-11 on all
     interior points, and n_valid_int == n_interior.  For any affine map
     y = F X, the shape-tensor inverse K^{-1} reproduces F algebraically; the
     band covers f64 rounding across the ~120-bond family and 3x3 inversion.

  B. FINITE UNIAXIAL STRETCH (CONFINED & UNCONFINED).
     ||sigma_corr - sigma_ref||_F / ||sigma_ref||_F <= 1e-10,
     interior spatial spread / ||sigma_ref||_F <= 1e-10,
     Cauchy asymmetry / ||sigma_ref||_F <= 1e-11,
     energy density |W_corr - W_ref| / W_ref <= 1e-10,
     and for unconfined uniaxial stretch max(|s22|, |s33|) / |s11| <= 1e-10.
     Checked over nu in {0.0, 0.25, 0.30, 0.35}.

  C. FINITE SIMPLE SHEAR & POYNTING NORMAL STRESS.
     ||sigma_corr - sigma_ref||_F / ||sigma_ref||_F <= 1e-10 for
     gamma in {0.10, 0.25, 0.50}; explicitly verifies the quadratic Poynting
     normal stress sigma_11 = mu * gamma^2 to 1e-10 relative, shear stress
     sigma_12 = mu * gamma to 1e-10 relative, and zero components <= 1e-10
     relative to mu * gamma.

  D. FINITE RIGID-BODY ROTATION OBJECTIVITY.
     Under a 45-degree rotation, ||sigma_corr||_F / E <= 1e-12,
     |W_corr| / E <= 1e-12, and deep-interior force residual <= 1e-11.

  E. DEEP-INTERIOR FORCE EQUILIBRIUM & STABILISATION INVARIANCE.
     Under homogeneous affine deformation, P is spatially uniform and the
     non-affine stabilisation state z = y - F xi vanishes identically.
     Deep-interior normalised residual f_deep_rel <= 1e-10, global net force
     f_net_rel <= 1e-12, and stabilisation_coeff = 0.1 matches
     stabilisation_coeff = 0.0 to 1e-12 in Cauchy stress.

  F. SMALL-STRAIN AGREEMENT WITH LPS (`soil_peri_state`).
     At eps = 1e-5 (nu = 0.30):
       F1. Hydrostatic: |W_corr - W_lps| / W_lps <= 1e-4 and
           |W_corr - W_lin| / W_lin <= 1e-4 (LPS has zero quadrature error in
           dilatation; neo-Hookean differs from linear elasticity by O(eps)).
       F2. Uniaxial & simple shear at m = 3:
           |W_corr - W_lin| / W_lin <= 1e-4,
           ||sigma_corr - sigma_lin||_F / ||sigma_lin||_F <= 1e-4, and
           |W_corr - W_lps| / W_lps <= 2.0e-2 (reflecting the known O(1/m^2)
           one-point sphere-quadrature error of LPS in shear, ~1.15% at m = 3).
       F3. m-convergence of corr vs LPS agreement (m = 2, 3, 4):
           |W_corr - W_lps| / W_lps in small simple shear decreases
           monotonically and is <= 2.0e-3 at m = 4.
       F4. Asymptotic O(eps) convergence to linear elasticity over
           eps in {1e-2, 1e-3, 1e-4, 1e-5}: log-log slope of
           ||sigma_corr - sigma_lin||_F / ||sigma_lin||_F vs eps in [0.9, 1.1]
           for both uniaxial stretch and simple shear.

Run from the repository root:
    python3 examples/pd_corr_finite_strain/verify.py
Exit code 0 = ALL CHECKS PASSED.
"""

import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import host_label  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import reference as ref  # noqa: E402

EXAMPLE = "pd_corr_finite_strain"
BASE_CONFIG = os.path.join(HERE, "config.toml")
OUTDIR = os.path.join(HERE, "out")

# --- Pre-stated pass bands (derived before running) -------------------------
NU_SWEEP = [0.0, 0.25, 0.30, 0.35]
M_LADDER = [2.0, 3.0, 4.0]
DEFAULT_NU = 0.30
DEFAULT_M = 3.0

TOL_F_ERR = 1.0e-11            # A: deformation gradient recovery
TOL_CAUCHY_REL = 1.0e-10       # B, C: Cauchy stress relative Frobenius error
TOL_SPREAD_REL = 1.0e-10       # B, C: interior spatial uniformity
TOL_ASYM_REL = 1.0e-11         # B, C: Cauchy stress symmetry
TOL_ENERGY_REL = 1.0e-10       # B, C: strain energy density relative error
TOL_ROT_STRESS = 1.0e-12       # D: rigid rotation stress / E
TOL_ROT_ENERGY = 1.0e-12       # D: rigid rotation energy / E
TOL_ROT_FORCE = 1.0e-11        # D: rigid rotation deep-interior force rel
TOL_FORCE_DEEP = 1.0e-10       # E: deep-interior patch-test force rel
TOL_FORCE_NET = 1.0e-12        # E: global linear momentum balance rel
TOL_STAB_DIFF = 1.0e-12        # E: g=0.1 vs g=0.0 Cauchy stress diff
TOL_SMALL_HYDRO = 1.0e-4       # F1: small-strain hydrostatic corr vs LPS & lin
TOL_SMALL_LIN = 1.0e-4         # F2: small-strain corr vs linear elasticity
TOL_SMALL_LPS_M3 = 2.0e-2      # F2: small-strain corr vs LPS at m = 3
TOL_SMALL_LPS_M4 = 2.0e-3      # F3: small-strain corr vs LPS at m = 4
SLOPE_LO = 0.90                # F4: O(eps) convergence slope lower bound
SLOPE_HI = 1.10                # F4: O(eps) convergence slope upper bound

CARGO_RUN = [
    "cargo", "run", "--release", "--no-default-features",
    "--features", "precision-double", "--example", EXAMPLE, "--",
]


def run_cmd(cmd, timeout=1800, env=None):
    full = None
    if env:
        full = dict(os.environ)
        full.update(env)
    return subprocess.run(
        cmd, cwd=REPO, text=True, capture_output=True, timeout=timeout, env=full
    )


def build():
    print(f"building {EXAMPLE} (release, --no-default-features)...")
    r = run_cmd([
        "cargo", "build", "--release", "--no-default-features",
        "--features", "precision-double", "--example", EXAMPLE,
    ])
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit("BUILD FAILED")


def make_config(nu: float, m_ratio: float, stab: float, path: str):
    with open(BASE_CONFIG) as f:
        text = f.read()
    cells = 20
    dx = 0.001
    extent = cells * dx
    delta = m_ratio * dx
    text = re.sub(r"(?m)^poisson_ratio\s*=.*$", f"poisson_ratio = {nu:.17g}", text)
    text = re.sub(r"(?m)^horizon\s*=.*$", f"horizon = {delta:.17g}", text)
    text = re.sub(r"(?m)^spacing\s*=.*$", f"spacing = {dx:.17g}", text)
    text = re.sub(r"(?m)^stabilisation_coeff\s*=.*$", f"stabilisation_coeff = {stab:.17g}", text)
    text = re.sub(r"(?m)^bin_size\s*=.*$", f"bin_size = {1.05 * delta:.17g}", text)
    text = re.sub(
        r"(?m)^max\s*=\s*\[.*$",
        f"max = [{extent:.17g}, {extent:.17g}, {extent:.17g}]",
        text,
    )
    with open(path, "w") as f:
        f.write(text)


def parse_output(out: str):
    res = {"corr_cases": {}, "lps_cases": {}}
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        kv = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    kv[k] = float(v)
                except ValueError:
                    kv[k] = v
        if kind in ("CONFIG", "MESH", "MATERIAL"):
            res[kind.lower()] = kv
        elif kind == "CORR_CASE":
            res["corr_cases"][kv["name"]] = kv
        elif kind == "LPS_CASE":
            res["lps_cases"][kv["name"]] = kv
    return res


def run_case(label: str, nu: float, m_ratio: float, stab: float, model: str = "corr"):
    os.makedirs(OUTDIR, exist_ok=True)
    cfg_path = os.path.join(OUTDIR, f"config_{label}_{model}.toml")
    log_path = os.path.join(OUTDIR, f"run_{label}_{model}.log")
    make_config(nu, m_ratio, stab, cfg_path)
    r = run_cmd(CARGO_RUN + [cfg_path], env={"PERI_MODEL": model})
    with open(log_path, "w") as f:
        f.write(r.stdout)
        if r.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(r.stderr)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        sys.exit(f"RUN FAILED for {label} ({model}, rc={r.returncode})")
    return parse_output(r.stdout)


def sigma_from_kv(kv):
    return [
        [kv["s11"], kv["s12"], kv["s13"]],
        [kv["s12"], kv["s22"], kv["s23"]],
        [kv["s13"], kv["s23"], kv["s33"]],
    ]


def log_log_slope(xs, ys) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    den = sum((x - mx) ** 2 for x in lx)
    return num / den


def main():
    build()

    failures = []
    report = {
        "host": host_label(),
        "arch": os.uname().machine,
        "nu_sweep": {},
        "m_ladder": {},
        "stabilisation_check": {},
        "asymptotic_slope": {},
        "checks": {},
    }

    def check(name: str, passed: bool, detail: str):
        report["checks"][name] = {"passed": passed, "detail": detail}
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
        if not passed:
            failures.append(f"{name}: {detail}")

    # 1. Run nu sweep at m = 3, g = 0.1
    runs_nu = {}
    for nu in NU_SWEEP:
        label = f"nu{nu:.2f}_m{DEFAULT_M:.0f}_g0.1"
        print(f"running {label}...")
        runs_nu[nu] = run_case(label, nu, DEFAULT_M, 0.1)

    # 2. Run m ladder at nu = 0.30, g = 0.1 (reuse m = 3 for corr) + LPS runs for all m
    runs_m = {DEFAULT_M: runs_nu[DEFAULT_NU]}
    runs_lps_m = {}
    for m_val in M_LADDER:
        label = f"nu{DEFAULT_NU:.2f}_m{m_val:.0f}_g0.1"
        if m_val != DEFAULT_M:
            print(f"running {label} (corr)...")
            runs_m[m_val] = run_case(label, DEFAULT_NU, m_val, 0.1, model="corr")
        print(f"running {label} (lps)...")
        runs_lps_m[m_val] = run_case(label, DEFAULT_NU, m_val, 0.1, model="lps")

    # 3. Run unstabilised case (g = 0.0) at nu = 0.30, m = 3.0
    label_g0 = f"nu{DEFAULT_NU:.2f}_m{DEFAULT_M:.0f}_g0.0"
    print(f"running {label_g0} (corr)...")
    run_g0 = run_case(label_g0, DEFAULT_NU, DEFAULT_M, 0.0, model="corr")

    print("\n=== Verification Checks ===")

    # --- Check A: Deformation gradient recovery & validity across all runs ---
    max_f_err_all = 0.0
    validity_ok = True
    for label, res in (
        [(f"nu={nu}", r) for nu, r in runs_nu.items()]
        + [(f"m={m}", r) for m, r in runs_m.items() if m != DEFAULT_M]
        + [("g=0", run_g0)]
    ):
        n_int = int(res["mesh"]["n_interior"])
        for cname, kv in res["corr_cases"].items():
            max_f_err_all = max(max_f_err_all, kv["f_err_max"])
            if int(kv["n_valid_int"]) != n_int:
                validity_ok = False
    check(
        "A_def_grad_recovery",
        validity_ok and max_f_err_all <= TOL_F_ERR,
        f"max ||F_i - F_exact||_F = {max_f_err_all:.3e} (band <= {TOL_F_ERR:.1e}), all_valid={validity_ok}",
    )

    # --- Check B: Finite uniaxial stretch (confined & unconfined) across nu ---
    max_uni_cauchy = 0.0
    max_uni_spread = 0.0
    max_uni_asym = 0.0
    max_uni_energy = 0.0
    max_unconf_lat = 0.0
    for nu, res in runs_nu.items():
        E = res["material"]["E"]
        lam, mu, _ = ref.lame_parameters(E, nu)
        nu_rec = {}
        for cname, kv in res["corr_cases"].items():
            kind = kv["kind"]
            if kind not in ("uniaxial_confined", "uniaxial_unconfined"):
                continue
            lam1 = kv["param"]
            sigma_num = sigma_from_kv(kv)
            if kind == "uniaxial_confined":
                f_ex = [[lam1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                sigma_ref = ref.confined_uniaxial_cauchy(lam1, lam, mu)
            else:
                lam2_ref, sigma_ref = ref.unconfined_uniaxial_cauchy(lam1, lam, mu)
                f_ex = [[lam1, 0.0, 0.0], [0.0, lam2_ref, 0.0], [0.0, 0.0, lam2_ref]]
                lat_ratio = max(abs(kv["s22"]), abs(kv["s33"])) / abs(sigma_ref[0][0])
                max_unconf_lat = max(max_unconf_lat, lat_ratio)
            w_ref = ref.neo_hookean_energy(f_ex, lam, mu)
            s_norm = ref.mat_frob(sigma_ref)
            rel_s = ref.mat_frob(ref.mat_sub(sigma_num, sigma_ref)) / s_norm
            rel_sp = kv["sigma_spread_max"] / s_norm
            rel_as = kv["sigma_asym_max"] / s_norm
            rel_w = abs(kv["w_corr"] - w_ref) / abs(w_ref)
            max_uni_cauchy = max(max_uni_cauchy, rel_s)
            max_uni_spread = max(max_uni_spread, rel_sp)
            max_uni_asym = max(max_uni_asym, rel_as)
            max_uni_energy = max(max_uni_energy, rel_w)
            nu_rec[cname] = {
                "cauchy_rel_err": rel_s,
                "energy_rel_err": rel_w,
                "s11_num": kv["s11"],
                "s11_ref": sigma_ref[0][0],
            }
        report["nu_sweep"][f"{nu:.2f}"] = nu_rec

    check(
        "B_finite_uniaxial_cauchy",
        (
            max_uni_cauchy <= TOL_CAUCHY_REL
            and max_uni_spread <= TOL_SPREAD_REL
            and max_uni_asym <= TOL_ASYM_REL
            and max_uni_energy <= TOL_ENERGY_REL
            and max_unconf_lat <= TOL_CAUCHY_REL
        ),
        (
            f"max_cauchy_rel={max_uni_cauchy:.3e} (<= {TOL_CAUCHY_REL:.1e}), "
            f"spread={max_uni_spread:.3e}, asym={max_uni_asym:.3e}, "
            f"energy={max_uni_energy:.3e}, unconf_lat={max_unconf_lat:.3e}"
        ),
    )

    # --- Check C: Finite simple shear & Poynting normal stress across nu ---
    max_sh_cauchy = 0.0
    max_sh_poynting = 0.0
    max_sh_s12 = 0.0
    max_sh_zero = 0.0
    max_sh_energy = 0.0
    for nu, res in runs_nu.items():
        E = res["material"]["E"]
        lam, mu, _ = ref.lame_parameters(E, nu)
        for cname, kv in res["corr_cases"].items():
            if kv["kind"] != "simple_shear":
                continue
            gamma = kv["param"]
            f_ex = [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            sigma_ref = ref.simple_shear_cauchy(gamma, mu)
            sigma_num = sigma_from_kv(kv)
            w_ref = ref.neo_hookean_energy(f_ex, lam, mu)
            s_norm = ref.mat_frob(sigma_ref)
            rel_s = ref.mat_frob(ref.mat_sub(sigma_num, sigma_ref)) / s_norm
            poynting_ref = mu * gamma * gamma
            s12_ref = mu * gamma
            rel_poynting = abs(kv["s11"] - poynting_ref) / poynting_ref
            rel_s12 = abs(kv["s12"] - s12_ref) / s12_ref
            zero_rel = max(
                abs(kv["s22"]), abs(kv["s33"]), abs(kv["s13"]), abs(kv["s23"])
            ) / s12_ref
            rel_w = abs(kv["w_corr"] - w_ref) / abs(w_ref)
            max_sh_cauchy = max(max_sh_cauchy, rel_s)
            max_sh_poynting = max(max_sh_poynting, rel_poynting)
            max_sh_s12 = max(max_sh_s12, rel_s12)
            max_sh_zero = max(max_sh_zero, zero_rel)
            max_sh_energy = max(max_sh_energy, rel_w)
            report["nu_sweep"][f"{nu:.2f}"][cname] = {
                "cauchy_rel_err": rel_s,
                "poynting_rel_err": rel_poynting,
                "s11_num": kv["s11"],
                "s11_ref": poynting_ref,
                "s12_num": kv["s12"],
                "s12_ref": s12_ref,
            }

    check(
        "C_finite_simple_shear_poynting",
        (
            max_sh_cauchy <= TOL_CAUCHY_REL
            and max_sh_poynting <= TOL_CAUCHY_REL
            and max_sh_s12 <= TOL_CAUCHY_REL
            and max_sh_zero <= TOL_CAUCHY_REL
            and max_sh_energy <= TOL_ENERGY_REL
        ),
        (
            f"max_cauchy_rel={max_sh_cauchy:.3e}, poynting_rel={max_sh_poynting:.3e}, "
            f"s12_rel={max_sh_s12:.3e}, zero_comp_rel={max_sh_zero:.3e}, "
            f"energy_rel={max_sh_energy:.3e} (band <= {TOL_CAUCHY_REL:.1e})"
        ),
    )

    # --- Check D: Finite rigid-body rotation objectivity ---
    max_rot_s = 0.0
    max_rot_w = 0.0
    max_rot_f = 0.0
    for nu, res in runs_nu.items():
        E = res["material"]["E"]
        kv = res["corr_cases"]["rigid_rotation_45deg"]
        s_norm = ref.mat_frob(sigma_from_kv(kv)) / E
        w_norm = abs(kv["w_corr"]) / E
        max_rot_s = max(max_rot_s, s_norm)
        max_rot_w = max(max_rot_w, w_norm)
        max_rot_f = max(max_rot_f, kv["f_deep_rel"])

    check(
        "D_rigid_rotation_objectivity",
        (
            max_rot_s <= TOL_ROT_STRESS
            and max_rot_w <= TOL_ROT_ENERGY
            and max_rot_f <= TOL_ROT_FORCE
        ),
        (
            f"||sigma||/E={max_rot_s:.3e} (<= {TOL_ROT_STRESS:.1e}), "
            f"|W|/E={max_rot_w:.3e} (<= {TOL_ROT_ENERGY:.1e}), "
            f"f_deep_rel={max_rot_f:.3e} (<= {TOL_ROT_FORCE:.1e})"
        ),
    )

    # --- Check E: Deep-interior equilibrium & stabilisation invariance ---
    max_f_deep = 0.0
    max_f_net = 0.0
    for res in list(runs_nu.values()) + [run_g0]:
        for cname, kv in res["corr_cases"].items():
            if kv["kind"] in ("uniaxial_confined", "uniaxial_unconfined", "simple_shear"):
                max_f_deep = max(max_f_deep, kv["f_deep_rel"])
                max_f_net = max(max_f_net, kv["f_net_rel"])

    max_stab_stress_diff = 0.0
    res_g01 = runs_nu[DEFAULT_NU]
    for cname, kv01 in res_g01["corr_cases"].items():
        if kv01["kind"] not in ("uniaxial_confined", "uniaxial_unconfined", "simple_shear"):
            continue
        kv00 = run_g0["corr_cases"][cname]
        s01 = sigma_from_kv(kv01)
        s00 = sigma_from_kv(kv00)
        diff = ref.mat_frob(ref.mat_sub(s01, s00)) / ref.mat_frob(s01)
        max_stab_stress_diff = max(max_stab_stress_diff, diff)
    report["stabilisation_check"] = {
        "max_f_deep_rel": max_f_deep,
        "max_f_net_rel": max_f_net,
        "max_stab_stress_diff": max_stab_stress_diff,
    }
    check(
        "E_equilibrium_and_stabilisation",
        (
            max_f_deep <= TOL_FORCE_DEEP
            and max_f_net <= TOL_FORCE_NET
            and max_stab_stress_diff <= TOL_STAB_DIFF
        ),
        (
            f"f_deep_rel={max_f_deep:.3e} (<= {TOL_FORCE_DEEP:.1e}), "
            f"f_net_rel={max_f_net:.3e} (<= {TOL_FORCE_NET:.1e}), "
            f"g=0.1_vs_0.0_stress_diff={max_stab_stress_diff:.3e}"
        ),
    )

    # --- Check F: Small-strain agreement with LPS (`soil_peri_state`) ---
    res_def = runs_nu[DEFAULT_NU]
    res_lps_def = runs_lps_m[DEFAULT_M]
    E_def = res_def["material"]["E"]
    lam_def, mu_def, _ = ref.lame_parameters(E_def, DEFAULT_NU)

    # F1: Hydrostatic small strain
    corr_h = res_def["corr_cases"]["small_hydrostatic"]
    lps_h = res_lps_def["lps_cases"]["small_hydrostatic"]
    eps_h = corr_h["param"]
    f_h = [[1.0 + eps_h, 0.0, 0.0], [0.0, 1.0 + eps_h, 0.0], [0.0, 0.0, 1.0 + eps_h]]
    w_lin_h = ref.linear_elastic_energy(f_h, lam_def, mu_def)
    rel_h_lps = abs(corr_h["w_corr"] - lps_h["w_lps"]) / lps_h["w_lps"]
    rel_h_lin = abs(corr_h["w_corr"] - w_lin_h) / w_lin_h
    check(
        "F1_small_strain_hydrostatic_vs_lps",
        rel_h_lps <= TOL_SMALL_HYDRO and rel_h_lin <= TOL_SMALL_HYDRO,
        (
            f"|W_corr - W_lps|/W_lps={rel_h_lps:.3e}, "
            f"|W_corr - W_lin|/W_lin={rel_h_lin:.3e} (band <= {TOL_SMALL_HYDRO:.1e})"
        ),
    )

    # F2: Uniaxial & simple shear small strain at m = 3
    f2_ok = True
    f2_parts = []
    for cname, f_mat in [
        ("small_uniaxial", [[1.0 + eps_h, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ("small_shear", [[1.0, eps_h, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ]:
        lps_c = res_lps_def["lps_cases"][cname]
        corr_c = res_def["corr_cases"][cname]
        w_lin = ref.linear_elastic_energy(f_mat, lam_def, mu_def)
        s_lin = ref.linear_elastic_cauchy(f_mat, lam_def, mu_def)
        s_num = sigma_from_kv(corr_c)
        rel_w_lin = abs(corr_c["w_corr"] - w_lin) / w_lin
        rel_s_lin = ref.mat_frob(ref.mat_sub(s_num, s_lin)) / ref.mat_frob(s_lin)
        rel_w_lps = abs(corr_c["w_corr"] - lps_c["w_lps"]) / lps_c["w_lps"]
        if not (rel_w_lin <= TOL_SMALL_LIN and rel_s_lin <= TOL_SMALL_LIN and rel_w_lps <= TOL_SMALL_LPS_M3):
            f2_ok = False
        f2_parts.append(
            f"{cname}: corr_vs_lin_W={rel_w_lin:.3e}, corr_vs_lin_sig={rel_s_lin:.3e}, corr_vs_lps_W={rel_w_lps:.3e}"
        )
    check("F2_small_strain_shear_uniaxial_vs_lps", f2_ok, "; ".join(f2_parts))

    # F3: m-convergence of corr vs LPS in small simple shear (m = 2, 3, 4)
    shear_lps_errs = []
    for m_val in M_LADDER:
        w_corr_m = runs_m[m_val]["corr_cases"]["small_shear"]["w_corr"]
        w_lps_m = runs_lps_m[m_val]["lps_cases"]["small_shear"]["w_lps"]
        err_m = abs(w_corr_m - w_lps_m) / w_lps_m
        shear_lps_errs.append(err_m)
        report["m_ladder"][f"m={m_val:.0f}"] = {
            "w_corr": w_corr_m,
            "w_lps": w_lps_m,
            "rel_diff": err_m,
        }
    monotone = all(shear_lps_errs[i + 1] < shear_lps_errs[i] for i in range(len(shear_lps_errs) - 1))
    check(
        "F3_m_convergence_corr_vs_lps",
        monotone and shear_lps_errs[-1] <= TOL_SMALL_LPS_M4,
        (
            f"small_shear |W_corr - W_lps|/W_lps: "
            + ", ".join(f"m={m:.0f}:{e:.3e}" for m, e in zip(M_LADDER, shear_lps_errs))
            + f" (monotone={monotone}, m=4 band <= {TOL_SMALL_LPS_M4:.1e})"
        ),
    )

    # F4: Asymptotic O(eps) convergence of neo-Hookean correspondence to linear elasticity
    eps_ladder = [(2, 1.0e-2), (3, 1.0e-3), (4, 1.0e-4), (5, 1.0e-5)]
    f4_ok = True
    f4_parts = []
    for mode in ("uniaxial", "shear"):
        errs = []
        for exp, e in eps_ladder:
            cname = f"ladder_{mode}_1e-{exp}"
            kv = res_def["corr_cases"][cname]
            if mode == "uniaxial":
                f_mat = [[1.0 + e, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            else:
                f_mat = [[1.0, e, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            s_lin = ref.linear_elastic_cauchy(f_mat, lam_def, mu_def)
            s_num = sigma_from_kv(kv)
            rel_err = ref.mat_frob(ref.mat_sub(s_num, s_lin)) / ref.mat_frob(s_lin)
            errs.append(rel_err)
        eps_vals = [e for _, e in eps_ladder]
        slope = log_log_slope(eps_vals, errs)
        report["asymptotic_slope"][mode] = {
            "eps": eps_vals,
            "cauchy_rel_err_vs_linear": errs,
            "slope": slope,
        }
        if not (SLOPE_LO <= slope <= SLOPE_HI):
            f4_ok = False
        f4_parts.append(f"{mode}: slope={slope:.4f} (errs={[f'{x:.2e}' for x in errs]})")
    check(
        "F4_asymptotic_linear_convergence",
        f4_ok,
        "; ".join(f4_parts) + f" (band [{SLOPE_LO}, {SLOPE_HI}])",
    )

    report["passed"] = len(failures) == 0
    report_path = os.path.join(OUTDIR, "finite_strain_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to {report_path}")

    if failures:
        print("\nFAILED CHECKS:")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)
    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
