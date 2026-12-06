"""Analytic reference solution for Mandel's problem in 2D plane-strain linear poroelasticity.

Application-neutral, standard-library-only reference implementation for
dev_soil_peri. Models a rectangular poroelastic specimen of width 2a (-a <= x <= a)
and height 2b (-b <= z <= b) compressed between rigid, frictionless, impermeable
plates under a suddenly applied constant compressive force 2F per unit out-of-plane
length, with laterally drained boundaries at x = +/- a.

Primary references:
- Mandel, J. (1953). Consolidation des sols (Étude mathématique). Géotechnique,
  3(7), 287-299, doi:10.1680/geot.1953.3.7.287.
- Cheng, A. H.-D., & Detournay, E. (1988). A direct boundary element method for
  plane strain poroelasticity. Int. J. Numer. Anal. Methods Geomech., 12(5),
  551-572, doi:10.1002/nag.1610120508.
- Abousleiman, Y., Cheng, A. H.-D., Cui, L., Detournay, E., & Roegiers, J.-C.
  (1996). Mandel's problem revisited. Géotechnique, 46(2), 187-195,
  doi:10.1680/geot.1996.46.2.187.
- Cheng, A. H.-D. (2016). Poroelasticity. Springer (Theory and Applications of
  Transport in Porous Media, Vol. 27), Ch. 7, ISBN 978-3-319-25200-1,
  doi:10.1007/978-3-319-25202-5.
"""

import argparse
import json
import math
import sys


def validate_parameters(G, nu, nu_u, B, c, a=1.0, b=1.0):
    """Validate physical poroelastic and geometric parameters.

    Checks standard thermodynamic/elastic admissibility bounds:
    - G > 0 (shear modulus)
    - -1 < nu < nu_u <= 0.5 (drained and undrained Poisson's ratios)
    - 0 < B <= 1 (Skempton's pore pressure coefficient)
    - c > 0 (consolidation/diffusivity coefficient)
    - a > 0, b > 0 (specimen half-width and half-height)

    Source: Biot, M. A. (1941), J. Appl. Phys. 12(2), 155-164,
    doi:10.1063/1.1712886; Wang, H. F. (2000), Theory of Linear Poroelasticity,
    Princeton University Press, Ch. 2-3, doi:10.1515/9781400885688;
    Cheng, A. H.-D. (2016), Poroelasticity, Springer, Ch. 2,
    doi:10.1007/978-3-319-25202-5.
    """
    if G <= 0.0:
        raise ValueError(f"Shear modulus G must be positive, got {G}")
    if not (-1.0 < nu < nu_u <= 0.5):
        raise ValueError(
            f"Poisson's ratios must satisfy -1 < nu < nu_u <= 0.5, got nu={nu}, nu_u={nu_u}"
        )
    if not (0.0 < B <= 1.0):
        raise ValueError(f"Skempton's B must satisfy 0 < B <= 1, got {B}")
    if c <= 0.0:
        raise ValueError(f"Consolidation coefficient c must be positive, got {c}")
    if a <= 0.0:
        raise ValueError(f"Half-width a must be positive, got {a}")
    if b <= 0.0:
        raise ValueError(f"Half-height b must be positive, got {b}")


def _default_n_terms(tau):
    """Choose series truncation N so exp(-alpha_N^2 * tau) < ~2e-16."""
    if tau <= 0.0:
        raise ValueError(f"Dimensionless time tau must be positive, got {tau}")
    return max(50, int(math.ceil(6.0 / (math.pi * math.sqrt(tau)))) + 10)


def mandel_root(n, nu, nu_u, tol=1e-14, max_iter=100):
    """Compute the n-th positive root alpha_n of Mandel's characteristic equation.

    Formula:
        tan(alpha_n) = beta * alpha_n,   where beta = (1 - nu) / (nu_u - nu) > 1.

    Each positive root lies strictly in the bracket:
        (n - 1) * pi < alpha_n < (n - 1/2) * pi   for n = 1, 2, 3, ...

    For numerical robustness without tangent poles, the equation is solved in the
    equivalent smooth, strictly convex form:
        psi_n(alpha) = alpha - (n - 1/2) * pi + atan(1 / (beta * alpha)) = 0,
    using bracketed Newton-Raphson with bisection fallback.

    Source: Cheng & Detournay (1988, doi:10.1002/nag.1610120508);
    Abousleiman et al. (1996, doi:10.1680/geot.1996.46.2.187);
    Cheng (2016, Ch. 7, doi:10.1007/978-3-319-25202-5).
    """
    if n < 1 or int(n) != n:
        raise ValueError(f"Root index n must be a positive integer, got {n}")
    if not (-1.0 < nu < nu_u <= 0.5):
        raise ValueError(
            f"Poisson's ratios must satisfy -1 < nu < nu_u <= 0.5, got nu={nu}, nu_u={nu_u}"
        )

    beta = (1.0 - nu) / (nu_u - nu)
    target = (n - 0.5) * math.pi

    if n == 1:
        # psi_1 has its unique minimum at alpha_* = sqrt(beta - 1) / beta < pi / 2
        # where psi_1(alpha_*) < 0, and psi_1(pi / 2) > 0.
        lo = math.sqrt(beta - 1.0) / beta
        hi = 0.5 * math.pi
        x = 0.5 * (lo + hi)
    else:
        lo = (n - 1) * math.pi
        hi = target
        x = hi - math.atan(1.0 / (beta * hi))
        if not (lo < x < hi):
            x = 0.5 * (lo + hi)

    for _ in range(max_iter):
        f = x - target + math.atan(1.0 / (beta * x))
        if f < 0.0:
            lo = x
        else:
            hi = x

        if abs(f) <= tol or (hi - lo) <= tol * max(1.0, abs(x)):
            return x

        bx = beta * x
        df = 1.0 - beta / (1.0 + bx * bx)
        if df > 0.0:
            cand = x - f / df
            if lo < cand < hi:
                x = cand
            else:
                x = 0.5 * (lo + hi)
        else:
            x = 0.5 * (lo + hi)

    return 0.5 * (lo + hi)


def mandel_roots(n_terms, nu, nu_u, tol=1e-14):
    """Compute the first n_terms positive roots alpha_1, ..., alpha_{n_terms}.

    Formula:
        tan(alpha_n) = ((1 - nu) / (nu_u - nu)) * alpha_n,   n = 1, ..., n_terms.

    Source: Cheng & Detournay (1988, doi:10.1002/nag.1610120508);
    Abousleiman et al. (1996, doi:10.1680/geot.1996.46.2.187).
    """
    if n_terms < 1:
        raise ValueError(f"n_terms must be >= 1, got {n_terms}")
    return [mandel_root(n, nu, nu_u, tol=tol) for n in range(1, n_terms + 1)]


def undrained_pressure(F, B, nu_u, a):
    """Compute the uniform initial undrained pore pressure p0 at t = 0+.

    Formula:
        p0 = F * B * (1 + nu_u) / (3 * a)

    Derived from Skempton's undrained response p = -B * sigma_kk / 3 under plane
    strain (epsilon_yy = 0, sigma_xx = 0, sigma_zz = -F / a, sigma_yy = -nu_u * F / a).

    Source: Cheng & Detournay (1988, doi:10.1002/nag.1610120508);
    Abousleiman et al. (1996, doi:10.1680/geot.1996.46.2.187);
    Cheng (2016, Ch. 7, doi:10.1007/978-3-319-25202-5).
    """
    if a <= 0.0:
        raise ValueError(f"Half-width a must be positive, got {a}")
    if not (0.0 < B <= 1.0):
        raise ValueError(f"Skempton's B must satisfy 0 < B <= 1, got {B}")
    if not (-1.0 < nu_u <= 0.5):
        raise ValueError(f"Undrained Poisson's ratio nu_u must satisfy -1 < nu_u <= 0.5, got {nu_u}")
    return F * B * (1.0 + nu_u) / (3.0 * a)


def pore_pressure(x, t, F, G, nu, nu_u, B, c, a, n_terms=None, roots=None):
    """Compute the analytic pore pressure p(x, t) for Mandel's problem.

    Formula:
        p(x, t) = 2 * p0 * sum_{n=1}^inf [
            sin(alpha_n) / (alpha_n - sin(alpha_n) * cos(alpha_n))
            * (cos(alpha_n * x / a) - cos(alpha_n))
            * exp(-alpha_n^2 * c * t / a^2)
        ]
    where p0 = F * B * (1 + nu_u) / (3 * a) and alpha_n are the positive roots of
    tan(alpha_n) = ((1 - nu) / (nu_u - nu)) * alpha_n.

    Note: Shear modulus G is validated as part of the full poroelastic input set,
    though p(x, t) is independent of G for fixed (F, B, nu, nu_u, c, a).

    Source: Cheng & Detournay (1988, doi:10.1002/nag.1610120508);
    Abousleiman et al. (1996, doi:10.1680/geot.1996.46.2.187);
    Cheng (2016, Ch. 7, doi:10.1007/978-3-319-25202-5).
    """
    validate_parameters(G, nu, nu_u, B, c, a=a)
    if abs(x) > a * (1.0 + 1e-12):
        raise ValueError(f"Coordinate x must satisfy |x| <= a, got x={x}, a={a}")
    if t < 0.0:
        raise ValueError(f"Time t must be non-negative, got {t}")

    p0 = undrained_pressure(F, B, nu_u, a)
    if t == 0.0:
        if abs(abs(x) - a) <= 1e-12 * a:
            return 0.0
        return p0

    tau = c * t / (a * a)
    needed = n_terms if n_terms is not None else _default_n_terms(tau)
    if roots is not None and len(roots) >= needed:
        alphas = roots[:needed]
    else:
        alphas = mandel_roots(needed, nu, nu_u)

    xi = x / a
    total = 0.0
    for alpha in alphas:
        exponent = alpha * alpha * tau
        if exponent > 40.0:
            break
        s = math.sin(alpha)
        c_a = math.cos(alpha)
        denom = alpha - s * c_a
        total += (s / denom) * (math.cos(alpha * xi) - c_a) * math.exp(-exponent)

    return 2.0 * p0 * total


def vertical_displacement(t, F, G, nu, nu_u, c, a, b=1.0, B=1.0, n_terms=None, roots=None):
    """Compute the vertical displacement u_z(b, t) of the top rigid plate at z = b.

    Formula:
        u_z(b, t) = [
            -F * (1 - nu) / (2 * G * a)
            + (F * (1 - nu_u) / (G * a)) * sum_{n=1}^inf [
                (sin(alpha_n) * cos(alpha_n)) / (alpha_n - sin(alpha_n) * cos(alpha_n))
                * exp(-alpha_n^2 * c * t / a^2)
            ]
        ] * b

    Sign convention: negative u_z corresponds to downward settlement under a
    compressive load 2F > 0. Setting b = 1.0 returns the uniform vertical strain
    epsilon_zz(t). At t = 0+ the exact undrained limit is -F * (1 - nu_u) * b / (2 * G * a);
    as t -> inf the drained limit is -F * (1 - nu) * b / (2 * G * a).

    Source: Cheng & Detournay (1988, doi:10.1002/nag.1610120508);
    Abousleiman et al. (1996, doi:10.1680/geot.1996.46.2.187);
    Cheng (2016, Ch. 7, doi:10.1007/978-3-319-25202-5).
    """
    validate_parameters(G, nu, nu_u, B, c, a=a, b=b)
    if t < 0.0:
        raise ValueError(f"Time t must be non-negative, got {t}")

    if t == 0.0:
        return -F * (1.0 - nu_u) * b / (2.0 * G * a)

    tau = c * t / (a * a)
    needed = n_terms if n_terms is not None else _default_n_terms(tau)
    if roots is not None and len(roots) >= needed:
        alphas = roots[:needed]
    else:
        alphas = mandel_roots(needed, nu, nu_u)

    total = 0.0
    for alpha in alphas:
        exponent = alpha * alpha * tau
        if exponent > 40.0:
            break
        s = math.sin(alpha)
        c_a = math.cos(alpha)
        denom = alpha - s * c_a
        total += (s * c_a / denom) * math.exp(-exponent)

    strain_zz = -F * (1.0 - nu) / (2.0 * G * a) + (F * (1.0 - nu_u) / (G * a)) * total
    return strain_zz * b


def selftest():
    """Run self-verification checks with explicit tolerances and print PASS/FAIL lines.

    Raises AssertionError if any check fails.
    """
    G = 1.0e9
    nu = 0.2
    nu_u = 0.4
    B = 0.8
    c = 1.0e-2
    a = 1.0
    b = 1.0
    F = 1.0e6

    p0 = undrained_pressure(F, B, nu_u, a)
    beta = (1.0 - nu) / (nu_u - nu)
    failures = []

    def run_check(name, fn):
        try:
            detail = fn()
            print(f"PASS: {name} ({detail})")
        except AssertionError as exc:
            failures.append((name, str(exc)))
            print(f"FAIL: {name} ({exc})")

    # 1. Roots strictly increasing, in expected brackets, and satisfy characteristic equation
    def check_roots():
        n_check = 50
        roots = mandel_roots(n_check, nu, nu_u)
        max_rel_res = 0.0
        for idx, alpha in enumerate(roots, start=1):
            lo = (idx - 1) * math.pi
            hi = (idx - 0.5) * math.pi
            assert lo < alpha < hi, f"root {idx} = {alpha} outside ({lo}, {hi})"
            if idx > 1:
                assert roots[idx - 2] < alpha, (
                    f"roots not strictly increasing at {idx}: {roots[idx - 2]} >= {alpha}"
                )
            # Forward error of the root, |f| / |f'| / alpha with f = tan(a) - beta*a.
            # The raw residual of tan near its pole is ill-conditioned (f' ~ (beta*a)^2),
            # so one ulp in alpha moves it far above 1e-11; the root error is what matters.
            f_val = math.tan(alpha) - beta * alpha
            f_der = 1.0 + math.tan(alpha) ** 2 - beta
            rel_res = abs(f_val / f_der) / alpha
            if rel_res > max_rel_res:
                max_rel_res = rel_res
            assert rel_res < 1e-13, f"root {idx} relative root error {rel_res:.3e} >= 1e-13"
        return f"n={n_check}, max_relative_root_error={max_rel_res:.3e} < 1e-13"

    # Precompute roots for small-time series evaluation (tau = 1e-8)
    tau_small = 1.0e-8
    t_small = tau_small * a * a / c
    n_small = _default_n_terms(tau_small)
    roots_small = mandel_roots(n_small, nu, nu_u)

    # 2. At t -> 0+, pressure is uniform equal to undrained value p0 within 1e-4 relative
    def check_initial_undrained():
        tol_rel = 1e-4
        max_rel_err = 0.0
        for x_over_a in (0.0, 0.25, 0.5, 0.75):
            p_val = pore_pressure(
                x_over_a * a, t_small, F, G, nu, nu_u, B, c, a, roots=roots_small
            )
            rel_err = abs(p_val - p0) / p0
            if rel_err > max_rel_err:
                max_rel_err = rel_err
            assert rel_err < tol_rel, (
                f"x/a={x_over_a}: rel_err={rel_err:.3e} >= {tol_rel:.1e}"
            )
        return f"tau={tau_small:.1e}, max_rel_err={max_rel_err:.3e} < {tol_rel:.1e}"

    # 3. At large time, pressure decays to zero
    def check_large_time_decay():
        tau_large = 20.0
        t_large = tau_large * a * a / c
        tol_rel = 1e-10
        max_rel = 0.0
        for x_over_a in (0.0, 0.5):
            p_val = pore_pressure(
                x_over_a * a, t_large, F, G, nu, nu_u, B, c, a, roots=roots_small
            )
            rel = abs(p_val) / p0
            if rel > max_rel:
                max_rel = rel
            assert rel < tol_rel, f"x/a={x_over_a}: |p|/p0={rel:.3e} >= {tol_rel:.1e}"
        return f"tau={tau_large}, max_|p|/p0={max_rel:.3e} < {tol_rel:.1e}"

    # 4. Mandel-Cryer effect: centre pressure at c*t/a^2 = 0.01 exceeds initial value
    def check_mandel_cryer():
        tau_mc = 0.01
        t_mc = tau_mc * a * a / c
        p_center = pore_pressure(0.0, t_mc, F, G, nu, nu_u, B, c, a, roots=roots_small)
        ratio = p_center / p0
        assert p_center > p0, f"p(0, tau=0.01)/p0 = {ratio:.6f} <= 1.0"
        return f"tau=0.01, p(0)/p0={ratio:.6f} > 1.0"

    # 5. Drained boundary condition p(a, t) = 0 within 1e-10
    def check_drained_boundary():
        tol_abs = 1e-10
        max_abs = 0.0
        for tau in (0.01, 0.1, 1.0):
            t_val = tau * a * a / c
            for x_b in (-a, a):
                p_b = pore_pressure(
                    x_b, t_val, F, G, nu, nu_u, B, c, a, roots=roots_small
                )
                if abs(p_b) > max_abs:
                    max_abs = abs(p_b)
                assert abs(p_b) < tol_abs, (
                    f"x={x_b}, tau={tau}: |p|={abs(p_b):.3e} >= {tol_abs:.1e}"
                )
        return f"max_|p(+/-a, t)|={max_abs:.3e} < {tol_abs:.1e}"

    # 6. Vertical displacement undrained (t->0+) and drained (t->inf) limits
    def check_vertical_displacement():
        uz_undrained = -F * (1.0 - nu_u) * b / (2.0 * G * a)
        uz_drained = -F * (1.0 - nu) * b / (2.0 * G * a)
        uz_small = vertical_displacement(
            t_small, F, G, nu, nu_u, c, a, b=b, B=B, roots=roots_small
        )
        t_large = 20.0 * a * a / c
        uz_large = vertical_displacement(
            t_large, F, G, nu, nu_u, c, a, b=b, B=B, roots=roots_small
        )
        err_small = abs(uz_small - uz_undrained) / abs(uz_undrained)
        err_large = abs(uz_large - uz_drained) / abs(uz_drained)
        assert err_small < 1e-3, f"undrained rel_err={err_small:.3e} >= 1e-3"
        assert err_large < 1e-10, f"drained rel_err={err_large:.3e} >= 1e-10"
        assert abs(uz_large) > abs(uz_small), "drained settlement should exceed undrained"
        return f"undrained_err={err_small:.3e} < 1e-3, drained_err={err_large:.3e} < 1e-10"

    run_check("roots_increasing_and_bracketed", check_roots)
    run_check("initial_undrained_pressure", check_initial_undrained)
    run_check("large_time_pressure_decay", check_large_time_decay)
    run_check("mandel_cryer_effect", check_mandel_cryer)
    run_check("drained_boundary_condition", check_drained_boundary)
    run_check("vertical_displacement_limits", check_vertical_displacement)

    if failures:
        summary = ", ".join(name for name, _ in failures)
        raise AssertionError(f"selftest failed ({len(failures)} checks): {summary}")


def build_table(G, nu, nu_u, B, c, a, b, F, taus, xs_over_a, n_roots=10, n_terms=None):
    """Build a JSON-serializable reference table for Mandel's problem."""
    validate_parameters(G, nu, nu_u, B, c, a=a, b=b)
    p0 = undrained_pressure(F, B, nu_u, a)
    uz_undrained = vertical_displacement(0.0, F, G, nu, nu_u, c, a, b=b, B=B)
    uz_drained = -F * (1.0 - nu) * b / (2.0 * G * a)

    pos_taus = [tau for tau in taus if tau > 0.0]
    max_needed = n_roots
    if n_terms is not None:
        max_needed = max(max_needed, n_terms)
    elif pos_taus:
        max_needed = max(max_needed, _default_n_terms(min(pos_taus)))
    roots = mandel_roots(max_needed, nu, nu_u)

    rows = []
    for tau in taus:
        t_val = tau * a * a / c
        uz = vertical_displacement(
            t_val, F, G, nu, nu_u, c, a, b=b, B=B, n_terms=n_terms, roots=roots
        )
        p_row = []
        for xi in xs_over_a:
            x_val = xi * a
            p_val = pore_pressure(
                x_val, t_val, F, G, nu, nu_u, B, c, a, n_terms=n_terms, roots=roots
            )
            p_row.append(
                {
                    "x_over_a": xi,
                    "x": x_val,
                    "p": p_val,
                    "p_over_p0": p_val / p0 if p0 != 0.0 else 0.0,
                }
            )
        rows.append(
            {
                "tau": tau,
                "t": t_val,
                "vertical_displacement": uz,
                "normalized_vertical_displacement": (
                    uz / uz_drained if uz_drained != 0.0 else 0.0
                ),
                "pore_pressure": p_row,
            }
        )

    return {
        "problem": "Mandel 2D plane-strain poroelasticity",
        "parameters": {
            "G": G,
            "nu": nu,
            "nu_u": nu_u,
            "B": B,
            "c": c,
            "a": a,
            "b": b,
            "F": F,
        },
        "undrained_pressure": p0,
        "undrained_vertical_displacement": uz_undrained,
        "drained_vertical_displacement": uz_drained,
        "roots": roots[:n_roots],
        "table": rows,
    }


def _parse_float_list(text):
    return [float(tok.strip()) for tok in text.split(",") if tok.strip()]


def main(argv=None):
    """CLI entry point supporting `selftest` and `table` subcommands."""
    parser = argparse.ArgumentParser(
        description="Analytic reference solution for Mandel's problem (Biot poroelasticity)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("selftest", help="Run self-verification checks.")

    table_parser = subparsers.add_parser(
        "table", help="Print JSON reference table for Mandel's problem."
    )
    table_parser.add_argument("--G", type=float, default=1.0e9, help="Shear modulus G")
    table_parser.add_argument("--nu", type=float, default=0.2, help="Drained Poisson's ratio nu")
    table_parser.add_argument(
        "--nu-u", dest="nu_u", type=float, default=0.4, help="Undrained Poisson's ratio nu_u"
    )
    table_parser.add_argument("--B", type=float, default=0.8, help="Skempton's coefficient B")
    table_parser.add_argument(
        "--c", type=float, default=1.0, help="Consolidation coefficient c"
    )
    table_parser.add_argument("--a", type=float, default=1.0, help="Specimen half-width a")
    table_parser.add_argument("--b", type=float, default=1.0, help="Specimen half-height b")
    table_parser.add_argument(
        "--F", type=float, default=1.0, help="Half-force F (total load 2F per unit length)"
    )
    table_parser.add_argument(
        "--taus",
        type=str,
        default="0.001,0.01,0.05,0.1,0.2,0.5,1.0,2.0",
        help="Comma-separated dimensionless times c*t/a^2",
    )
    table_parser.add_argument(
        "--xs",
        type=str,
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated normalized positions x/a",
    )
    table_parser.add_argument(
        "--n-roots", type=int, default=10, help="Number of leading roots to report"
    )
    table_parser.add_argument(
        "--n-terms", type=int, default=None, help="Optional fixed number of series terms"
    )

    args = parser.parse_args(argv)

    if args.command == "selftest":
        try:
            selftest()
        except AssertionError:
            return 1
        return 0

    if args.command == "table":
        data = build_table(
            G=args.G,
            nu=args.nu,
            nu_u=args.nu_u,
            B=args.B,
            c=args.c,
            a=args.a,
            b=args.b,
            F=args.F,
            taus=_parse_float_list(args.taus),
            xs_over_a=_parse_float_list(args.xs),
            n_roots=args.n_roots,
            n_terms=args.n_terms,
        )
        print(json.dumps(data, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
