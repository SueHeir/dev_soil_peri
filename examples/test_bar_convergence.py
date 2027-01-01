#!/usr/bin/env python3
"""Tests for the checks of `st_bar_convergence/sweep.py`. Its runs come from the committed report.

    python3 examples/test_bar_convergence.py
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent / "st_bar_convergence"
FINEST = "dx0.4000_d1.2000_nu0.300"  # the slowest case, not in the smoke run
M4 = "dx0.6000_d2.4000_nu0.300"  # the last rung of the m-ladder


class TestBarConvergence(unittest.TestCase):
    def sweep(self, *args, cut=()):
        """Exit code, printed text and the cases that were run; the cases in `cut` hit their time limit."""
        spec = importlib.util.spec_from_file_location("bar_sweep", HERE / "sweep.py")
        bar = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bar)
        report = json.loads((HERE / "convergence_report.json").read_text())
        recorded = {c["tag"]: c for name in ("delta_ladder", "m_ladder", "nu_sweep") for c in report[name]
                    if c["result"]}
        ran = []

        def run_case(meta, tag, max_secs):
            ran.append(tag)
            case = {**recorded[tag], "meta": meta, "stop_reason": "completed", "wall_secs": 1.0, "withheld": False}
            if tag in cut:
                case.update(result={}, profile=[], done=False, stop_reason="wall_clock_cap", withheld=True)
            return case

        out = io.StringIO()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp, contextlib.redirect_stdout(out), \
                mock.patch.object(bar, "OUTDIR", tmp), mock.patch.object(bar, "run_case", run_case), \
                mock.patch.object(bar, "CHECK_REPORT", str(Path(tmp) / "check" / "report.json")), \
                mock.patch("sys.argv", ["sweep.py", "--check", "--skip-build", *args]):
            try:
                bar.main()
                code = 0
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), ran

    def test_each_case_runs_once(self):
        code, out, ran = self.sweep()
        self.assertEqual(code, 0, out)
        self.assertIn(FINEST, ran)
        self.assertEqual(len(ran), 8)
        self.assertEqual(len(set(ran)), 8)

    def test_the_smoke_run_leaves_out_only_the_slowest_case(self):
        full, smoke = self.sweep(), self.sweep("--smoke")
        self.assertEqual(smoke[0], 0, smoke[1])
        self.assertEqual(sorted(smoke[2] + [FINEST]), sorted(full[2]))

    def test_a_missing_case_fails(self):
        for args, tag in (((), FINEST), ((), M4), (("--smoke",), M4)):
            with self.subTest(args=args, tag=tag):
                code, out, _ = self.sweep(*args, cut=[tag])
                self.assertEqual(code, 1, out)
                self.assertIn(f"{tag}: wall_clock_cap", out)
                self.assertNotIn("ALL CHECKS PASSED", out)


if __name__ == "__main__":
    unittest.main()
