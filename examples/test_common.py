#!/usr/bin/env python3
"""Tests for the host label in `examples/_common.py`.

    python3 examples/test_common.py
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common


class TestHostLabel(unittest.TestCase):
    def label(self, given, system="Linux", machine="x86_64"):
        env = {"MAC_RUN_HOST": given, "HOSTNAME": "private-name"}
        with mock.patch.dict(os.environ, env), \
                mock.patch("platform.node", return_value="private-name"), \
                mock.patch("platform.system", return_value=system), \
                mock.patch("platform.machine", return_value=machine):
            return _common.host_label()

    def test_a_given_label_wins(self):
        self.assertEqual(self.label("node-a"), "node-a")

    def test_the_default_is_the_platform_not_the_machine_name(self):
        self.assertEqual(self.label(""), "linux-x86_64")
        self.assertEqual(self.label("", "Darwin", "arm64"), "macos-arm64")

    def test_remote_hosts_stay_distinct_without_their_names(self):
        hosts = ["node-x", "node-y"]
        self.assertEqual(_common.remote_host_label("node-x", hosts), "macos-arm64-a")
        self.assertEqual(_common.remote_host_label("node-y", hosts), "macos-arm64-b")
        self.assertEqual(_common.remote_host_label("node-z", ["auto"]), "macos-arm64")
        self.assertEqual(_common.remote_host_label("auto", ["auto"]), "macos-arm64")


if __name__ == "__main__":
    unittest.main()
