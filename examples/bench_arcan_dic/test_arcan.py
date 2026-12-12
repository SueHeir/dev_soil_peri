"""Synthetic fixtures only; no archive data or simulation output."""

import contextlib
import hashlib
import io
import json
from unittest.mock import patch
import math
import struct
import unittest
import zlib

import arcan


def fixture(order="<", compressed=False, dims=(1, 82), fields=arcan.FIELDS,
            cls=6, samples=None):
    def pack(fmt, *items):
        return struct.pack(order + fmt, *items)

    def element(kind, data):
        if 0 < len(data) <= 4:
            return pack("I", (len(data) << 16) | kind) + data.ljust(4, b"\0")
        pad = 0 if kind == 15 else -len(data) % 8
        return pack("II", kind, len(data)) + data + bytes(pad)

    blob = b"MATLAB 5.0 MAT-file, synthetic".ljust(116) + bytes(8)
    blob += pack("H", 256) + (b"IM" if order == "<" else b"MI")
    for i, key in enumerate(fields):
        data = samples if samples is not None else [-1000 * i - j for j in range(1, 83)]
        matrix = element(6, pack("II", cls, 0))
        matrix += element(5, pack("i" * len(dims), *dims))
        matrix += element(1, key.encode())
        matrix += element(7 if cls == 7 else 9, pack(str(len(data)) + ("f" if cls == 7 else "d"), *data))
        matrix = element(14, matrix)
        blob += element(15, zlib.compress(matrix)) if compressed else matrix
    return blob


class SyntheticArcan(unittest.TestCase):
    def test_big_endian_small_tag_literal(self):
        tag = bytes.fromhex("000300016e4b4900")
        self.assertEqual(list(arcan.elements(tag, ">")), [(1, b"nKI")])

    def test_mode1_66_samples(self):
        blob = fixture(dims=(66, 1), samples=list(range(1, 67)), compressed=True)
        raw = arcan.read_mat(blob)
        ref = arcan.window(raw, "Mode1")
        self.assertEqual(ref["nKI"], list(range(10, 57)))
        with self.assertRaisesRegex(ValueError, "incomplete MATLAB window"):
            arcan.window(raw, "Mode2")

    def test_windows_and_signs(self):
        for order, compressed, dims, cls in [("<", True, (82, 1), 6), (">", False, (1, 82), 7)]:
            raw = arcan.read_mat(fixture(order, compressed, dims, cls=cls))
            for mode, first, last, count in [("Mode1", 10, 56, 47), ("Mode2", 54, 82, 29)]:
                ref = arcan.window(raw, mode)
                self.assertEqual(ref["index"], list(range(first, last + 1)))
                for i, key in enumerate(arcan.FIELDS):
                    sign = 1 if i in (1, 2) else -1
                    self.assertEqual(len(ref[key]), count)
                    self.assertEqual(ref[key][0], sign * (1000 * i + first))
                    self.assertEqual(ref[key][-1], sign * (1000 * i + last))

    def test_checksum(self):
        blob = fixture(compressed=True)
        digest = hashlib.md5(blob, usedforsecurity=False).hexdigest()
        self.assertEqual(arcan.import_reference(blob, "Mode2", digest)["nKI"][0], -54)
        for mode, expected in [("Mode1", digest), ("Mode1", arcan.MODE1_MD5), ("Mode2", None)]:
            with self.assertRaises(ValueError):
                arcan.import_reference(blob, mode, expected)

    def test_corrupt_or_unsupported(self):
        for blob in (b"", fixture()[:-1], fixture(compressed=True)[:-1],
                     fixture(dims=(2, 41)), fixture(dims=(82, 1, 1)),
                     fixture(dims=(1, 81)), fixture(cls=0x806),
                     fixture(fields=arcan.FIELDS + ("nKI",))):
            with self.assertRaises(ValueError):
                arcan.read_mat(blob)

    def test_missing_short_misaligned_nonfinite(self):
        raw = arcan.read_mat(fixture())
        for bad in (arcan.read_mat(fixture(fields=arcan.FIELDS[:-1])),
                    {k: v[:55] for k, v in raw.items()},
                    dict(raw, nKIv=raw["nKIv"][:-1])):
            with self.assertRaises(ValueError):
                arcan.window(bad, "Mode1")
        for x in (math.inf, -math.inf, math.nan):
            for key in arcan.FIELDS:
                with self.assertRaises(ValueError):
                    arcan.window(dict(raw, **{key: [x] + [1] * 81}), "Mode1")

    def setUp(self):
        self.ref = arcan.window(arcan.read_mat(fixture()), "Mode1")
        self.pred = dict(geometry="Arcan", mode="Mode1", thickness_mm=6,
                         units="source-nK", index=self.ref["index"])
        for key in arcan.COMPONENTS:
            self.pred[key] = [-x for x in self.ref[key]]

    def test_metrics(self):
        self.pred["nKIII"][0] -= 3
        result = arcan.compare(self.ref, self.pred, "Mode1")
        self.assertEqual(result["nKI"]["max_abs"], 112)
        self.assertEqual(result["nKII"]["rmse"], 0)
        self.assertEqual(result["nKIII"]["max_abs"], 3)
        self.assertAlmostEqual(result["nKIII"]["rmse"], 3 / math.sqrt(47))

    def test_incompatible_or_invalid_candidate(self):
        for key, value in [("geometry", "bb_plate_fracture"), ("geometry", "st_plate_fracture"),
                           ("thickness_mm", 5), ("mode", "Mode2"), ("units", "mm"),
                           ("index", list(range(9, 56))), ("nKI", [1] * 46),
                           ("nKII", [math.nan] * 47), ("nKIII", [True] * 47)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                arcan.compare(self.ref, dict(self.pred, **{key: value}), "Mode1")

    def test_cli_in_memory(self):
        blob = fixture(compressed=True)
        digest = hashlib.md5(blob, usedforsecurity=False).hexdigest()
        args = ["arcan.py", "synthetic.mat", "--mode", "Mode2", "--mode2-md5", digest,
                "--candidate", "synthetic.json"]
        candidate = dict(geometry="Arcan", thickness_mm=6, mode="Mode2", units="source-nK",
                         index=list(range(54, 83)), nKI=[0] * 29, nKII=[0] * 29, nKIII=[0] * 29)
        output = io.StringIO()
        with patch("sys.argv", args), patch.object(arcan.Path, "open", return_value=io.BytesIO(blob)), \
                patch.object(arcan.Path, "read_text", return_value=json.dumps(candidate)), \
                contextlib.redirect_stdout(output):
            arcan.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["metrics"]["nKI"]["max_abs"], 82)
        self.assertEqual(report["md5"], digest)
