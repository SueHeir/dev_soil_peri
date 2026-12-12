"""Offline MATLAB v5 subset and descriptive Arcan comparison, not a solver gate."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

MODE1_MD5 = "5e0378302537bae5cd9908fad1fd7c26"
# MakePlots.m divides meanRange by 2.5 before indexing (one-based, inclusive).
WINDOWS = {"Mode1": (10, 56), "Mode2": (54, 82)}
COMPONENTS = ("nKI", "nKII", "nKIII")
FIELDS = COMPONENTS + tuple(k + "v" for k in COMPONENTS)
LIMIT = 128 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def elements(data, order):
    pos = 0
    while pos < len(data):
        require(len(data) - pos >= 8, "truncated MAT tag")
        kind, size = struct.unpack_from(order + "II", data, pos)
        if kind >> 16:
            kind, size = kind & 0xffff, kind >> 16
            require(1 <= size <= 4, "invalid small tag")
            start, stop = pos + 4, pos + 8
        else:
            start = pos + 8
            # miCOMPRESSED has no eight-byte alignment padding.
            stop = start + size + (0 if kind == 15 else -size % 8)
        require(kind and stop <= len(data), "invalid MAT element")
        yield kind, data[start:start + size]
        pos = stop


def matrices(data, order):
    remaining = LIMIT
    for kind, body in elements(data, order):
        if kind == 15:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(body, remaining + 1)
            require(len(raw) <= remaining and decoder.eof and not decoder.unused_data,
                    "invalid or oversized compressed MAT")
            remaining -= len(raw)
            inner = elements(memoryview(raw), order)
            kind, body = next(inner, (0, None))
            require(next(inner, None) is None, "extra compressed element")
        require(kind == 14, "expected miMATRIX")
        yield body


def read_mat(blob):
    require(128 <= len(blob) <= LIMIT and blob.startswith(b"MATLAB 5.0 MAT-file"),
            "expected MATLAB v5")
    order = {b"IM": "<", b"MI": ">"}.get(blob[126:128])
    require(order and struct.unpack_from(order + "H", blob, 124)[0] == 256,
            "invalid MAT version or byte order")
    values = {}
    for body in matrices(memoryview(blob)[128:], order):
        parts = elements(body, order)
        ft, flags = next(parts, (0, None))
        dt, dims = next(parts, (0, None))
        nt, name = next(parts, (0, None))
        require(ft == 6 and len(flags) == 8 and dt == 5 and nt == 1,
                "invalid matrix header")
        key = bytes(name).decode("ascii")
        if key not in FIELDS:
            continue
        require(key not in values, "duplicate " + key)
        require(len(dims) == 8, "expected rank two: " + key)
        rows, cols = struct.unpack(order + "ii", dims)
        require(min(rows, cols) == 1, "expected row or column: " + key)
        tag, payload = next(parts, (0, None))
        cls = struct.unpack_from(order + "I", flags)[0]
        fmt = {(6, 9): "d", (7, 7): "f"}.get((cls, tag))
        require(fmt and next(parts, None) is None, "expected real floating vector: " + key)
        count = rows * cols
        require(len(payload) == count * struct.calcsize(fmt), "wrong byte count: " + key)
        values[key] = struct.unpack(order + str(count) + fmt, payload)
    return values


def vector(seq, count, key):
    require(type(seq) in (list, tuple) and len(seq) == count and count > 0,
            "wrong length: " + key)
    require(all(type(x) in (float, int) and math.isfinite(x) for x in seq),
            "invalid numeric value: " + key)


def window(values, mode):
    require(mode in WINDOWS and set(values) == set(FIELDS), "unknown mode or missing fields")
    first, last = WINDOWS[mode]
    count = len(values["nKI"])
    require(count >= last, "incomplete MATLAB window")
    result = {"index": list(range(first, last + 1))}
    for key in FIELDS:
        vector(values[key], count, key)
        samples = values[key][first - 1:last]
        result[key] = list(map(abs, samples)) if key in COMPONENTS[1:] else list(samples)
    return result


def import_reference(blob, mode, expected):
    require(mode in WINDOWS and ((mode == "Mode1") == (expected == MODE1_MD5)),
            "pinned checksum is required for Mode1 only")
    digest = hashlib.md5(blob, usedforsecurity=False).hexdigest()
    require(digest == expected, "reference MD5 mismatch")
    return window(read_mat(blob), mode)


def compare(reference, candidate, mode):
    require(mode in WINDOWS and type(candidate) is dict, "invalid comparison")
    require(candidate.get("geometry") == "Arcan" and candidate.get("mode") == mode
            and candidate.get("thickness_mm") == 6 and candidate.get("units") == "source-nK",
            "incompatible geometry, loading or units")
    first, last = WINDOWS[mode]
    indices = list(range(first, last + 1))
    metrics = {}
    for record in (reference, candidate):
        require(record.get("index") == indices and all(type(i) is int for i in record["index"]),
                "index mismatch")
        for key in COMPONENTS:
            vector(record.get(key), len(indices), key)
    for key in COMPONENTS:
        transform = float if key == "nKI" else abs
        errors = [transform(p) - transform(r)
                  for p, r in zip(candidate[key], reference[key])]
        rmse = math.hypot(*errors) / math.sqrt(len(errors))
        require(math.isfinite(rmse), "metric overflow")
        metrics[key] = {"rmse": rmse, "max_abs": max(map(abs, errors))}
    return metrics


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat", type=Path)
    parser.add_argument("--mode", choices=WINDOWS, default="Mode1")
    parser.add_argument("--mode2-md5")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    try:
        require((args.mode == "Mode2") == bool(args.mode2_md5),
                "supply --mode2-md5 only and always for Mode2")
        digest = args.mode2_md5 or MODE1_MD5
        with args.mat.open("rb") as stream:
            blob = stream.read(LIMIT + 1)
        require(len(blob) <= LIMIT, "MAT too large")
        ref = import_reference(blob, args.mode, digest)
        report = {"mode": args.mode, "md5": digest, "units": "source-nK",
                  "reference": ref, "status": "descriptive only"}
        if args.candidate:
            obj = json.loads(args.candidate.read_text(encoding="utf8"), object_pairs_hook=unique)
            report["metrics"] = compare(ref, obj, args.mode)
        print(json.dumps(report, allow_nan=False))
    except (ValueError, OSError, OverflowError, zlib.error, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
