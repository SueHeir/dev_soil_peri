"""Shared Python runner, TOML config, and MPI-state comparison helpers for
`dev_soil_peri` validation and verification scripts.
"""

from __future__ import annotations

import csv
import math
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]


def host_label() -> str:
    """The label a record gives the machine it was made on.

    `MAC_RUN_HOST` if it is set and not empty, else `<os>-<arch>`, for example
    `linux-x86_64` or `macos-arm64`. The machine's own network name is never
    read, so it cannot end up in a committed record.
    """
    label = os.environ.get("MAC_RUN_HOST", "").strip()
    if label:
        return label
    system = platform.system().lower()
    return f"{'macos' if system == 'darwin' else system}-{platform.machine()}"


def mac_run_hosts() -> list[str]:
    """`MAC_RUN_HOSTS`, the host list `mac-run` reads, or `["auto"]` without it."""
    return os.environ.get("MAC_RUN_HOSTS", "").split() or ["auto"]


def remote_host_label(name: str, hosts: Sequence[str]) -> str:
    """The label for a case that `mac-run` ran on the host it calls `name`.

    `hosts` is the list the caller chose from. A host in it is named by its
    place, `macos-arm64-a`, `macos-arm64-b` and so on, so that cases from
    different machines stay distinct. Any other host is just `macos-arm64`.
    """
    if name in hosts and name != "auto":
        return f"macos-arm64-{chr(ord('a') + list(hosts).index(name))}"
    return "macos-arm64"


def run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path = REPO_ROOT,
    timeout: int = 600,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess capturing UTF-8 stdout/stderr without raising on non-zero exit."""
    return subprocess.run(
        list(cmd),
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
    )


def build_example(
    example_name: str,
    *,
    release: bool = True,
    features: Sequence[str] | None = None,
    no_default_features: bool = False,
    cwd: Path = REPO_ROOT,
) -> Path:
    """Build a cargo example and return the path to its executable."""
    cmd = ["cargo", "build", "--example", example_name]
    if release:
        cmd.append("--release")
    if no_default_features:
        cmd.append("--no-default-features")
    if features:
        cmd.extend(["--features", ",".join(features)])
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"cargo build failed for example {example_name} (exit {proc.returncode})")
    profile = "release" if release else "debug"
    return cwd / "target" / profile / "examples" / example_name


def run_mpi_example(
    binary: str | Path,
    config_path: str | Path,
    ranks: int,
    *,
    mpirun: str = "mpirun",
    oversubscribe: bool = False,
    timeout: int = 600,
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    """Run a compiled example binary under `mpirun` (or directly for 1 rank if desired)."""
    cmd = [mpirun]
    if oversubscribe:
        cmd.append("--oversubscribe")
    cmd.extend(["-np", str(ranks), str(binary), str(config_path)])
    return run_cmd(cmd, cwd=cwd, timeout=timeout)


def sub_toml_field(text: str, pattern: str, replacement: str, *, label: str = "") -> str:
    """Substitute a single TOML key/value line and abort if count != 1."""
    updated, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        desc = label or pattern
        raise SystemExit(f"failed to substitute TOML field ({desc}): matched {count} times")
    return updated


def sub_toml_processors(text: str, grid: tuple[int, int, int]) -> str:
    """Substitute `processors_x`, `processors_y`, and `processors_z` in a TOML config."""
    px, py, pz = grid
    text = sub_toml_field(
        text, r"(?m)^processors_x\s*=\s*\d+\s*$", f"processors_x = {px}", label="processors_x"
    )
    text = sub_toml_field(
        text, r"(?m)^processors_y\s*=\s*\d+\s*$", f"processors_y = {py}", label="processors_y"
    )
    text = sub_toml_field(
        text, r"(?m)^processors_z\s*=\s*\d+\s*$", f"processors_z = {pz}", label="processors_z"
    )
    return text


def sub_toml_state_dir(text: str, state_dir: str | Path) -> str:
    """Substitute `state_dir = "..."` in a TOML config using POSIX separators."""
    posix_dir = str(state_dir).replace(os.sep, "/")
    return sub_toml_field(
        text,
        r'(?m)^state_dir\s*=\s*"[^"]*"(?:\s*#.*)?$',
        f'state_dir = "{posix_dir}"',
        label="state_dir",
    )


def load_rank_atom_states(
    state_dir: str | Path,
    ranks: int,
    row_parser: Callable[[dict[str, str]], dict[str, Any]],
    *,
    include_rank: bool = False,
) -> tuple[dict[int, dict[str, Any]], int]:
    """Load and merge per-rank `state_r{rank}.csv` files keyed by integer `tag`.

    When `include_rank=True`, adds `"rank": r` to each parsed entry.
    Returns `(atoms_by_tag, duplicate_tag_count)`.
    """
    atoms: dict[int, dict[str, Any]] = {}
    duplicate_tags = 0
    base = Path(state_dir)
    for r in range(ranks):
        path = base / f"state_r{r}.csv"
        if not path.is_file():
            raise SystemExit(f"missing per-rank state file: {path}")
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                tag = int(row["tag"])
                if tag in atoms:
                    duplicate_tags += 1
                entry = row_parser(row)
                if include_rank:
                    entry["rank"] = r
                atoms[tag] = entry
    return atoms, duplicate_tags


def vec_norm(v: Iterable[float]) -> float:
    """Euclidean norm of an iterable of floats."""
    return math.sqrt(sum(c * c for c in v))


def min_image_diff(
    a: Sequence[float],
    b: Sequence[float],
    box: Sequence[float],
    periodic: Sequence[bool] = (True, True, True),
) -> list[float]:
    """Minimum-image difference `a - b` wrapped along axes where `periodic[k]` and `box[k] > 0`."""
    d = [a[k] - b[k] for k in range(3)]
    for k in range(3):
        if periodic[k] and box[k] > 0.0:
            d[k] -= box[k] * round(d[k] / box[k])
    return d


def rel_diff(a: float, b: float, *, floor: float = 1.0e-30) -> float:
    """Symmetric relative difference `|a - b| / max(|a|, |b|, floor)`."""
    denom = max(abs(a), abs(b), floor)
    return abs(a - b) / denom


def parse_kv_tokens(line_or_tokens: str | Sequence[str]) -> dict[str, Any]:
    """Parse whitespace-separated `key=value` tokens into typed Python values."""
    tokens = line_or_tokens.split() if isinstance(line_or_tokens, str) else list(line_or_tokens)
    out: dict[str, Any] = {}
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if v == "true":
            out[k] = True
        elif v == "false":
            out[k] = False
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out
