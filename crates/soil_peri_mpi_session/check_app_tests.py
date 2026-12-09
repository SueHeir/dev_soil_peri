#!/usr/bin/env python3
"""Fail if an `App`-driven `#[test]` escapes a test binary's `mpi_app_cases`.

A test binary that uses `soil_peri_mpi_session` must run every GRASS `App`
built with `soil_core::CommunicationPlugin` as a case of its single
`mpi_app_cases` `#[test]` (see this crate's README). Any other `#[test]` that
builds such an `App` runs on a parallel libtest thread under `mpi_backend` and
corrupts or finalizes MPI underneath the session. The failure is intermittent
and plain `cargo test -p <crate>` (MPI off) never shows it, so this is checked
statically instead.

For every test binary that names `soil_peri_mpi_session` (a crate's lib test
binary = all of its `src/**/*.rs`; an integration test = `tests/<name>.rs` plus
the modules it declares), the script:

1. indexes every `fn` body in the binary's sources (comments and string
   literals stripped);
2. marks a function as *reaching* `CommunicationPlugin` if its body names
   `CommunicationPlugin`, or names (calls, method-calls or takes as a value)
   any function that reaches it, iterated to a fixed point;
3. reports every `#[test]` other than `mpi_app_cases` that reaches it, with
   the call chain.

The analysis is by name, so it is conservative: two functions with the same
name are treated as one, and a reaching helper taints every caller of that
name. A false positive is fixed by renaming the helper or by moving the test
into `mpi_app_cases`; there is deliberately no allow-list.

Exit status: 0 clean, 1 violations found, 2 usage / parse error.
Run `--self-test` to check the analysis against inline fixtures.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = "CommunicationPlugin"
SESSION_CRATE = "soil_peri_mpi_session"
CASES_TEST = "mpi_app_cases"
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def strip_comments_and_strings(src: str) -> str:
    """Blank out comments, string and char literals, keeping offsets."""
    out = list(src)
    i, n = 0, len(src)

    def blank(a: int, b: int) -> None:
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(i, j)
            i = j
        elif c in "rb" and re.match(r"(?:br|r)#*\"", src[i:i + 260]) and (
            i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")
        ):
            m = re.match(r"(?:br|r)(#*)\"", src[i:])
            hashes = m.group(1)
            end = src.find('"' + hashes, i + m.end())
            j = n if end < 0 else end + 1 + len(hashes)
            blank(i, j)
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank(i, j + 1)
            i = j + 1
        elif c == "'":
            # Char literal ('a', '\n', '\u{..}') vs lifetime ('a).
            m = re.match(r"'(?:\\.[^']*|[^'\\])'", src[i:i + 12])
            if m:
                blank(i, i + m.end())
                i += m.end()
            else:
                i += 1
        else:
            i += 1
    return "".join(out)


@dataclass
class Func:
    name: str
    # Graph node this body belongs to: the fn name for free functions and
    # inherent methods, the implementing type for trait-impl methods (a
    # `Plugin::build` is run by the framework when the *type* is added, and
    # matching it by method name would taint every unrelated `.build(`).
    symbol: str
    path: Path
    line: int
    body: str
    is_test: bool
    calls: set[str] = field(default_factory=set)


FN_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")
IMPL_RE = re.compile(r"\bimpl\b")
ATTR_TEST_RE = re.compile(r"#\s*\[\s*(?:[A-Za-z_:]+::)?test\s*\]")
CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:all\s*\(\s*)?test\b")


def match_brace(text: str, open_idx: int) -> int:
    depth = 0
    for k in range(open_idx, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    raise ValueError("unbalanced braces")


def item_body_start(text: str, k: int) -> int:
    """Index of the `{` (or `;`) ending an item header that starts at `k`."""
    depth = 0
    while k < len(text):
        ch = text[k]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "<":
            depth += 1
        elif ch == ">" and text[k - 1] != "-":
            depth -= 1
        elif depth <= 0 and ch in "{;":
            return k
        k += 1
    return k


def leading_attributes(text: str, fn_idx: int) -> str:
    """Text of the attribute/visibility prefix directly before `fn`."""
    start = fn_idx
    while True:
        prefix = text[:start].rstrip()
        m = re.search(r"(pub(?:\s*\([^)]*\))?|async|unsafe|const|extern\s*(?:\"[^\"]*\")?)$", prefix)
        if m:
            start = m.start()
            continue
        if prefix.endswith("]"):
            depth, j = 0, len(prefix) - 1
            while j >= 0:
                if prefix[j] == "]":
                    depth += 1
                elif prefix[j] == "[":
                    depth -= 1
                    if depth == 0:
                        break
                j -= 1
            if j > 0 and prefix[j - 1] == "#":
                start = j - 1
                continue
        break
    return text[start:fn_idx]


def trait_impl_spans(text: str) -> list[tuple[int, int, str]]:
    """(body_start, body_end, implementing type) for every `impl Trait for T`."""
    spans = []
    for m in IMPL_RE.finditer(text):
        before = text[:m.start()].rstrip()
        # Item-position `impl` only, not `impl Trait` in a type position.
        if before and before[-1] not in "{};]" and not before.endswith("unsafe"):
            continue
        k = item_body_start(text, m.end())
        if k >= len(text) or text[k] != "{":
            continue
        header = text[m.end():k]
        fm = re.search(r"\bfor\s+([A-Za-z_][A-Za-z0-9_:]*)", header)
        if not fm or re.search(r"\bfor\s*<", header[:fm.start() + 4]):
            continue  # inherent impl (or an HRTB we do not model)
        spans.append((k, match_brace(text, k), fm.group(1).split("::")[-1]))
    return spans


def parse_functions(path: Path, src: str, text: str | None = None) -> list[Func]:
    text = strip_comments_and_strings(src) if text is None else text
    spans = trait_impl_spans(text)
    funcs = []
    for m in FN_RE.finditer(text):
        k = item_body_start(text, m.end())
        if k >= len(text) or text[k] == ";":
            continue  # declaration without a body
        end = match_brace(text, k)
        owners = [t for a, b, t in spans if a < m.start() < b]
        # Innermost enclosing trait impl wins; a fn nested in a fn body inside
        # an impl is still that impl's code for reachability purposes.
        symbol = owners[-1] if owners else m.group(1)
        funcs.append(
            Func(
                name=m.group(1),
                symbol=symbol,
                path=path,
                line=src.count("\n", 0, m.start()) + 1,
                body=text[k:end + 1],
                is_test=not owners and bool(ATTR_TEST_RE.search(leading_attributes(text, m.start()))),
            )
        )
    return funcs


def strip_cfg_test_items(text: str) -> str:
    """Blank every `#[cfg(test)]` item (usually `mod tests { .. }`)."""
    out = list(text)
    for m in CFG_TEST_RE.finditer(text):
        k = item_body_start(text, m.end())
        if k < len(text) and text[k] == "{":
            for j in range(m.start(), match_brace(text, k) + 1):
                if out[j] != "\n":
                    out[j] = " "
    return "".join(out)


def reach(funcs: list[Func], via: dict[str, str]) -> dict[str, str]:
    """Extend `via` (symbol -> next hop towards SEED) to a fixed point."""
    via = dict(via)
    known = {f.symbol for f in funcs} | set(via) | {SEED}
    for f in funcs:
        f.calls = {t for t in IDENT.findall(f.body) if t in known}
    changed = True
    while changed:
        changed = False
        for f in funcs:
            if f.symbol in via or f.is_test:
                continue
            hop = SEED if SEED in f.calls else next(
                (c for c in sorted(f.calls) if c in via and c != f.symbol), None
            )
            if hop is not None:
                via[f.symbol] = hop
                changed = True
    return via


def chain_from(start: str, hop: str, via: dict[str, str]) -> list[str]:
    chain, seen = [start, hop], {start}
    while chain[-1] != SEED and chain[-1] not in seen:
        seen.add(chain[-1])
        chain.append(via[chain[-1]])
    return chain


def analyse(funcs: list[Func], external: dict[str, str] | None = None) -> list[tuple[Func, list[str]]]:
    """Return (test, chain) for each non-`mpi_app_cases` test reaching SEED.

    `external` maps symbols defined outside this binary (e.g. a plugin group
    in another workspace crate) to their next hop towards SEED.
    """
    via = reach(funcs, external or {})
    bad = []
    for f in funcs:
        if not f.is_test or f.name == CASES_TEST:
            continue
        hop = SEED if SEED in f.calls else next(
            (c for c in sorted(f.calls) if c in via and c != f.symbol), None
        )
        if hop is not None:
            bad.append((f, chain_from(f.name, hop, via)))
    return bad


def external_seeds(root: Path) -> dict[str, str]:
    """Non-test workspace symbols that reach SEED, e.g. `CorePlugins`.

    Only trait-impl types (plugins and plugin groups) are exported, because
    those are what tests name from another crate; exporting every free fn by
    name would make collisions across crates far likelier.
    """
    funcs = []
    for p in sorted((root / "crates").glob("*/src/**/*.rs")):
        src = p.read_text()
        funcs += parse_functions(p, src, strip_cfg_test_items(strip_comments_and_strings(src)))
    via = reach(funcs, {})
    impl_types = {f.symbol for f in funcs if f.symbol != f.name}
    return {k: v for k, v in via.items() if k in impl_types}


def module_files(entry: Path) -> list[Path]:
    """`entry` plus the out-of-line modules it declares, recursively."""
    files, todo = [], [entry]
    while todo:
        p = todo.pop()
        if p in files or not p.exists():
            continue
        files.append(p)
        text = strip_comments_and_strings(p.read_text())
        # A crate root (the test file itself) and `mod.rs` resolve `mod x;`
        # next to themselves; any other module file resolves it in a
        # directory named after the module.
        base = p.parent if p == entry or p.name == "mod.rs" else p.with_suffix("")
        for m in re.finditer(r"(?:#\s*\[\s*path\s*=\s*\"([^\"]+)\"\s*\]\s*)?\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", p.read_text()):
            if m.group(1):
                todo.append((p.parent / m.group(1)).resolve())
                continue
            name = m.group(2)
            if not re.search(r"\bmod\s+" + name + r"\s*;", text):
                continue  # inside a comment or string
            for cand in (base / f"{name}.rs", base / name / "mod.rs"):
                if cand.exists():
                    todo.append(cand)
                    break
    return files


def test_binaries(root: Path) -> list[tuple[str, list[Path]]]:
    bins = []
    for manifest in sorted((root / "crates").glob("*/Cargo.toml")):
        crate = manifest.parent
        if crate.name == SESSION_CRATE:
            continue
        src_files = sorted((crate / "src").rglob("*.rs"))
        if src_files:
            bins.append((f"{crate.name} (lib tests)", src_files))
        for t in sorted((crate / "tests").glob("*.rs")):
            bins.append((f"{crate.name} --test {t.stem}", module_files(t)))
    return bins


def check(root: Path, verbose: bool) -> int:
    total_bins = total_tests = 0
    violations = []
    external = external_seeds(root)
    if verbose:
        for k, v in sorted(external.items()):
            print(f"workspace plugin reaching {SEED}: {' -> '.join(chain_from(k, v, external))}")
    for label, files in test_binaries(root):
        sources = {p: p.read_text() for p in files}
        if not any(SESSION_CRATE in strip_comments_and_strings(s) for s in sources.values()):
            continue
        funcs = [f for p, s in sources.items() for f in parse_functions(p, s)]
        tests = [f for f in funcs if f.is_test]
        cases = [f for f in tests if f.name == CASES_TEST]
        total_bins += 1
        total_tests += len(tests)
        if len(cases) != 1:
            violations.append(f"{label}: expected exactly one `#[test] fn {CASES_TEST}`, found {len(cases)}")
        for f, chain in analyse(funcs, external):
            rel = f.path.relative_to(root)
            violations.append(
                f"{label}: {rel}:{f.line}: #[test] {f.name} reaches {SEED} outside "
                f"{CASES_TEST}: {' -> '.join(chain)}"
            )
        if verbose:
            print(f"checked {label}: {len(tests)} #[test]s, {len(files)} file(s)")
    for v in violations:
        print(f"ERROR: {v}")
    print(
        f"{total_bins} test binaries using {SESSION_CRATE}, {total_tests} #[test]s checked, "
        f"{len(violations)} violation(s)"
    )
    if total_bins == 0:
        print(f"ERROR: found no test binary using {SESSION_CRATE}; is the repo root right?")
        return 2
    return 1 if violations else 0


SELF_TEST_FIXTURE = r'''
use soil_peri_mpi_session as _;
fn build_app() -> App {
    let mut app = App::new();
    app.add_plugins(soil_core::CommunicationPlugin);
    app
}
fn wrapper() { let _ = build_app(); }
pub(crate) fn case_ok() { wrapper(); }
fn pure_helper() -> f64 { 1.0 }
// fn commented_out() { CommunicationPlugin }
#[test]
fn mpi_app_cases() { soil_peri_mpi_session::run_cases(soil_peri_mpi_session::cases![case_ok]); }
#[test]
fn pure_test() { let s = "CommunicationPlugin wrapper()"; assert_eq!(pure_helper(), 1.0); let _ = s; }
#[test]
fn direct_bad() { let mut a = App::new(); a.add_plugins(CommunicationPlugin); }
#[test]
#[ignore = "slow"]
fn indirect_bad() { wrapper(); }
#[cfg_attr(not(miri), test)]
fn cfg_attr_is_not_detected_by_design() {}
#[test]
fn method_bad() { let h = Harness; h.build_app(); }
#[test]
fn takes_case_as_value_bad() { let f: fn() = case_ok; f(); }
struct MyPlugins;
impl PluginGroup for MyPlugins {
    fn build(self) -> PluginGroupBuilder { PluginGroupBuilder::start::<Self>().add(CommunicationPlugin) }
}
#[test]
fn plugin_group_bad() { let mut app = App::new(); app.add_plugins(MyPlugins); }
#[test]
fn unrelated_build_method_ok() { let map = TagIndex::build(&atoms); let _ = map; }
#[test]
fn external_group_bad() { let mut app = App::new(); app.add_plugins(soil_peri_core::CorePlugins); }
'''

CFG_TEST_FIXTURE = r'''
pub struct Exported;
impl Plugin for Exported { fn build(&self, app: &mut App) { app.add_plugins(CommunicationPlugin); } }
pub struct Clean;
impl Plugin for Clean { fn build(&self, app: &mut App) { app.add_plugins(Exported2); } }
#[cfg(test)]
mod tests {
    struct TestOnly;
    impl Plugin for TestOnly { fn build(&self, app: &mut App) { app.add_plugins(CommunicationPlugin); } }
}
'''


def self_test() -> int:
    funcs = parse_functions(Path("fixture.rs"), SELF_TEST_FIXTURE)
    got = {f.name: chain for f, chain in analyse(funcs, {"CorePlugins": SEED})}
    expected = {
        "plugin_group_bad": ["plugin_group_bad", "MyPlugins", SEED],
        "external_group_bad": ["external_group_bad", "CorePlugins", SEED],
        "direct_bad": ["direct_bad", SEED],
        "indirect_bad": ["indirect_bad", "wrapper", "build_app", SEED],
        "method_bad": ["method_bad", "build_app", SEED],
        "takes_case_as_value_bad": ["takes_case_as_value_bad", "case_ok", "wrapper", "build_app", SEED],
    }
    if got != expected:
        print(f"self-test FAILED\n  expected {expected}\n  got      {got}")
        return 1
    tests = sorted(f.name for f in funcs if f.is_test)
    if tests != sorted(["mpi_app_cases", "pure_test", "direct_bad", "indirect_bad", "method_bad",
                        "takes_case_as_value_bad", "plugin_group_bad", "unrelated_build_method_ok",
                        "external_group_bad"]):
        print(f"self-test FAILED: #[test] detection found {tests}")
        return 1
    text = strip_cfg_test_items(strip_comments_and_strings(CFG_TEST_FIXTURE))
    lib = parse_functions(Path("lib.rs"), CFG_TEST_FIXTURE, text)
    exported = {k for k in reach(lib, {}) if k in {f.symbol for f in lib if f.symbol != f.name}}
    if exported != {"Exported"}:
        print(f"self-test FAILED: exported plugin seeds {exported}, expected {{'Exported'}}")
        return 1
    print(f"self-test ok: {len(expected)} violations found; clean tests, comments, strings, "
          "unrelated same-name methods and #[cfg(test)] plugins ignored")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="workspace root (default: this repo)")
    ap.add_argument("--self-test", action="store_true", help="check the analysis on inline fixtures and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    try:
        return check(args.root.resolve(), args.verbose)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
