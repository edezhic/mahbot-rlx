#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
#
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Gate the keep/cut record against the targets on disk.

`just test-backends` names the integration targets this fork keeps with `--test`
and its comment names the cut groups and why. This gate makes that record
mechanically true. No compilation, no cargo:

  * every `backend-tests`-gated target of a contour crate is in exactly one of
    the kept lists, the cut groups, or a gate of its own (`check-wgsl-uniform`
    runs `wgsl_uniform_control_flow`);
  * the per-crate counts the comment states are the counts on disk, and the
    total it states in `just lint` / `just lint-kept` is their sum;
  * every kept name exists as a `[[test]]` entry of the package it is listed
    under — a rename or a typo fails here, not at the first `cargo test`.

Whether a kept target asserts anything is `test-backends`' check: it fails on a
target that runs zero tests, which is what a target whose every `#[test]` sits
behind a backend this fork does not build compiles to.

`--print-kept` prints the kept selection (package, features, `--test` names,
tab-separated) for a caller outside the Justfile — `scripts/publish.sh`'s
release pre-flight runs it.

`mahbot-inference`'s own targets are out of scope: they gate on `hand-run`, not
`backend-tests`, and `test-product-checks` / `lint-mahbot` are their home.
"""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUSTFILE = ROOT / "Justfile"

# Targets run by a gate of their own rather than `test-backends`.
OWN_GATE = {"rlx-wgpu": {"wgsl_uniform_control_flow"}}


class Missing(Exception):
    """The record moved: a heading, a variable or a count is not where it was."""


def fail(msg):
    sys.stdout.flush()
    print(msg, file=sys.stderr)
    return 1


def short(pkg):
    return pkg.removeprefix("mahbot-")


def contour():
    """package name -> the `backend-tests`-gated targets it declares."""
    ws = tomllib.loads((ROOT / "Cargo.toml").read_text())
    try:
        members = ws["workspace"]["default-members"]
    except KeyError:
        raise Missing("Cargo.toml has no `workspace.default-members`") from None
    out = {}
    for member in members:
        manifest = ROOT / member / "Cargo.toml"
        if not manifest.exists():
            continue
        data = tomllib.loads(manifest.read_text())
        out[data["package"]["name"]] = {
            t["name"]
            for t in data.get("test", [])
            if "backend-tests" in t.get("required-features", [])
        }
    return out


def selection():
    """[(package, features, `--test` names)] from the Justfile's `kept` list."""
    text = JUSTFILE.read_text()
    lists = {
        m.group(1): m.group(2)
        for m in re.finditer(r'^(\w+_kept) := "([^"]*)"$', text, re.M)
    }
    out = []
    for m in re.finditer(r'"(mahbot-[\w-]+|rlx-check)\\t([\w,-]+)\\t" \+ (\w+)', text):
        if m.group(3) not in lists:
            raise Missing(
                f"the `kept` list names `{m.group(3)}`, which no `*_kept` line defines"
            )
        if not lists[m.group(3)].strip():
            # `$tests` is unquoted in every runner, so an empty list means
            # "every gated target of the package" — the cut mass.
            raise Missing(f"`{m.group(3)}` is empty; it would build the whole cut set")
        out.append((m.group(1), m.group(2), lists[m.group(3)]))
    if not out:
        raise Missing("the `kept` list could not be read from the Justfile")
    return out


def record():
    """The kept selection and the counts the `test-backends` comment states."""
    kept = {
        pkg: set(re.findall(r"--test (\S+)", tests)) for pkg, _, tests in selection()
    }
    text = JUSTFILE.read_text()

    def section(title, end):
        start = text.find(title)
        if start < 0:
            raise Missing(f"the comment heading `{title}` is gone")
        stop = text.find(end, start)
        if stop < 0:
            raise Missing(f"the comment heading `{end}` is gone")
        return {
            m.group(1): int(m.group(2))
            for m in re.finditer(r"^#   (\S+) \((\d+)\):", text[start:stop], re.M)
        }

    stated_kept = section("# Kept, by crate:", "# Cut, by group")
    stated_cut = section(
        "# Cut, by group, and what it was protecting:", "# One test is skipped"
    )
    total = re.search(r"The (\d+) kept gated targets", text)
    total_again = re.search(r"the (\d+) `test-backends` builds and runs", text)
    return kept, stated_kept, stated_cut, (total, total_again)


def main(argv):
    try:
        if "--print-kept" in argv:
            for pkg, feats, tests in selection():
                print(f"{pkg}\t{feats}\t{tests}")
            return 0
        return check()
    except Missing as e:
        return fail(f"FAIL: the keep/cut record cannot be read: {e}")


def check():
    crates = contour()
    kept, stated_kept, stated_cut, totals = record()
    problems = []
    rows = []
    grand = 0

    for pkg, gated in sorted(crates.items()):
        if not gated:
            continue
        mine = kept.get(pkg, set())
        own = OWN_GATE.get(short(pkg), set())
        cut = gated - mine - own
        grand += len(mine)
        rows.append((short(pkg), len(mine), len(cut), len(own)))

        for name in sorted(mine | own):
            if name not in gated:
                problems.append(f"{short(pkg)}: `{name}` is listed but is not a gated target")
        overlap = mine & own
        if overlap:
            problems.append(f"{short(pkg)}: kept and own-gate overlap: {sorted(overlap)}")
        if stated_kept.get(short(pkg), 0) != len(mine):
            problems.append(
                f"{short(pkg)}: comment says {stated_kept.get(short(pkg), 0)} kept, "
                f"the list has {len(mine)}"
            )
        if stated_cut.get(short(pkg), 0) != len(cut):
            problems.append(
                f"{short(pkg)}: comment says {stated_cut.get(short(pkg), 0)} cut, "
                f"the difference has {len(cut)}"
            )

    for short_name in list(stated_kept) + list(stated_cut):
        if short_name not in {r[0] for r in rows}:
            problems.append(f"comment names `{short_name}`, which has no gated targets")

    total, total_again = totals
    if not total or int(total.group(1)) != grand:
        problems.append(f"`just lint` quotes {total.group(1) if total else 'nothing'}, the kept lists hold {grand}")
    if not total_again or int(total_again.group(1)) != grand:
        problems.append(
            f"`lint-kept` quotes {total_again.group(1) if total_again else 'nothing'}, "
            f"the kept lists hold {grand}"
        )

    width = max(len(r[0]) for r in rows)
    for name, k, c, o in rows:
        print(f"  {name:<{width}}  kept {k:>3}  cut {c:>3}" + (f"  own gate {o}" if o else ""))
    print(f"  {'total':<{width}}  kept {grand:>3}  cut {sum(r[2] for r in rows):>3}")

    if problems:
        return fail("\nFAIL: the keep/cut record does not match the tree:\n  " + "\n  ".join(problems))
    print("keep/cut record OK — every gated target is kept, cut, or its own gate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
