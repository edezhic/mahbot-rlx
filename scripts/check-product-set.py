#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
#
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Gate the routine round's selection against the product.

The round runs the contour — `default-members` in `Cargo.toml`, which is the
product set: `mahbot-inference`'s normal dependency closure plus `rlx-check` by
a clause. This gate keeps the two in step. No compilation, every query
`--locked` so none can rewrite `Cargo.lock`:

  * every default member is on the closure, except `rlx-check`, which a clause
    keeps (the static graph checker and the doctor; its tests are their only
    coverage). The closure is the product's own resolution, not a manifest walk:
    `-e normal` drops dev-dependencies and build-dependencies, and an optional
    dependency behind a feature the product never enables is off the graph, so a
    crate reached only that way does not count. Turning a dependency's default
    features off keeps it on the graph.
  * every workspace crate on the closure is a default member. A crate the
    product links must be in the round; one that is not is a silent narrowing.
    The one exception is the `libm` shim: a dependency-only package with no
    tests, which is not a root.

It ends by printing the round's three commands at four jobs, so a caller that
runs the round from outside this workspace takes its command line from the same
list.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fail(msg):
    sys.stdout.flush()
    print(msg, file=sys.stderr)
    return 1


def cargo(*args):
    r = subprocess.run(["cargo", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"cargo {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def closure(*args):
    """The packages a `cargo tree -e normal` closure holds."""
    out = cargo("tree", "--locked", *args, "-e", "normal", "--prefix", "none",
                "--format", "{p}")
    return {ln.split(" v", 1)[0] for ln in out.splitlines() if ln.strip()}


def debug_commands():
    """The `restricted` arm of `test-debug-verifier`, at four jobs.

    Read out of the Justfile rather than copied, so the printed line cannot
    drift from the recipe the round actually runs.
    """
    text = (ROOT / "Justfile").read_text()
    body = re.search(r"^test-debug-verifier\b[^\n]*:\n((?:[ \t]+.*\n|\n)*)", text, re.MULTILINE)
    if not body:
        raise SystemExit("Justfile has no `test-debug-verifier` recipe")
    arm = re.search(r"^[ \t]+restricted\)\n(.*?);;", body.group(1), re.MULTILINE | re.DOTALL)
    features = re.search(r'FEATURES="([^"]+)"', body.group(1))
    if not arm or not features:
        raise SystemExit('`test-debug-verifier` has no `restricted` arm with `FEATURES="..."`')
    lines = [ln.strip() for ln in arm.group(1).splitlines()
             if ln.strip().startswith("cargo test")]
    if not lines:
        raise SystemExit("`test-debug-verifier`'s `restricted` arm runs no `cargo test`")
    out = [ln.replace('"$FEATURES"', features.group(1))
             .replace("cargo test", "cargo test -j 4", 1)
           for ln in lines]
    for ln in out:
        if ln.count("-j ") != 1 or re.search(r"[`$|&;<>()\\]", ln):
            raise SystemExit("`test-debug-verifier`'s `restricted` arm is no longer a "
                             f"literal command line, so it cannot be printed as one: {ln}")
    return out


# The one crate the contour keeps off the product's normal closure. The
# docstring says why; the Justfile's contour comment states the same clause.
KEPT_BY_CLAUSE = {"rlx-check"}
# The one crate on the closure the round does not select: the `libm` shim, a
# dependency-only package with no tests, so `cargo test -p libm` would run
# nothing. It is not a root.
NEVER_COVERED = {"libm"}


def main():
    meta = json.loads(cargo("metadata", "--locked", "--no-deps", "--format-version", "1"))
    name_of = {p["id"]: p["name"] for p in meta["packages"]}
    members = {name_of[i] for i in meta["workspace_members"]}
    default_members = {name_of[i] for i in meta["workspace_default_members"]}

    product = closure("-p", "mahbot-inference")

    print("the round's selection (the contour, `default-members`):")
    print(f"  {len(default_members)} packages: {' '.join(sorted(default_members))}")
    print()

    covered = product & members
    unexplained = sorted(default_members - covered - KEPT_BY_CLAUSE)
    never = sorted(covered - default_members - NEVER_COVERED)

    print(f"product closure: {len(covered)} workspace crates, "
          f"{len(covered & default_members)} of them default members")
    print()

    if unexplained:
        return fail("FAIL: default members off the product's closure and outside the "
                    "clause:\n  " + "\n  ".join(unexplained) +
                    "\n\nThese are default members the product does not reach. Remove "
                    "them from `default-members`, or restore the product dependency that "
                    "puts them back on the closure (or add one to `KEPT_BY_CLAUSE`).")
    missing_clause = sorted(KEPT_BY_CLAUSE - default_members)
    if missing_clause:
        return fail("FAIL: the clause names crates that are not default members:\n  "
                    + "\n  ".join(missing_clause))
    if never:
        return fail("FAIL: product-closure crates the round does not select:\n  "
                    + "\n  ".join(never) +
                    "\n\nA crate the product links must be in `default-members`; the "
                    "round is the product set, not a subset of it.")

    print("ok: every default member is on the product's closure, or kept by the clause")
    print("ok: every product-closure crate is a default member (the `libm` shim, a "
          "dependency-only package, is the one exception)")
    print()
    print("paste-ready, the round's three commands at four jobs "
          "(the recipes cap none):")
    # The release line is composed from the recipe's flags rather than parsed out
    # of `test`, whose body branches per platform; the debug commands below are
    # parsed. Change this line whenever the recipe's flags change, and re-paste
    # all three wherever they are run: this script keeps them faithful to the
    # recipes, not to whatever the caller currently has.
    print("cargo test --release -j 4 --tests")
    print("  on Linux, `just test` prefixes a `cargo build --tests --keep-going` "
          "with the same arguments and appends `-- --test-threads=N`")
    for c in debug_commands():
        print(c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
