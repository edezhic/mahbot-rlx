#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
#
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Gate the declared minimum against the compiler this tree pins.

`rust-version` in the workspace manifest is what a member may assume and the MSRV
clippy lints against; `rust-toolchain.toml`'s channel is the compiler the tree is
built with. They state one number — the floor is the pin — so a bump to one
without the other is a contradiction nothing else notices: clippy would lint
against an older std than the build uses, and a member could reach past what the
build is known to accept. Every member must resolve to it, and the
workspace-excluded crates — which `cargo metadata` does not report — must inherit
it rather than pin a literal of their own.

Wired into `just ci` and the pre-commit hook; cheap and device-free.
"""

import json
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    raise SystemExit("check-toolchain needs Python 3.11 or newer: tomllib is not available")

ROOT = Path(__file__).resolve().parent.parent


def read(relative):
    """The TOML at `relative`, or a named exit if it cannot be read."""
    try:
        return tomllib.loads((ROOT / relative).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SystemExit(f"cannot read {relative}: {e}")


def main():
    try:
        channel = read("rust-toolchain.toml")["toolchain"]["channel"]
    except KeyError:
        raise SystemExit("rust-toolchain.toml has no [toolchain] channel")
    manifest = read("Cargo.toml")
    declared = manifest.get("workspace", {}).get("package", {}).get("rust-version")
    if declared != channel:
        print(
            f"Cargo.toml: rust-version {declared or 'unset'}, not the pinned "
            f"channel {channel} — the floor is the pin, so both move together",
            file=sys.stderr,
        )
        return 1
    try:
        r = subprocess.run(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        raise SystemExit("cargo is not on PATH")
    if r.returncode != 0:
        raise SystemExit(f"cargo metadata failed:\n{r.stderr}")
    try:
        packages = json.loads(r.stdout)["packages"]
    except (json.JSONDecodeError, KeyError) as e:
        raise SystemExit(f"cannot read cargo metadata's packages: {e}")
    wrong = sorted(
        (p["name"], p.get("rust_version"))
        for p in packages
        if p.get("rust_version") != channel
    )
    pinned_excludes = []
    for path in manifest.get("workspace", {}).get("exclude", []):
        stated = read(f"{path}/Cargo.toml").get("package", {}).get("rust-version")
        if stated is not None and stated != {"workspace": True}:
            pinned_excludes.append((path, stated))
    if wrong or pinned_excludes:
        for name, stated in wrong:
            print(
                f"{name}: rust-version {stated or 'unset'}, not the pinned {channel}",
                file=sys.stderr,
            )
        for path, stated in pinned_excludes:
            print(
                f"{path}: rust-version {stated!r} is pinned there instead of inherited",
                file=sys.stderr,
            )
        return 1
    print(f"every manifest resolves rust-version {channel}, the pinned channel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
