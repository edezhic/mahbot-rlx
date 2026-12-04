#!/usr/bin/env bash
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
#
# SPDX-License-Identifier: MIT OR Apache-2.0
# scripts/kept-backends.sh — run or lint the kept backend correctness checks.
#
# The selection is the Justfile's `kept` list, read through
# `check-test-record.py --print-kept`, so the keep list has one home. This script
# is the one home of the contract around it:
#
#   * an empty selection fails rather than expanding to "every gated target",
#     which is the cut mass;
#   * `test` (the default) requires a device — `RLX_REQUIRE_DEVICE` defaults to 1,
#     so a check that skips for want of one cannot report ok — reports every
#     failure in a package in one run (`--no-fail-fast`; the exit status still
#     fails), and fails on a kept target that runs zero tests. The two macOS-only
#     wgpu targets are exempt off Darwin: that is the host, not the check;
#   * `--lint` clippy-checks the same selection instead, with `-D warnings`;
#   * `bf16_dequant_matmul` is skipped by name; the comment above `wgpu_kept` in
#     the Justfile says why and what that leaves unchecked.
#
# `just test-backends` and `just lint-kept` run it, and so does
# `scripts/publish.sh`'s release pre-flight.
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-test}"
case "$mode" in
    test) ;;
    --lint|lint) mode=lint ;;
    *) echo "usage: $0 [--lint]" >&2; exit 2 ;;
esac

KEPT="$(python3 scripts/check-test-record.py --print-kept)"
if [[ -z "$KEPT" ]]; then
    echo "FAIL: the kept selection is empty — nothing would run" >&2
    exit 1
fi

if [[ "$mode" == lint ]]; then
    while IFS=$'\t' read -r pkg feats tests; do
        cargo clippy -p "$pkg" --features "$feats" $tests -- -D warnings
    done <<< "$KEPT"
    exit 0
fi

JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
JOBS=$(( JOBS < 4 ? JOBS : 4 ))
export RLX_REQUIRE_DEVICE="${RLX_REQUIRE_DEVICE:-1}"

if [[ "$(uname -s)" == Darwin ]]; then HOST_EMPTY='^$'
else HOST_EMPTY='^(coop16_matmul|f16_matmul)$'; fi

while IFS=$'\t' read -r pkg feats tests; do
    # `$tests` is unquoted, so an empty list is not "no checks" — it would build
    # and run every gated target of the package, the cut mass.
    if [[ -z "$tests" ]]; then
        echo "FAIL: no --test names for $pkg — an empty selection builds the cut set" >&2
        exit 1
    fi
    cargo test --release -j "$JOBS" --no-fail-fast -p "$pkg" --features "$feats" \
        $tests -- --skip bf16_dequant_matmul 2>&1 |
        awk -v host_empty="$HOST_EMPTY" '
            /Running tests\// {
                if (empty && name !~ host_empty) bad = 1
                empty = 0
                name = $2; sub(/\.rs$/, "", name); sub(/^tests\//, "", name)
            }
            /^running 0 tests$/ { empty = 1 }
            { print }
            END {
                if (empty && name !~ host_empty) bad = 1
                if (bad) {
                    print "FAIL: a kept target above ran 0 tests — it asserts nothing in this build"
                    print "      if it is host-gated, add it to HOST_EMPTY in scripts/kept-backends.sh"
                    exit 1
                }
            }'
done <<< "$KEPT"