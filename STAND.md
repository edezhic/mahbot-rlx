# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.53s | 920.0ms | 120.0MiB | 1.70GiB | 101.3MiB | 1.78GiB |
| recognition 30s | 3.43s | 2.84s | 152.7MiB | 1.75GiB | 152.8MiB | 1.77GiB |
| recognition 318s | 21.63s | 20.71s | 212.8MiB | 1.85GiB | 215.5MiB | 2.08GiB |
| synthesis 25 chars | 1.26s | 831.1ms | 331.0MiB | 1.25GiB | 375.8MiB | 1.46GiB |
| synthesis 129 chars | 3.53s | 3.17s | 329.7MiB | 1.50GiB | 359.4MiB | 1.53GiB |
| wake background 1s | 182.7ms | 253µs | 37.1MiB | 448.3MiB | 39.6MiB | 492.3MiB |
| wake active 1s | 278.2ms | 73.3ms | 46.2MiB | 459.4MiB | 43.7MiB | 490.3MiB |

_Measured 2026-12-07 05:42 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.36 · 3.27 · 3.88 (1m · 5m · 15m)
- code: c95818d8 tree-sha256 09495a40e37e3947 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
