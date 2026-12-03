# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.54s | 912.7ms | 124.9MiB | 1.70GiB | 107.7MiB | 1.77GiB |
| recognition 30s | 3.24s | 2.71s | 133.5MiB | 1.67GiB | 134.0MiB | 1.75GiB |
| recognition 318s | 21.73s | 20.86s | 196.5MiB | 1.85GiB | 206.0MiB | 2.06GiB |
| synthesis 25 chars | 1.32s | 869.3ms | 334.5MiB | 1.25GiB | 379.6MiB | 1.46GiB |
| synthesis 129 chars | 3.59s | 3.10s | 332.1MiB | 1.50GiB | 355.5MiB | 1.55GiB |
| wake background 1s | 202.6ms | 251µs | 37.2MiB | 448.3MiB | 38.7MiB | 492.3MiB |
| wake active 1s | 305.2ms | 74.0ms | 46.4MiB | 459.4MiB | 43.8MiB | 489.8MiB |

_Measured 2026-12-03 12:13 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 6.10 · 6.59 · 6.64 (1m · 5m · 15m)
- code: 26f88274 tree-sha256 f229ff1a6e381766 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
