# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.49s | 913.2ms | 116.8MiB | 1.71GiB | 102.5MiB | 1.78GiB |
| recognition 30s | 2.96s | 2.44s | 145.6MiB | 1.69GiB | 146.1MiB | 1.79GiB |
| recognition 318s | 19.45s | 18.83s | 227.8MiB | 1.91GiB | 229.7MiB | 2.16GiB |
| synthesis 25 chars | 1.28s | 845.6ms | 331.3MiB | 1.25GiB | 340.8MiB | 1.49GiB |
| synthesis 129 chars | 3.53s | 3.20s | 330.0MiB | 1.50GiB | 343.8MiB | 1.56GiB |
| wake background 1s | 191.5ms | 244µs | 38.0MiB | 450.4MiB | 40.3MiB | 491.3MiB |
| wake active 1s | 285.3ms | 74.1ms | 46.3MiB | 459.4MiB | 43.6MiB | 490.6MiB |

_Measured 2026-12-01 00:07 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 1.40 · 1.62 · 1.94 (1m · 5m · 15m)
- code: dea7e29d tree-sha256 510e4677d05a1d54 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
