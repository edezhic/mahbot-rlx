# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 2.46s | 933.5ms | 118.9MiB | 1.70GiB | 108.1MiB | 1.73GiB |
| recognition 30s | 4.05s | 2.79s | 150.3MiB | 1.74GiB | 151.2MiB | 1.76GiB |
| recognition 318s | 23.30s | 24.96s | 209.9MiB | 1.85GiB | 228.0MiB | 2.08GiB |
| synthesis 25 chars | 2.05s | 1.22s | 334.7MiB | 1.25GiB | 342.1MiB | 1.49GiB |
| synthesis 129 chars | 4.75s | 4.21s | 332.0MiB | 1.50GiB | 332.3MiB | 1.53GiB |
| wake background 1s | 252.9ms | 288µs | 37.9MiB | 448.2MiB | 38.5MiB | 492.6MiB |
| wake active 1s | 325.1ms | 75.2ms | 46.9MiB | 459.4MiB | 42.0MiB | 493.2MiB |

_Measured 2026-12-06 16:17 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 8.04 · 6.28 · 6.82 (1m · 5m · 15m)
- code: 4f343231 tree-sha256 d6b80e187e18cdb0 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
