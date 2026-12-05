# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.56s | 904.6ms | 122.6MiB | 1.70GiB | 106.8MiB | 1.79GiB |
| recognition 30s | 3.46s | 2.84s | 150.8MiB | 1.74GiB | 152.2MiB | 1.76GiB |
| recognition 318s | 22.42s | 22.31s | 185.5MiB | 1.85GiB | 189.4MiB | 2.03GiB |
| synthesis 25 chars | 1.62s | 955.6ms | 330.8MiB | 1.25GiB | 336.9MiB | 1.56GiB |
| synthesis 129 chars | 3.97s | 3.56s | 328.7MiB | 1.50GiB | 306.3MiB | 1.58GiB |
| wake background 1s | 198.7ms | 250µs | 37.1MiB | 448.3MiB | 37.3MiB | 492.5MiB |
| wake active 1s | 276.8ms | 73.9ms | 46.3MiB | 459.4MiB | 41.2MiB | 505.2MiB |

_Measured 2026-12-04 23:30 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 4.67 · 4.96 · 4.23 (1m · 5m · 15m)
- code: fb126c6d tree-sha256 66f083fa2bfcd0af (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
