# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.48s | 921.0ms | 117.8MiB | 1.71GiB | 101.8MiB | 1.78GiB |
| recognition 30s | 2.99s | 2.41s | 147.4MiB | 1.63GiB | 147.6MiB | 1.79GiB |
| recognition 318s | 19.44s | 18.98s | 229.7MiB | 1.91GiB | 230.3MiB | 2.16GiB |
| synthesis 25 chars | 1.56s | 947.4ms | 331.0MiB | 1.25GiB | 342.8MiB | 1.48GiB |
| synthesis 129 chars | 4.13s | 3.44s | 330.0MiB | 1.50GiB | 349.0MiB | 1.54GiB |
| wake background 1s | 218.6ms | 253µs | 37.5MiB | 451.8MiB | 37.5MiB | 505.5MiB |
| wake active 1s | 320.4ms | 75.2ms | 46.3MiB | 459.4MiB | 41.4MiB | 505.3MiB |

_Measured 2026-11-30 09:59 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.01 · 4.66 · 5.90 (1m · 5m · 15m)
- code: d6377d2d tree-sha256 cca7733693b896d5 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
