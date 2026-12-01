# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.43s | 908.4ms | 121.8MiB | 1.71GiB | 101.5MiB | 1.78GiB |
| recognition 30s | 2.95s | 2.43s | 146.2MiB | 1.77GiB | 148.8MiB | 1.79GiB |
| recognition 318s | 19.51s | 18.86s | 227.5MiB | 1.91GiB | 233.3MiB | 2.17GiB |
| synthesis 25 chars | 1.29s | 855.2ms | 330.6MiB | 1.25GiB | 338.8MiB | 1.49GiB |
| synthesis 129 chars | 3.56s | 3.13s | 328.4MiB | 1.50GiB | 332.9MiB | 1.65GiB |
| wake background 1s | 183.5ms | 247µs | 37.3MiB | 455.7MiB | 38.2MiB | 492.3MiB |
| wake active 1s | 278.4ms | 75.7ms | 46.2MiB | 459.4MiB | 43.8MiB | 489.5MiB |

_Measured 2026-12-01 06:41 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 1.78 · 1.98 · 2.26 (1m · 5m · 15m)
- code: 9642ddfc tree-sha256 5dbfb70c7f8f8559 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
