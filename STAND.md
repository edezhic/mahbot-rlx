# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.43s | 909.9ms | 123.5MiB | 1.71GiB | 104.2MiB | 1.80GiB |
| recognition 30s | 2.98s | 2.44s | 146.4MiB | 1.69GiB | 149.0MiB | 1.79GiB |
| recognition 318s | 19.51s | 18.85s | 231.7MiB | 1.91GiB | 233.8MiB | 2.16GiB |
| synthesis 25 chars | 1.28s | 858.7ms | 331.9MiB | 1.25GiB | 340.1MiB | 1.49GiB |
| synthesis 129 chars | 3.53s | 3.23s | 332.6MiB | 1.50GiB | 347.9MiB | 1.64GiB |
| wake background 1s | 180.1ms | 235µs | 37.2MiB | 452.5MiB | 38.6MiB | 492.5MiB |
| wake active 1s | 278.1ms | 76.0ms | 46.3MiB | 459.4MiB | 42.1MiB | 492.5MiB |

_Measured 2026-11-29 18:25 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 1.83 · 4.04 · 5.08 (1m · 5m · 15m)
- code: e6be5737 tree-sha256 ebd37a604bc9e6ba (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
