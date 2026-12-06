# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.27s | 1.84s | 279.0MiB | 466.3MiB |
| recognition 30s | 6.17s | 5.43s | 513.6MiB | 749.6MiB |
| recognition 318s | 60.17s | 54.28s | 580.4MiB | 1.24GiB |
| synthesis 25 chars | 1.55s | 1.16s | 819.1MiB | 1.25GiB |
| synthesis 129 chars | 4.29s | 3.87s | 1.41GiB | 3.04GiB |
| wake background 1s | 146.7ms | 257µs | 27.8MiB | 27.8MiB |
| wake active 1s | 374.0ms | 224.8ms | 104.0MiB | 104.1MiB |

_Measured 2026-12-06 20:18 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 6.37 · 4.51 · 4.44 (1m · 5m · 15m)
- code: d4ae3f29 tree-sha256 8f23c16f838ea4b5 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a tracked file deleted from the worktree is marked absent); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs`, `crates/backends/rlx-mlx-sys` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
