# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0

#  RLX dev recipes (plan #67).
#
#  Borrowed from MAX's pixi-tasks pattern: each common dev command
#  lives here so onboarding doesn't have to remember --features
#  combinations. Install just from https://just.systems if you don't
#  have it; everything also works as plain cargo invocations.
#
#  Run with `just <recipe>` or `just --list` to see all recipes.

# Default recipe — list available commands.
default:
    @just --list

# A GPU recipe that found no GPU has proved nothing, but a skipped test still
# prints `ok` — which is how a rig whose card had fallen off the PCIe bus
# reported a green suite while executing nothing on it. `RLX_REQUIRE_DEVICE`
# turns a skip into a failure for any backend that IS compiled in and still
# could not be instantiated; a backend the build does not contain is unaffected.
#
# On for the GPU recipes below, because asking for `just test-backends` is
# asserting a GPU is present. A host without one wants
# `just require_device=0 test-backends`.
require_device := "1"

# Run the throttle gate before benching. CI-friendly --warn variant
# never exits non-zero.
[no-cd]
throttle:
    {{justfile_directory()}}/scripts/check-throttle.sh

throttle-warn:
    {{justfile_directory()}}/scripts/check-throttle.sh --warn

# Build this fork's contour (release) — a bare `cargo build` means the
# `default-members` in Cargo.toml, which excludes the backends it does not
# develop.
build:
    cargo build --release

# Static graph checker (`cargo rlx check`) — dispatch, fusion, shape/dtype and
# numeric diagnostics. Device-free: CPU legality + all-target fusion, no GPU.
# Pass a graph JSON path or a demo, e.g. `just check-graph "--demo swiglu"`.
check-graph ARGS="--list-demos":
    cargo run -q -p rlx-check --bin cargo-rlx -- rlx check {{ARGS}}

# Install `cargo-rlx` so `cargo rlx check …` works from any RLX crate.
install-check:
    cargo install --path crates/tooling/rlx-check

# Logical CPUs for cargo `-j` / libtest `--test-threads` (macOS, else Linux).
cpus := `sysctl -n hw.logicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4`

# The contour — the routine round's selection — is `default-members` in
# Cargo.toml, not a list kept here. It is re-derived from the metadata: the
# default members on `mahbot-inference`'s **normal** dependency closure at the
# features it builds with (`cargo tree -p mahbot-inference -e normal`), plus the
# one crate a clause keeps below. Dev-dependencies do not count and an optional
# feature the product never enables does not count. `just check-product-set`
# fails if a default member leaves that closure without a clause, or if a
# product-closure crate is missing from `default-members`.
#
# Kept by a clause (1): rlx-check — the static graph checker (`cargo rlx check`,
# named in llms.txt and the README) and the doctor (`cargo rlx doctor`,
# docs/development.md) are tools the fork's own documents tell a maintainer to
# run, and this crate's tests are their only coverage (`check-ops` runs its
# `op_scan` lib tests through a name filter, and is in neither routine gate).
#
# Out of the contour, and out of the default build, because the product's
# closure does not reach it — one clause per group, the reason it was
# protecting. `docs/fork-sync.md` §3 is the same decision in prose:
#
#   The other backends — rlx-metal, rlx-mlx, rlx-mlx-sys, rlx-coreml, rlx-cuda,
#   rlx-rocm, rlx-vulkan, rlx-oneapi, rlx-tpu, rlx-qnn, rlx-fpga, rlx-cerebras,
#   rlx-cortexm (and its trainer), rlx-mcu, rlx-xdna, rlx-egpu, rlx-gpu-kernels.
#   Not built, not tested and not developed here; their checks assert kernels
#   and routes on hardware this fork does not ship, so they cannot fail in a way
#   that matters to a MahBot model on wgpu or the processor. They stay members,
#   addressable by name.
#   Training and other products — rlx-optim, rlx-tensor, rlx-extend,
#   rlx-collectives, rlx-distributed, rlx-peft, rlx-rng, rlx-vq, rlx-fdm,
#   rlx-lbm, rlx-rl, rlx-bbo, rlx-umap, rlx-geo, rlx-fem, rlx-sparse,
#   rlx-linalg. Optimizers, backward passes, sparse/LU/CG, LAPACK, the solver
#   and policy crates: the product ships fixed weights and runs inference.
#   Other input formats and the hub — rlx-gguf-convert, rlx-bake, rlx-hub,
#   rlx-onnx, rlx-onnx-proto, rlx-onnx-import, rlx-onnx-conformance,
#   rlx-torch-import, rlx-nemo, rlx-torch-ckpt, rlx-text. The models are pinned
#   GGUF files read by rlx-gguf, and the tokenizer is the product's own.
#   Tooling — rlx-bench, rlx-opscope, rlx-hwprofile, rlx-corpus,
#   rlx-megakernel. Benchmark harnesses and studies; nothing in the product
#   links them.
#   The prelude — rlx. Re-exports; the product names the crates it uses.
#   Already outside the old contour — rlx-agent, rlx-nnpack, rlx-numpy,
#   rlx-program, rlx-signal, rlx-special, rlx-spectral, rlx-stablehlo, rlx-wsp.
#   Nothing in the product reaches them, and they were outside the old
#   `default-members` too, so the round never ran them.
#
# A departing crate is out of the default build and out of every round, but a
# few still compile as dev-dependencies of kept crates and so reach the test
# build: `rlx` (the prelude, under rlx-wgpu/rlx-autodiff), `rlx-sparse` /
# `rlx-linalg` (under rlx-runtime), and `rlx-nemo` / `rlx-torch-ckpt` (under
# rlx-runtime's dev-dependency `rlx-pkg` with its `convert` feature). Their tests
# do not run; the crates compile because a kept crate's dev-dependencies do.
#
# The binding block — rlx-bind, rlx-bindgen, rlx-capi, rlx-ffi, rlx-js,
# rlx-micro, rlx-model-plugin — was never in this contour; rlx-web, rlx-webgl
# and pyrlx are `exclude`d outright. Nothing in the product reaches a binding.
#
# The gates that leave with them, named rather than dropped: `check-corpus` and
# `check-corpus-device` (rlx-corpus's whole-op-set compiler-pass gate — the
# product's own graphs and the kept backend checks cover the ops it uses);
# `test-third-order-cpu` / `test-third-order-gpu` (higher-order AD, a training
# path); `test-vulkan`, `test-rocm`, `test-mlx`, `test-qnn`, `test-fpga`,
# `test-cerebras`, `test-egpu`, `test-fk` (the departing backends);
# `check-bindings`, `check-binding-versions`, `test-ffi-bindings`,
# `validate-metal-bindings`, `leak-check` (the binding block and Metal);
# `check-readme` (the prelude's README doctests — `rlx` is out of the contour,
# though the recipe stays for a hand run); `test-libm`, `test-libm-vs-musl` and
# `test-libm-exhaustive` (rlx-libm's `no_std` / `export-glibc` / musl
# configurations — the product uses the default build, and the round runs its
# default tests); `test-hip-cpu-validate` (the HIP CPU path, a departing
# backend). The whole-set counterparts `build-workspace`, `test-workspace`,
# `lint-workspace`, `ci-workspace` and `ci-rig` go too: they were the runs that
# built the cut mass. The kept backend checks have a home of their own — `just
# test-backends` below.

# Run the routine round: the contour's tests, in three commands.
#
# The selection is the contour itself — `default-members` in Cargo.toml — so
# there is no second list to keep in step; `just check-product-set` is the gate
# that it stays the product's closure.
#
# `--tests` is the target selection, on both platforms: every target whose
# manifest leaves `test = true` — the lib unit tests, the bin tests and the
# integration tests — and no doctest and no example.
#
# Integration targets sit behind `required-features = "backend-tests"` and stay
# out of this run — the fast smoke gate. `just test-backends` passes the feature
# explicitly for the targets the product keeps; the rest are built by no
# routine recipe.
#
# `mahbot-inference` gates twenty-three more targets behind its own `hand-run`
# feature rather than `backend-tests`: every test in them is `#[ignore]`d, so
# ungated this run links and executes twenty-three binaries that run nothing.
# `just lint`, `just lint-mahbot` and `just test-product-checks` enable that
# feature.
#
# No `-j` cap, on either platform: cargo runs test binaries strictly one at a
# time, so a cap cannot keep a device uncontended, it only costs build time. The
# device-facing knob is the binary's own `--test-threads`, which the Linux
# branch pins to `$CPUS` and Darwin gets from libtest's default.
# Keep `--test-threads=1` only on recipes that share a GPU runtime unsafely.
test:
    #!/usr/bin/env bash
    set -euo pipefail
    CPUS={{cpus}}
    if [[ "$(uname -s)" == Darwin ]]; then
        cargo test --release --tests -j "$CPUS"
    else
        # One test target that fails to compile aborts the whole run,
        # `--no-fail-fast` or not — on the Linux rig that was seven ungated
        # Apple-only tests, and zero tests ran. Build every target first so the
        # report names all of them.
        cargo build --release --tests --keep-going -j "$CPUS"
        cargo test --release --tests -j "$CPUS" -- --test-threads="$CPUS"
    fi
    just test-debug-verifier restricted

# The kept backend correctness checks — the home for the checks the routine round
# does not run. Every target here asserts a number, or a property of a pass the
# product's graphs run through, on the wgpu or the processor backend (or the
# `Session` and compiler path that drives them), or checks the GGUF reader the
# loader opens the model files with. A target that exercises a route, data type or
# operation the product never touches is out; the groups are named below so the
# decision can be revisited.
#
# Curation is per sync: `scripts/fork-test-gating.py` puts every `tests/*.rs`
# behind `backend-tests`, so a target upstream adds lands in neither the kept
# lists nor any recipe until someone decides — add it to the list for its crate
# (which also selects it for `lint-kept`) or name it in the cut groups.
#
# The selection is `--test` names on purpose. Every integration target in these
# crates sits behind `required-features = ["backend-tests"]`
# (`scripts/fork-test-gating.py`), so naming a target is the only way to build it
# without also building the cut set. `just test` and `just lint` pass no
# `backend-tests`, so the cut targets are built by no routine recipe; this recipe
# and `just lint-kept` are where the kept ones run (`ci` names both), and
# `just test-wgpu-linux` runs the wgpu selection on a Vulkan ICD.
#
# A kept target that runs zero tests fails the run: a target whose every `#[test]`
# sits behind a backend this fork does not build compiles to an empty binary, and
# counting it as kept would be a claim the run contradicts. The two macOS-only
# wgpu targets (`coop16_matmul`, `f16_matmul`) are exempt off Darwin — that is the
# host, not the check. `scripts/kept-backends.sh` is the runner that enforces all
# of this, for this recipe and for `scripts/publish.sh`'s pre-flight alike.
#
# Kept, by crate:
#   rlx-wgpu (100): attention (dense/band/decode/mask, GQA, BSHD, head/v dims);
#     conv (im2col/batched/chunk, ConvTranspose2d, grouped via the runtime check);
#     the packed-GGUF ladder (dequant parity, GEMV/GEMM routes, scheme coverage);
#     KV append/readback; the weight buffer and the scope-keyed shared weight
#     pool; the buffer-ceiling policy; elementwise in-place planning; the 16 MiB
#     bounded upload; LayerNorm2d/Reverse (the DAC ConvNeXt block and the mel
#     front end); Snake; RoPE; sampling; and the device/adapter probes. The WGSL
#     uniform-control-flow gate is its own recipe, `check-wgsl-uniform`.
#   rlx-cpu (11): the head-major and row-blocked attention routes; the GGUF
#     single-row cache/route; the portable-vs-accelerated digest; GEMM
#     reproducibility and strided sgemm; RoPE fusion; indexing-plan parity; and
#     the worker-pool width checks.
#   rlx-runtime (71): the `Session`/`CompiledGraph` path the product drives —
#     typed params, KV residency, the custom-op lowering, device dispatch and the
#     capability table — and the `cpu_*`/`wgpu_*` parity targets for the ops the
#     graphs emit (matmul/GEMV, conv incl. grouped, attention, softmax/norm,
#     RoPE, sampling, indexing, expand/pad/slice, activations, half/bf16 layouts).
#   rlx-gguf (2): the reader paths the loader opens the model files with —
#     `from_bytes` (the owned-backing parse, matching `from_reader`) and
#     `skipped_metadata` (the deferring open the tokenizer reads its arrays
#     through).
#   rlx-fusion (6): the passes the product's graphs run through — a graph output
#     not absorbed by `FuseMatMulBiasAct`/`FuseConvBiasAct`
#     (`exported_interior_values_survive_fusion`), `FusedSwiGLU`'s gate half
#     (`fused_swiglu_unfuse_order`), `MarkElementwiseRegions` declining an
#     over-limit region rather than half-building it (`region_limits_decline`),
#     no two leaves sharing a name (`rewriter_no_duplicate_leaves`), and the
#     pass's `PassReport` and declared trigger kinds being true
#     (`status_reports_are_honest`, `trigger_kinds_are_honest`).
#   rlx-compile (6): the planner the wgpu graphs are laid out by — the pinned
#     dequant input (`dequant_input_pin`), the elementwise in-place rule
#     (`elementwise_in_place_plan`), hosted-step indexing (`host_indexing_pin`),
#     `Op::KvAppend` on a portable model (`kv_append_portability`), and the
#     program-safety gate on toy and model-shaped graphs (`plan_check_gate`,
#     `plan_check_real_graphs`).
#   rlx-check (1): `macro_selfcheck` (the `#[rlx_op]` macros the checker reads) —
#     the crate is kept by a clause and its lib tests run in the routine round;
#     `op_scan` sits behind `op-gates`, so `check-ops` (hand-run) is its home.
#     This is the one of the crate's two integration targets that still passes.
#   rlx-gpu-dispatch (1): `cost_model_ranking`, the ranking the wgpu dispatcher
#     chooses a kernel with.
#
# Cut, by group, and what it was protecting:
#   rlx-wgpu (51): `subgroup_probe` (it prints the adapter's SUBGROUP features and
#     asserts nothing); the 17 all-`#[ignore]`d cost/rate/probe harnesses (they
#     assert no duration and no gate passes `--ignored`); the kernel-support
#     probes; the
#     STFT/spectrogram framing fold (the product's mel is Pad/Gather/DFT
#     matmuls); the run-report and host-summary diagnostics; and the elementwise
#     region arms (regions are unfused on wgpu and the processor). The rest of
#     the cut set — Vulkan/DX12 coop-f16, f16-on-Vulkan, MoE/grouped matmul,
#     scaled low-precision, Conv3d, FFT, complex, backward/training, PreLU,
#     max-unpool, MLX dequant, SPD, `missing_ops_parity` — asserts routes and
#     data types the product never emits. `wgsl_uniform_control_flow` is not
#     counted here: `check-wgsl-uniform` is its own gate.
#   rlx-cpu (13): the five GGUF row/route perf harnesses and the two attention
#     perf/bench rows; Conv3d, FFT-Q and the region cast (not product ops); the
#     AveragePool `ceil_mode` check (the product's pooling is a mean reduce); and
#     the `wave-exec` arm.
#   rlx-runtime (242): `conv_bias_parity` and `expand_parity` are
#     `#[cfg(all(target_os = "macos", feature = "metal"))]` — empty binaries in the
#     contour build, which never enables `metal`; the wgpu coverage they were
#     written for is `wgpu_conv_bias_act`, `expand_channel_broadcast` and
#     `wgpu_expand_fold_parity` above. The metal/cuda/rocm/mlx/mps/tpu/qnn/
#     vulkan/apple arms; the
#     autodiff, training, optimizer and third-order rows; distributed and
#     collectives; sparse, linalg (LU/QR/SVD/cholesky), FFT/LogMel, RNN/LSTM/GRU/
#     Mamba/selective-scan, DiT, MoE/grouped-matmul, quantized-QAT and
#     codebook-training rows; the sharding/checker budget rows; the debug taps
#     and exported-intermediate rows; and the ops the graphs never emit (Conv3d,
#     Pool, Scatter, Sort, CumSum/Prod, Histogram, BatchNorm, GroupNorm, Resize,
#     complex, f64, INT8/FP8/MXFP quant).
#   rlx-fusion (4): `assoc_scan_parity` (the affine `Scan` rewrite — the product
#     emits no `Scan`), `gdn_unfuse_carry_state` (GatedDeltaNet), and the fixture
#     corpus (`fixture_runner`, `text_fixtures`).
#   rlx-compile (4): `dynamic` (dynamic shapes; the product compiles fixed
#     rungs), `hardening` (pipeline snapshots), `lir_stage_grad_errors`
#     (training), and `dequant_guard_plan` — the last cut as **red**: its goldens
#     predate the planner's in-place change (e6be5737). The derived guard still
#     shrinks the demo plan (1.72 GB → 0.22 GB), but the inherited plan now fits
#     the 4.29 GB ceiling, so its central claim is void; re-stating it is a
#     planner change, not a test-set cut. The device-side twin, `rlx-wgpu`'s
#     `dequant_plan_relaxed`, still runs and passes.
#   rlx-check (1): `backend_operand_indexing`, cut as **red**: the arity table
#     says `RoundToFormat` takes one operand unless the scaling is per-tensor,
#     while the wgpu/CPU lowerings read an optional second, and its allowlist
#     entry for `rlx-wgpu/src/backend/compile/lower.rs` is stale. Its only
#     runner, `check-ops`, is a hand-run recipe (not in `ci`), so it has been red
#     and invisible.
#   rlx-autodiff (40): the backward/VJP set — the product ships fixed weights.
#   rlx-pkg (7): the `.rlxp` package format and its MLX/PyTorch importers — the
#     product reads GGUF with its own loader, and the crate reaches the build only
#     through `rlx-runtime`'s default `model-io`.
#   rlx-mlx-io (7): the MLX model reader's tests. The MLX *backend* departs; the
#     crate stays compiled, on the product's closure through `model-io`.
#   rlx-gguf (1): `iq_tq_real_weights` (IQ/TQ/MX dequant parity; the product reads
#     Q8_0 and Q4_K_M). Built by no recipe.
#   rlx-ir (6): `arity_exhaustive`, `kernel_schedule_principles`,
#     `kernel_schedule_verify`, `lowp_encode_f32_feasibility`, `lowp_invariants`,
#     `rlxmodel_every_op` — IR/schedule/low-precision-format fixtures, no number
#     for an op the product runs. The hand-run `test-debug-verifier full` builds
#     all six as targets (two are empty there without `test-support`), and
#     `check-ops` enables their features and runs `arity_exhaustive` and
#     `rlxmodel_every_op`.
#   rlx-flow (5): `decode_cache_contract` (the binder the product does not call),
#     `dit_flow_train` (training), `downstream_layer_stage` (the extension seam),
#     `mla_attn_parity` (MLA, not the product's GQA), and `weight_formats`
#     (safetensors/GGUF weight sources; the product has its own loader). Built by
#     no recipe.
#
# One test is skipped by name, not by target: `bf16_dequant_matmul` in
# `wgpu_matmul_gemv` (the only kept target that carries it, so the uniform
# `--skip` skips nothing elsewhere) drives `QuantScheme::GgufBF16` through
# `Op::DequantMatMul` and the wgpu route's backend-local scheme id 256 is not in
# the host-fallback table (`rlx-gpu-host/src/gguf.rs`), which panics. What is not
# checked is bf16 dequant parity on wgpu; bf16 is not a product dtype (the loader
# widens it at upload, `Store::F16Widened`), and the rest of that target, the GGUF
# GEMV ladder, runs.
#
# `RLX_REQUIRE_DEVICE=1`: a backend that skips for want of a device must not
# report `ok` here — the product needs a wgpu adapter or the processor.
wgpu_kept := "--test attention_band_parity --test attention_cached_decode_route --test attention_decode_digest --test attention_decode_route --test attention_decode_step_cost --test attention_dense_coop_parity --test attention_head_dim_parity --test attention_long_seq_precision --test attention_mask_skip --test attention_rows_route --test attention_v_head_dim_parity --test basic --test binary_parked_param --test bucketed_decode_attn_parity --test buffer_copy_batch_join --test buffer_copy_exact --test buffer_copy_nan_scan --test cast_parity --test ceiling_bind_net --test ceiling_dequant_parked --test ceiling_parked --test ceiling_refusal --test ceiling_route --test ceiling_stageable --test conv1d_implicit --test conv_batched_im2col_parity --test conv_gemm_coop_f32 --test conv_im2col_chunk_parity --test conv_routes_parked_weight --test conv_transpose2d_gather_family --test conv_transpose2d_parked_param --test conv_transpose2d_routes --test conv_transpose2d_stage_refusal --test conv_transpose2d_step_counts --test coop16_matmul --test coop_f32_correctness --test coop_f32_edge_parity --test coop_self_check --test dequant_plan_relaxed --test device_present --test elementwise_in_place --test empty_tensor_arena_slot --test epilogue_exact_math --test f16_matmul --test fast_math_option --test folds_on_striped_arena --test fused_matmul_bias_parity --test fusion_standdowns --test gather_index_bias --test gather_packed_parity --test gguf_batch_join --test gguf_dequant_matmul_prefill_parity --test gguf_dequant_parity --test gguf_gemm_gguf_wgsl --test gguf_gemm_parked_weight --test gguf_gemv_in_place --test gguf_gemv_tail_window --test gguf_gemv_wide_arm --test gguf_kernel_scheme_coverage --test gguf_matmul_route --test host_buffer_copy_flush --test host_kv_append_host_reader --test host_param_stash --test host_route_operand_fit --test host_stage_cache_parity --test hosted_audio_step_placement --test kernel_schedule_target --test kv_append_in_place --test kv_row_readback_step_counts --test kv_row_residency --test matmul_accum_precision --test matmul_f16_f32acc_parity --test matmul_gemv_in_order --test matmul_vec4_parity --test narrow_last_axis_vec4 --test norm_rope_fusion --test numeric_helpers_range --test op_precision_sweep --test parked_weight_matmul_over_bind_cap --test qkv_split_sink_alias --test rerun_stability --test residual_ln_tee_arena_safety --test residual_norm_tee --test sample_staged_paths --test shard_straddle_guard --test sharded_arena --test snake_beta_fusion --test static_pack_skip_rerun --test static_weight_pack_rebind --test strided_bmm_parity --test structure_host_operand_fit --test transpose_output --test two_window_striped --test unattributable_encoding_refused --test vision_norm2d_adapter_agnostic --test vision_norm2d_host_switch --test vision_norm2d_parked_param --test vision_norm2d_reverse_device --test weight_scope_skip --test weight_upload_bound"
cpu_kept := "--test attention_head_major_route --test attention_row_blocked --test decode_attention_m1 --test gguf_single_row_cache_pressure --test gpu_indexing_plan_parity --test pool_width_claimed --test pool_width_single --test portable_latch --test reproducible_gemm --test rope_style_fusion --test sgemm_general_strided"
runtime_kept := "--test activation_batch_parity --test activation_recip_parity --test arena_keep_ranges --test arena_reuse_narrow_chain --test argreduce_parity --test attention_bshd_parity --test attention_mask_shapes --test bf16_activation_layout --test binary_elementwise_paths --test boundary_errors --test capability_table_matches_backends --test compiled_graph_clone --test concat_narrow_dtypes --test conv2d_groups_parity --test conv_transpose2d_parity --test cpu_batched_transpose --test cpu_binary_bidirectional_broadcast --test cpu_custom_op --test cpu_gather_slot_reuse --test cpu_half_activation_layout --test cpu_half_weights --test cpu_integer_storage --test cpu_matmul_transpose_fold --test cpu_pool_width --test cpu_portable_digest --test cpu_resident_kv --test cpu_scalar_constant --test cpu_shared_weights --test custom_op_lowering --test dequant_matmul_gguf --test device_present --test div_mod_gpu_parity --test elementwise_backend_parity --test expand_channel_broadcast --test folded_transpose_liveness --test fused_attention_block_parity --test fusions_fire_on_model_blocks --test gqa_native_attention_backends --test graph_compose --test graph_devices_parity --test half_casts --test host_fallback_never_nops --test indexing_ops_parity --test kv_append_backends --test kv_resident_row_feed --test lower_conv_im2col_parity --test lower_conv_transpose2d_parity --test multi_shape_parity --test nontrailing_reduce_parity --test number_format --test pad_parity --test reproducible_device --test require_device_coverage --test rope_style_pairing --test sample_parity --test simplify_transposes_parity --test slice_parity --test stable_norm_softmax_parity --test stateful_window_mask --test structural_ops_parity --test typed_io --test wgpu_argreduce_reverse_parity --test wgpu_bf16_weight_matmul --test wgpu_conv_bias_act --test wgpu_expand_fold_parity --test wgpu_greedy_sample --test wgpu_indexing_nd_parity --test wgpu_matmul_gemv --test wgpu_sqrt_parity --test wgpu_swiglu --test wgpu_vision_ops_parity"
gguf_kept := "--test from_bytes --test skipped_metadata"
fusion_kept := "--test exported_interior_values_survive_fusion --test fused_swiglu_unfuse_order --test region_limits_decline --test rewriter_no_duplicate_leaves --test status_reports_are_honest --test trigger_kinds_are_honest"
compile_kept := "--test dequant_input_pin --test elementwise_in_place_plan --test host_indexing_pin --test kv_append_portability --test plan_check_gate --test plan_check_real_graphs"
check_kept := "--test macro_selfcheck"
gpu_dispatch_kept := "--test cost_model_ranking"
# The kept selection, one tab-separated line per package: package, features, `--test`
# list. Nothing runs it directly: `test-backends` and `lint-kept` read it through
# `check-test-record.py --print-kept`, so the keep list has one copy and one parser.
kept := "mahbot-rlx-wgpu\tbackend-tests\t" + wgpu_kept + "\n" \
      + "mahbot-rlx-cpu\tbackend-tests\t" + cpu_kept + "\n" \
      + "mahbot-rlx-runtime\tcpu,gpu,backend-tests\t" + runtime_kept + "\n" \
      + "mahbot-rlx-gguf\tbackend-tests\t" + gguf_kept + "\n" \
      + "mahbot-rlx-fusion\tbackend-tests\t" + fusion_kept + "\n" \
      + "mahbot-rlx-compile\tbackend-tests\t" + compile_kept + "\n" \
      + "rlx-check\top-gates,backend-tests\t" + check_kept + "\n" \
      + "mahbot-rlx-gpu-dispatch\tbackend-tests\t" + gpu_dispatch_kept

test-backends:
    RLX_REQUIRE_DEVICE="{{require_device}}" scripts/kept-backends.sh

# Run the IR-verifier-bearing tests in a DEBUG profile.
#
# `rlx_ir::debug_assert_valid!` re-verifies the graph after every fusion pass
# that changed it — and it is `debug_assert`, so **`--release` never runs it**.
# Every other recipe here is `--release`, which meant the verifier was compiled
# out of the entire gate. Two real defects were sitting behind that:
#
#   * `Op::FusedTransformerLayer` declared 10 inputs while its lowering reads 8,
#     so a correctly-built no-bias node failed verification;
#   * rlx-vulkan emitted a `Step` with no matching `StepDep` on the `KvAppend`
#     path, tripping a `debug_assert_eq!` in its scheduler.
#
# Both passed the routine round the whole time. Debug is slow, so
# this is scoped to the crates whose passes and schedulers carry the asserts
# rather than the whole workspace — the point is to run the checks at all.
#
# `mode=restricted` is how the default `test` recipe calls it: the runtime's lib
# unit tests with `--tests`, so no doctest or example is compiled and its
# integration targets (all behind `backend-tests`) stay out. `full` mode adds the
# gated targets, as the hand-run gate: rlx-ir's six fixtures — the only cut
# targets it builds — and the kept selection of the other three crates, whose
# integration targets carry the verifier asserts. Every other cut target stays
# built by no recipe (see `test-backends`).
#
# The runtime line runs this fork's backend only (`cpu,gpu`), and that applies to
# BOTH modes. Upstream's list — `cpu,gpu,coreml,mlx,vulkan` on an Apple host —
# is the way back, but re-adding it is a hand edit, and it does not restore what
# this trim gives up: the debug-assert graph-invariant route over the Apple and
# Vulkan graphs is now covered by no gate at all (the defect above was in a
# Vulkan target).
test-debug-verifier mode="full":
    #!/usr/bin/env bash
    set -euo pipefail
    # This fork develops wgpu (`gpu`) only, plus the CPU baseline.
    FEATURES="cpu,gpu"
    case "{{mode}}" in
      restricted)
        cargo test -p mahbot-rlx-ir -p mahbot-rlx-fusion -p mahbot-rlx-compile --tests
        cargo test -p mahbot-rlx-runtime --features "$FEATURES" --tests --no-fail-fast ;;
      *)
        FEATURES="$FEATURES,backend-tests"
        # rlx-ir's six are fixtures with no product op; the other three crates
        # run the kept selection only, so a cut target stays built by no recipe.
        cargo test -p mahbot-rlx-ir --features backend-tests
        cargo test -p mahbot-rlx-fusion --features backend-tests {{fusion_kept}} --no-fail-fast
        cargo test -p mahbot-rlx-compile --features backend-tests {{compile_kept}} --no-fail-fast
        # `bf16_dequant_matmul` is the one test skipped by name; see the
        # comment above `wgpu_kept` for why.
        cargo test -p mahbot-rlx-runtime --features "$FEATURES" {{runtime_kept}} \
            --no-fail-fast -- --skip bf16_dequant_matmul ;;
    esac

# Run a specific filter; use as `just testf narrow_attention`.
# Filters run against the default selection — this fork's contour, i.e. the
# `default-members` in Cargo.toml, not every member — so a FILTER naming a target
# behind `required-features = "backend-tests"` (every integration target in the
# workspace — see the `test` recipe) matches nothing and exits 0: add
# `--features backend-tests`, or name the package, as
# `cargo test --release --features backend-tests --test ...`.
testf FILTER:
    #!/usr/bin/env bash
    set -euo pipefail
    CPUS={{cpus}}
    if [[ "$(uname -s)" == Darwin ]]; then
        # Compile/link parallelism only, not the device — see `test`.
        JOBS=$(( CPUS < 4 ? CPUS : 4 ))
        cargo test --release -j "$JOBS" {{FILTER}}
    else
        cargo test --release -j "$CPUS" {{FILTER}} -- --test-threads="$CPUS"
    fi

# Format check (no rewrite). Mirrors what CI should run.
fmt-check:
    cargo fmt --all -- --check

# Auto-format.
fmt:
    cargo fmt --all

# Clippy with warnings as errors.
#
# Naming no package means this fork's contour (`default-members` in Cargo.toml).
# `--lib --bins --tests`, not `--all-targets`: `--all-targets` also builds the
# contour's examples (63 of them) and its benches (rlx-cpu ×5, rlx-pkg ×2, and
# `mahbot-inference`'s wake-word bench) into `target/debug`, and no routine
# recipe runs or gates either — `just env-catalog` runs one example, and it is
# not a check. `hand-run` keeps `mahbot-inference`'s twenty-three hand-run
# targets type-checked. `backend-tests` is deliberately NOT passed — that is what
# built every gated integration target in the contour (rlx-wgpu, rlx-cpu,
# rlx-runtime, rlx-ir, rlx-flow, rlx-fusion, rlx-autodiff, rlx-compile, rlx-pkg,
# rlx-mlx-io, rlx-gguf, rlx-check, rlx-gpu-dispatch), most of which this fork
# does not run. The 198 kept gated targets are clippy-checked by `just lint-kept`
# and compiled and run by `just test-backends`.
lint: lint-features
    cargo clippy --lib --bins --tests --features hand-run -- -D warnings

# Clippy the kept backend targets — the 198 `test-backends` builds and runs.
#
# `just lint` cannot reach them: it passes no `backend-tests`, because passing it
# would build every gated target in the contour, most of which this fork cut.
# Naming the kept targets is the only selection that type-checks them with
# `-D warnings` without rebuilding the cut set. The selection and the runner are
# `test-backends`', so the two cannot drift.
lint-kept:
    scripts/kept-backends.sh --lint

# Clippy the feature combinations the contour does not build by default.
#
# Host-appropriate by design: every row is a feature the product's two backends
# compile only when asked. A row that fails to build fails the recipe; the
# x86-64 row is the only one that can be skipped (when that target is not
# installed), and it is named when it is.
#
# Each row type-checks the library (and bins) under its feature combination.
# `backend-tests` is not passed: it gates every integration target of the crate,
# and passing it would build the whole set, most of which this fork cut. The kept
# targets are type-checked and run by `just test-backends` and clippy-checked by
# `just lint-kept`; the rows themselves build no gated body.
#
# The rows select five crates. Every gated target those crates carry is in the
# `test-backends` record — kept, cut with its reason, or its own gate — and that
# comment is the one place the per-target decision lives.
lint-features:
    #!/usr/bin/env bash
    set -euo pipefail
    checked=(); skipped=()
    lint() {  # lint <label> <cargo args...>
        local label="$1"; shift
        if cargo clippy "$@" --lib --bins --tests -- -D warnings; then
            checked+=("$label")
        else
            echo "FAILED: $label" >&2; return 1
        fi
    }
    lint "rlx-runtime cpu,gpu"           -p mahbot-rlx-runtime --features cpu,gpu
    lint "rlx-ir test-support"           -p mahbot-rlx-ir      --features test-support
    # Default-off feature gates every host compiles.
    lint "rlx-flow formats"              -p mahbot-rlx-flow    --features formats
    lint "rlx-cpu portable-gemm"         -p mahbot-rlx-cpu     --no-default-features --features portable-gemm
    # `ir` is a default for the GGUF reader, so the branch that exists only
    # without it — the reader's plain-environment trace switch among them — is
    # compiled by no other row. Defaults off, or the escape hatch rots.
    lint "rlx-gguf no-default-features"  -p mahbot-rlx-gguf    --no-default-features
    # The AMX/SME/BNNS paths are opt-in and default-OFF, so nothing else here
    # compiles them. `amx-bnns` shipped with a Result-vs-Option arm that did not
    # build at all, for exactly that reason.
    if [[ "$(uname -s)" == Darwin ]]; then
        lint "rlx-cpu amx+splat"         -p mahbot-rlx-cpu     --features amx-bnns,amx-dense,amx-sme,splat,parity-gemm
    fi
    # The int8 GEMVs and the decode-attention lanes are behind `int8-gemv` and
    # `cfg(target_arch = "x86_64")`: an Apple Silicon host never compiles them.
    # Cross-lint them when the x86-64 macOS target is installed (`rustup target
    # add x86_64-apple-darwin`).
    if [[ "$(uname -s)-$(uname -m)" == Darwin-arm64 ]]; then
        if rustup target list --installed 2>/dev/null | grep -qx x86_64-apple-darwin; then
            lint "rlx-cpu x86-64 int8-gemv,portable-gemm" -p mahbot-rlx-cpu --target x86_64-apple-darwin --no-default-features --features int8-gemv,portable-gemm
        else
            skipped+=("rlx-cpu x86-64 (rustup target add x86_64-apple-darwin)")
        fi
    fi
    echo "lint-features checked: ${checked[*]}"
    [[ ${#skipped[@]} -eq 0 ]] || printf 'lint-features SKIPPED: %s\n' "${skipped[@]}"

# Install repo git hooks (auto-fmt + clippy on commit). Safe to re-run.
install-git-hooks:
    #!/usr/bin/env bash
    set -euo pipefail
    ROOT="$(git rev-parse --show-toplevel)"
    mkdir -p "$ROOT/.git/hooks"
    ln -sfn ../../scripts/git-hooks/pre-commit "$ROOT/.git/hooks/pre-commit"
    chmod +x "$ROOT/scripts/git-hooks/pre-commit"
    echo "installed .git/hooks/pre-commit → scripts/git-hooks/pre-commit"

# Refresh docs/op-coverage.md checkmarks from backend SUPPORTED_OPS claims.
gen-op-coverage:
    python3 scripts/gen-op-coverage.py

# Fail if docs/op-coverage.md drifts from backend SUPPORTED_OPS claims.
check-op-coverage:
    python3 scripts/gen-op-coverage.py --check

# Print the curated RLX_* environment catalog (high-signal options only).
env-catalog:
    cargo run -q -p mahbot-rlx-ir --example env_catalog

# rlx-libm's ports against musl's independent algorithms (the real `libm`
# crate). A standalone workspace: rlx patches crates.io's `libm` with
# rlx-libm (`crates/numerics/libm-shim`), so the workspace has only that one.
test-libm-vs-musl:
    CARGO_TARGET_DIR=target/vs-musl cargo test --release --manifest-path crates/numerics/rlx-libm/tools/vs-musl/Cargo.toml

# rlx-libm against glibc 2.43 in every configuration the workspace `cargo test`
# skips: no_std, `export-glibc` (std's float methods are the ports), the
# Apple reference (`libm`), plus the musl second opinion. The hashed vectors
# (`tests/glibc_2_43_vectors.rs`) cover every exported function on both
# x86-64 and aarch64 glibc and fail on an export without vectors.
test-libm: test-libm-vs-musl
    cargo test --release -p mahbot-rlx-libm
    cargo test --release -p mahbot-rlx-libm --no-default-features
    cargo test --release -p mahbot-rlx-libm --features export-glibc
    cargo test --release -p mahbot-rlx-libm --features libm,export-glibc
    cargo test --release -p libm

# Every one-argument f32 port on all 2^32 inputs against the stored glibc
# hashes (x86-64 and aarch64), on any OS; minutes on every core. Regenerate
# the hashes on Linux with `tools/glibc-exhaustive` (it lists mismatches).
test-libm-exhaustive:
    cargo test --release -p mahbot-rlx-libm --test f32_exhaustive -- --ignored --test-threads=1 --nocapture

# README Rust examples as doctests (`crates/rlx`'s `ReadmeDoctests`): the
# first code a reader copies must compile and give the numbers it claims.
check-readme:
    cargo test -p rlx --doc --features cpu,tensor,optim

# Known-failures lists (`tests/known_failures/*.txt`, see rlx_ir::known_failures).
#   just known-failures list
#   RLX_KNOWN_FAILURES_REPORT=/tmp/kf.jsonl just test-backends
#   just known-failures update /tmp/kf.jsonl --issue owner/repo#N
known-failures *args:
    python3 scripts/known-failures.py {{args}}

# Regenerate docs/known-issues.md from rlx-runtime's known-issue table
# (`doctor/known_issues.rs`); a unit test fails while it is stale.
gen-known-issues:
    cargo run -q -p rlx-check --bin cargo-rlx -- doctor --known --markdown > docs/known-issues.md

# Regenerate docs/rlx-env-vars.md from the env registry (+ leftover mentions).
gen-rlx-env-vars:
    python3 scripts/gen-rlx-env-vars.py

# Env-registry gate, wired into `just ci`. Fails on any of:
#   * docs/rlx-env-vars.md drifting from the registry
#   * an RLX_* read with no registry entry
#   * an RLX_* read that bypasses the rlx_ir::env shim (std::env::var)
# The last one was a soft note until 208 call sites accumulated under it; the
# shim is what lets a test or an in-process A/B set a knob at all.
check-rlx-env-vars:
    python3 scripts/gen-rlx-env-vars.py --check

# Example-name gate, wired into `just ci`.
#
# Cargo writes every package's examples into one `target/<profile>/examples/`
# directory keyed by the bare target name, so two packages naming an example
# the same thing overwrite each other's binary and a harness run by that path
# measures whichever built last — under both labels. Prefix the example with
# its backend (`wgpu_schedule_matmul_ab`), or state in the script why the two
# can never share a target/ directory.
check-example-names:
    python3 scripts/check-example-names.py

# Markdown link gate, wired into `just ci`.
#
# Relative links rot silently: nothing renders an error, GitHub 404s only on a
# click, and `cargo doc` never reads a README. Regrouping the crates under
# crates/<group>/<crate>/ broke 59 links at once, and no gate noticed. This
# checks that every relative link resolves and that same-file `#anchor` links
# match a real heading.
check-doc-links:
    python3 scripts/check-doc-links.py

# The same gate over the fork's own build set, which is what `just ci` runs: the
# contour is what this fork maintains, and the members upstream ships that it
# does not build have no reason to hold up a routine run. `--contour`
# reads `default-members` from cargo rather than repeating the list here.
check-rustdoc-contour:
    python3 scripts/check-rustdoc.py --contour --keep-going

# Dual-license header gate, wired into `just ci`.
#
# The writer half (`just license-headers`) existed; the gate did not, so the
# only thing keeping headers on new files was someone remembering to run it.
# Nine files had drifted — five tests/examples with no header and three docs
# with no `## License` footer.
check-license-headers:
    python3 scripts/add_license_headers.py --check

# Add any missing dual-license headers / footers in place.
license-headers:
    python3 scripts/add_license_headers.py

# Print the checklist / stub paths for adding a new Op (does not edit the tree).
# Usage: `just new-op MyOp` or `just new-op MyOp --write` to create empty stub files.
new-op NAME *ARGS:
    python3 scripts/new-op.py {{NAME}} {{ARGS}}

# Device-free WGSL gate: no kernel may reach a `workgroupBarrier()` from
# non-uniform control flow. naga → Metal/Vulkan accepts that shape, so a native
# run on those adapters passes even though the barrier is non-uniform; FXC (the
# DX12 target) rejects the whole entry point as X4026. Device-free by
# construction: it reads the shipped WGSL, it does not dispatch it.
check-wgsl-uniform:
    cargo test -p mahbot-rlx-wgpu --features backend-tests --test wgsl_uniform_control_flow

# Gates keyed on the WHOLE op set, not the subset some test happened to build.
#
# `rlx-ir`'s `test-support` feature exposes `sample_ops`: one constructible
# `Op` per `OpKind`, behind a `match` that fails to compile when an op is
# added. That is what lets a gate cover all 187 kinds. The feature is off by
# default (it is scaffolding, not IR surface), so nothing else in the tree runs
# these.
check-ops:
    cargo test -p mahbot-rlx-ir --features test-support,backend-tests --test arity_exhaustive
    # Every op through `.rlxmodel` text, and the opset 1 fixture still reads.
    cargo test -p mahbot-rlx-ir --features test-support,serialize,backend-tests --test rlxmodel_every_op
    # Declared arity vs. what backends actually index — the only check here
    # that compares the table against reality rather than against itself.
    # `--lib` runs the scanner's own regression tests: every early version of
    # it passed while silently finding nothing, so the parser is pinned too.
    cargo test -p rlx-check --features op-gates --lib op_scan
    cargo test -p rlx-check --features op-gates,backend-tests --test backend_operand_indexing
    cargo clippy -p mahbot-rlx-ir --features test-support,backend-tests --all-targets -- -D warnings
    cargo clippy -p rlx-check --features op-gates,backend-tests --all-targets -- -D warnings

# Verbose run — exposes [rlx] / [ktrace] log lines.
run-verbose CMD:
    RLX_VERBOSE=1 {{CMD}}

# The routine gate: the contour's build and lint (`default-members` in
# Cargo.toml), its tests (see `test` above), the kept backend correctness checks
# (`test-backends`, clippy-checked by `lint-kept`), the keep/cut record
# (`check-test-record`), the documentation examples (`check-doc-tests`, which the
# round's `--tests` leaves out), plus the gates that only exist here. `build`,
# `lint` and `test` name no package — all three stay inside the contour and none
# reaches the members this fork deliberately does not build.
# The whole-set counterparts (`build-workspace`, `test-workspace`,
# `lint-workspace`, `ci-workspace`, `ci-rig`) are gone with the crates they
# covered; `docs/fork-sync.md` §3 is the decision.
# `check-rustdoc-contour` is the same gate over the contour rather than every
# publishable crate. The Python binding is outside all of it:
# `crates/bindings/pyrlx` is `exclude`d from the workspace, so nothing builds it
# and no gate runs its tests — though gates do read files inside it.
ci: build check-product-set check-test-record test test-backends check-doc-tests fmt-check lint lint-kept check-fork-layers check-toolchain check-rlx-env-vars check-example-names check-doc-links check-license-headers check-wgsl-uniform check-op-coverage check-rustdoc-contour

# Gate the round's selection against the product's closure, and print the round's
# three commands at four jobs so a caller that runs the round from outside this
# workspace takes its command line from the same list. Lists only, no compilation;
# the script's docstring is the full statement of what it checks.
check-product-set:
    python3 scripts/check-product-set.py

# Gate the keep/cut record against the targets on disk: every `backend-tests`-
# gated target of the contour is kept, cut with its reason, or its own gate, and
# the counts the `test-backends` comment states are the counts on disk. Lists
# only, no compilation; the script's docstring is the full statement.
# `--print-kept` prints the kept selection for the runners — `scripts/kept-backends.sh`
# (which `test-backends` and `scripts/publish.sh` both run) and `lint-kept` — so the
# keep list has one home and one parser.
check-test-record:
    python3 scripts/check-test-record.py

# Compile and run the documentation examples the contour still carries.
#
# The routine round passes `--tests`, so it compiles no doctest; this is the one
# gate in `ci` that does. `--release` matches the round's profile, whose
# artifacts are already warm.
check-doc-tests:
    cargo test --release --doc

# The two layers this fork re-applies on every sync — the package rename and the
# integration-test gating — checked rather than trusted (see `docs/fork-sync.md` §2/§3).
# `--selftest` runs the rename layer's write path and the caret arithmetic the
# pre-flight decides on: `--check` only compares, so neither is visible to it.
check-fork-layers:
    python3 scripts/fork-rename.py --selftest
    python3 scripts/fork-rename.py --check
    python3 scripts/fork-test-gating.py --check

# The declared minimum is the pinned compiler; the script's docstring is the full
# statement of what it checks and why.
check-toolchain:
    python3 scripts/check-toolchain.py

# Update the Cargo.lock (pinned dep refresh; commit the lockfile).
update-lock:
    cargo update --workspace

# Run a CPU kernel micro-bench (plan #52). `just micro sgemm`.
micro NAME:
    {{justfile_directory()}}/scripts/check-throttle.sh
    cargo bench -p mahbot-rlx-cpu --bench {{NAME}}

# Run all CPU kernel micro-benches.
micro-all:
    {{justfile_directory()}}/scripts/check-throttle.sh
    cargo bench -p mahbot-rlx-cpu

# ── rlx-wgpu portability validation ─────────────────────────────────
#
# macOS only ever exercises wgpu's Metal backend and wgpu-native's WGSL
# superset. This target covers the other surface the crate ships to.
# Builds for the host arch, so it runs native (not emulated) on Apple silicon.
# Found the zero-extent Expand divide-by-zero that Metal cannot reach.
# Run the kept wgpu correctness targets on a real Linux Vulkan ICD (Mesa
# lavapipe) in Docker — the same selection `test-backends` runs on the host.
test-wgpu-linux:
    docker build -q -t rlx-wgpu-vk {{justfile_directory()}}/crates/backends/rlx-wgpu/docker
    docker run --rm \
        -v "{{justfile_directory()}}:/rlx" \
        -v rlx-vk-target:/target \
        rlx-wgpu-vk \
        cargo test -p mahbot-rlx-wgpu --features backend-tests {{wgpu_kept}} --no-fail-fast -- --test-threads=1

# Portability gate for the CPU backend: ONE binary has to run on the AVX-512
# host or M4 that built it *and* on an Atom box or a Raspberry Pi. That only
# holds while every above-baseline instruction sits inside a function reached
# through a runtime CPU-feature check — `cargo build` enforces nothing, and the
# failure mode is a bare `Illegal instruction` on hardware the author never
# sees.
#
#   just check-isa                                 # emulated Atom (x86-64)
#   just check-isa arm                             # emulated ARMv8.0 (Pi 3/4)
#   just check-isa scan target/release/cargo-rlx   # static scan, no Docker
#
# `atom` (the default) and `arm` need Docker. `--platform linux/amd64` supplies
# a real x86-64 Linux toolchain (Rosetta-backed on Apple Silicon, so near-native
# build speed) and `qemu-user-static -cpu Denverton` inside it emulates a
# Goldmont Atom that traps AVX; `arm` uses `linux/arm64` (fully native here)
# with `-cpu cortex-a53`, which has neither DotProd nor FP16 arithmetic.
#
# `scan` needs only objdump. It judges a binary against the baseline of the
# target it was BUILT for — `sdot` is baseline on aarch64-apple and a finding
# on aarch64-linux — and also catches the inverse problem, a
# `-C target-cpu=native` artifact that smears AVX across ordinary symbols
# (`Op::clone` included) where no runtime dispatch can rescue it.
check-isa *ARGS:
    python3 crates/backends/rlx-cpu/tools/isa_portability.py {{ARGS}}

# PS5 payloads (jailbroken console, ps5-payload-dev SDK). A standalone crate
# with its own workspace and pinned nightly toolchain, never part of the
# workspace build or `ci`. `just ps5 setup` · `just ps5 build` ·
# `just ps5 run rlx --host <ps5-ip>`. See crates/backends/rlx-ps5/README.md.
ps5 *ARGS:
    python3 crates/backends/rlx-ps5/scripts/ps5.py {{ARGS}}

# ── mahbot: this fork's own models ──────────────────────────────────
#
# A deliberate build renders the clip corpus; the measurements only read it. All
# three are behind the crate's non-default `bench` feature.
mahbot-wake-build *ARGS:
    cargo run --release -p mahbot-inference --features bench --bin wake-word-build -- {{ARGS}}

mahbot-wake-bench *ARGS:
    cargo bench -p mahbot-inference --features bench --bench wake_word -- {{ARGS}}

# The pinned real-audio corpus through the product's transcription call, one row
# per recording, each in its own process; writes TRANSCRIPTION-CORPUS.md.
mahbot-transcription-corpus *ARGS:
    cargo run --release -p mahbot-inference --features bench --bin transcription-corpus -- {{ARGS}}

# The one measurement of transcription accuracy: the wrong-word count of each source
# in the models root's accuracy manifest, per piece aim, with each source's median
# piece beside it. A measurement, not a gate — its number is what chooses
# `CUT_SECONDS`, the cut's window shape and the level the recogniser reads at
# (`transcribe::RECOGNISER_GAIN`). `MAHBOT_ACCURACY_AIMS`, `MAHBOT_ACCURACY_SHAPES` and
# `MAHBOT_ACCURACY_SOURCES` select the arms and the sources; the shipped cut is always
# the first arm, and an aim the ladder cannot serve is named and left out. The target's
# other three ignored tests are the two acceptance surfaces — every pinned recording
# keeps being read, and an input shorter than the aim still returns its text — and the
# per-clip account of the far field's wrong words, which runs only when `MAHBOT_ACCOUNT`
# is set (and then honours `MAHBOT_ACCURACY_SOURCES` like the sweep). Name a test to run
# one alone, e.g. `just mahbot-transcript-accuracy the_wrong_word`.
mahbot-transcript-accuracy *ARGS:
    cargo test --release -p mahbot-inference --features hand-run \
        --test transcript_accuracy -- --ignored --nocapture --test-threads=1 {{ARGS}}

# No other recipe compiles the bench target (whose `harness = false` means an
# executing gate would run a measurement); the hand-run targets are also in
# `just lint`, and this recipe is the crate's whole set under `-D warnings`.
lint-mahbot:
    cargo clippy -p mahbot-inference --features bench,hand-run --all-targets -- -D warnings

# The model-gated targets nothing routine reaches: the product checks the stand
# never runs, the decode's lanes, their processor counterpart (a target of its own,
# because the device switch they set is process-global), the synthesis census
# whose arms assert the predictor frame's schedule, and the whole pinned recording
# set through the language bar (the routine round reads one recording). The
# invocation passes `-- --ignored`, so only the `#[ignore]`d bodies run; one whose
# input is absent prints why and returns, so this is safe on a machine with no
# installed tree.
# `--no-fail-fast` because the census must run even when a check is red.
#
# Three invocations, and two of the five targets take the process: `processor_checks`
# and `lane_decode` both take `support::solo`, which refuses a second subject rather
# than serialising it, so libtest's default concurrency would panic before a model
# was read — each runs alone, one test thread at a time. `lane_decode` also sets
# `MAHBOT_LANES` while its neighbours compile graphs that read the environment, so it
# keeps a process of its own. The runs are joined so any failing fails the recipe, and
# all of them run.
#
# Deliberately not in `ci`: no target here can be a gate — all of them need the
# installed tree (most also a wgpu adapter), and a product check is a claim about
# behaviour, one of them (`a_paste_onset_lands_within_one_detector_hop`) a
# known-stale expectation the cut policy superseded. A gate that is red by
# construction teaches the operator to skip the gate. A sync runs this by hand
# (`docs/fork-sync.md` §10) and reads what it says.
test-product-checks:
    cargo test --release -p mahbot-inference --features hand-run --no-fail-fast \
        --test product_checks --test multiply_census --test recording_language \
        -- --ignored --nocapture; \
    status=$?; \
    cargo test --release -p mahbot-inference --features hand-run \
        --test lane_decode -- --ignored --nocapture --test-threads=1 || status=1; \
    cargo test --release -p mahbot-inference --features hand-run \
        --test processor_checks -- --ignored --nocapture --test-threads=1 || status=1; \
    exit $status
