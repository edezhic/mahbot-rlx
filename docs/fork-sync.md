# Syncing this fork with upstream

This fork is native-only. It exists to serve the MahBot models — Qwen3-ASR
recognition, Qwen3-TTS synthesis, the CED tagger and the wake-word ear path —
as fast and as small as possible on the wgpu backend. Everything else is kept
close to upstream so that a sync is a port rather than a rewrite.

A sync is the work of replaying upstream's commits on top of the fork's own, and
the rules below are what the last one settled. They are written down because the
alternative is re-deriving them from a hundred conflicted files.

## 1. Port direction is per file, by size

Whichever side holds the larger rewrite of a file is the base, and the smaller
side's changes are ported onto it. Fighting hundreds of conflict regions inside
one function is slower and less safe than rebuilding on the other side.

Measure it rather than guessing:

```sh
base=$(git merge-base HEAD upstream/main)
git diff --numstat "$base" HEAD       -- path/to/file   # fork's rewrite
git diff --numstat "$base" upstream/main -- path/to/file  # upstream's
```

As of the 0.2.20 sync: `gguf_gpu.rs`, `buffer.rs`, `backend/mod.rs` and
`backend/compile/lower.rs` are the fork's (upstream's deltas taken in);
`backend/run.rs`, `unfuse.rs`, `rlx-cpu`'s `blas.rs`/`exec_dispatch.rs`,
`rlx-compile`'s `memory.rs` and `rlx-flow`'s `weight.rs` are upstream's (the
fork's work re-applied). Re-measure each sync; these do not stay true.

## 2. The rename layer is a layer, not a change

Every crate this fork publishes carries a `mahbot-` package name at the fork
version, aliased through the workspace dependency table. Upstream's manifests
carry upstream's names. Taking them wholesale loses the rename; fighting hunk by
hunk through the manifests is worse. So the rename is re-applied on top of
whatever the merge produced, as its own step:

```sh
python3 scripts/fork-rename.py          # apply
python3 scripts/fork-rename.py --check  # gate: `just check-fork-layers`, and
                                        # the pre-commit hook when a manifest is staged
```

`FORK_VERSION` in that script is the release process's number, not the sync's, and
it is the one place the number is authored: the script stamps every manifest from
it, `--check` fails on any that disagrees, and `scripts/publish.sh` reads it from
the same file rather than restating it. See [fork-publishing.md](fork-publishing.md)
for what the layer covers.

## 3. The build contour stays narrow, and the round stays on the product

The default build and lint set is CPU, wgpu and the non-backend crates. The
Apple, NVIDIA, AMD, Intel, TPU and embedded backends are workspace members but
are not built by default; the two browser-oriented crates and the Python binding
are excluded outright. Upstream has no `default-members` narrowing at all, and a
bare `cargo build` on its root manifest compiles every backend — a silent,
expensive regression in the routine loop rather than in the product.

New upstream members are added to `members` (they are new directories and cannot
conflict); `default-members` and `exclude` stay exactly as they are, apart from
the binding block below. The build, lint, doc and publish gates follow that
narrowing: `just build` and `just lint` are bare, and `just build-workspace` /
`just lint-workspace` are their once-per-sync whole-set counterparts. A gate over
a crate that *is* in the contour (`check-corpus`, `test-third-order-cpu`,
`check-rustdoc-contour`) belongs in the routine loop.

`just test` is narrower still, and a sync takes that narrowing as it finds it.
The round runs the **product set** — the default members on `mahbot-inference`'s
normal dependency closure at the features it builds with, plus `rlx-check` by a
clause, enumerated once as `product_set` in the Justfile with a clause for every
default member that leaves. It is a recipe-level selection on purpose: compiling
test harnesses for crates the product does not link is what made the round too
expensive, and no cap is raised to fit it. `default-members` is unchanged by it —
the build, lint, doc and publish paths still cover the whole contour, and
`just test-workspace` still runs every member. `just check-product-set` (in
`just ci`) is the gate over the list: every default member on the product's
closure must be in it, and the round's normal graph must add no workspace crate
the build step does not compile. An upstream *default* member that lands on the
closure fails it and the list grows; one that drops off changes nothing, and a
non-default member on the closure is printed as never covered. A sync that
reads this narrowing as a violation to revert is reading it wrong.

An excluded crate is out of the build, not out of the tree: nothing compiles it
and no gate runs its tests, but files inside it are still read. `Cargo.toml`'s
`exclude` comment is the authority on which ones and why; the short form is that
two gates read into `crates/bindings/pyrlx` (`rlx-bindgen`'s `_pyrlx.pyi` and
`bindings_release.py`'s `pyproject.toml`), two more follow links or rows out of
it, and `just torch-import` runs its pure-Python front-end — so deleting the
directory reddens four gates. Its `tests/` keeps one stub that asserts the
exclusion, because a suite that needs the extension cannot run and a missing
one makes `pytest` exit non-zero on an empty collection.

`.github/workflows/pages.yml` is deleted, not narrowed: it builds the two browser
crates for `wasm32`, whose `webgpu` / `webgl` features name `rlx-runtime/webgpu`,
`rlx-runtime/browser` and `rlx-runtime/opengl` — features this fork's runtime does
not carry, so the dependency does not resolve — and `Cargo.toml`'s `exclude`
comment is the authority on why nothing builds those crates at all. A sync takes
the deletion rather than the file.

Integration tests are gated the same way — upstream's wgpu targets are
auto-discovered, which would silently join them to the routine `cargo test`:

```sh
python3 scripts/fork-test-gating.py          # apply
python3 scripts/fork-test-gating.py --check  # gate: `just check-fork-layers`,
                                             # and the pre-commit hook when a manifest is staged
```

Both gates are wired into `just ci` (through `check-fork-layers`) and into
`scripts/git-hooks/pre-commit`, so a sync that forgets a layer fails the routine
loop rather than the next release. `just ci` builds and lints the narrow contour
and tests the product set. `just ci-workspace` *depends on* `ci` and adds the
whole-set counterparts — `build-workspace`, `test-workspace`, `lint-workspace` —
plus the whole-set recipes, so it cannot fall behind the routine gate the way a
hand-kept parallel list does. It runs once, as a sync's own verification.

Two things that whole-set run does not cover by itself. `test-workspace` is
`cargo test --workspace` with the `--exclude`s its recipe names, which builds
each member at its *default* features, so a target behind
`required-features = "backend-tests"` is still skipped — the wgpu integration
suite among them. `test-gpu` is what builds those, which is why
`ci-workspace` names it. `test-workspace` names one feature itself —
`--features mahbot-inference/hand-run` — because that crate's twenty-three hand-run
targets were part of the whole-set run before they were gated (its manifest says
why), and a whole-set run that stopped reaching them would lose coverage without
saying so.

`ci-workspace` has to be green on whatever host a sync happens to run on. A gate
that is red out of the box is not a gate — a sync reads the red as a regression
and chases it — so every recipe it names needs nothing beyond the Rust toolchain
and the contour's own devices, and a row that needs a toolkit or a device this
fork does not ship is not in it. Those live in `ci-rig`, which `ci-workspace`
does not name and a rig runs: `test-vulkan` (an `ash` instance needing a
registered ICD), `test-rocm` (HIP), `leak-check` (`leaks`),
`validate-metal-bindings` (`xcrun metal`), `test-libm` (a crates.io fetch — its
comparison workspace depends on the real `libm`, which the root
`[patch.crates-io]` shadows inside the workspace itself). Everything
`ci-workspace` does name keeps `RLX_REQUIRE_DEVICE=1`: a backend that skips for
want of a device must not report `ok`. Three of upstream's own tests likewise want
MNIST IDX files at `RLX_MNIST_DIR`, so `test-workspace` skips them by name; the
recipe names each and what it needs.

`rlx-mlx-sys` / `rlx-mlx` stay members, but the fork does not ship the MLX
backend — a permanent decision, not a reading of the checkout, and a vendored
submodule happening to be present does not change it. So: the routine loop skips
them (`default-members`), `test-workspace` runs neither, and the Apple rows of
the GPU recipes name `metal` / `coreml` / `gpu` individually rather than `apple`,
which implies `mlx`. The whole-set *build*, *lint* and *doc* recipes still cover
them — the rule is that a member nothing ever compiles rots — and these had: the
merge took upstream's `rlx_mlx_shim.cpp`, which passes a `window_size` argument
that a newer MLX takes, over the vendored MLX v0.32.4 the crate pins, and nothing
compiled it until `ci-workspace` did. The shim now matches the vendored signature.

The binding block is the one exception to that rule. `rlx-bind`, `rlx-bindgen`,
`rlx-capi`, `rlx-ffi`, `rlx-js`, `rlx-micro` and `rlx-model-plugin` stay members
and stay addressable by name — `cargo build -p rlx-capi` resolves — but no
routine or whole-set build, test or lint recipe selects them, and nothing under
`crates/bindings/` is deleted or edited. The fork's product is a Rust library and
its measurement binaries; nothing in either reaches a binding, and compiling the
block was weight on every sync. The coverage this gives up is deliberate and was
green, not a repair: the C ABI's FFI and Swift targets and the `rlx-js` /
`rlx-bind` tests now run in no gate. The routine loop loses the two it had
(`rlx-js`, `rlx-ffi`) through `default-members`; `bindings_excl` in the `Justfile`
is what keeps the block out of the whole-set recipes. That is `--exclude` and
never a pruned `members`: pruning would stop `cargo build -p rlx-capi` resolving.
Two checks still read the block: `check-bindings` builds `rlx-bindgen` (and so
`rlx-bind`) to render the derived files and diff them against the checked-in
ones — the drift guard on generated files, once per sync — and
`check-binding-versions` reads the manifests' version stamps.

## 4. One implementation per job

Two routes for one job is how the backend rots, and it is the defect a merge
produces most readily because both sides appended to the same files. Where both
exist, measure and keep one.

The packed-weight area is where this bites hardest, because several names are
shared across the two designs with *different meanings*, and a mixture compiles
and returns wrong numbers:

- `dequant_gemm_q8_0_kernel` — same name, same bindings, same 32-byte uniform on
  both sides, but the uniform's words mean different things and the activation is
  viewed differently.
- `DequantGemvGgufParams` — same name and size; two words are an output stride
  and a row count on one side and padding on the other.
- `RLX_WGPU_Q8_0_GEMM_DISABLE` — returns to the scratch slab at any row count
  here, to the per-row multiply at eight rows and above upstream.
- `CoopKernel` — the fork replaced the 32-wide Vulkan f16 variant with an
  f16-in-f32-accumulator variant.

Whichever side survives, the other side's call sites are re-pointed deliberately,
and the shader's entry points are pruned to the surviving set. The scheme-coverage
gate parses the shader's branches, so extend it to any new fused entry point
before the merge lands:

```sh
cargo test -p mahbot-rlx-wgpu --features backend-tests --test gguf_kernel_scheme_coverage
```

### What the `a7a6c021` sync settled, and why

Two upstream designs were retired in favour of the fork's. One by measurement, one by
inference from a measurement — the distinction matters, because the next sync will be
tempted to re-litigate both.

- **The workgroup floor, measured.** `gguf_gemm_prefill_rate`'s round-robin pair over
  the cells the boundary runs through is in `gguf_gpu::COOP_MIN_WORKGROUPS`'s doc and
  is not copied here: it is a harness reading, and a second copy drifts. What it
  settled is that the floor belongs at 24 rather than 48 — the one change the
  comparison produced. Above the floor the cooperative tile is the faster of the
  two; below it the row-grouped tile is, and the product's two cells there keep it.
- **Upstream's 64x64 Q8_0 prefill tile, by inference.** Its one advantage is a weight
  pass per 64 rows instead of the fork's per 32 — two passes against three at `m = 96`
  — and it pays for that with half the workgroups at the same width (16 against 24 at
  `n = 1 024`). The sweep above prices workgroup count at these sizes and cannot price
  a pass count, so this is an inference from it rather than a head-to-head: a wider
  tile moves the one cell the floor was set on the wrong way along the curve. A sync
  that wants the tile back owes the pair on `q8_0 enc-down m96 k4096 n1024` itself, not
  another workgroup sweep.
- **Upstream's `attention_coop` entry, measured and retired.** It is the same job
  as this fork's fused one-row-per-workgroup walk in `attention.wgsl` — 64
  threads, one `(batch, head, query row)` per workgroup, the key sequence walked
  serially with an online softmax — so keeping both would be two routes for one
  job. The fused walk is also not the faster of the two where both are
  available; the reading, at the ASR encoder's geometry, is in
  `backend::attention_route::decompose_attention`'s doc next to the
  `RLX_WGPU_NO_ATTN_DECOMPOSE` switch that prices it, and is not copied here. The
  many-row arrangement is kept, and the fused walk stays as the form below
  `ATTENTION_DECOMPOSE_MIN_Q` and for shapes the many-row one refuses.

## 5. The shader compiler's loop guard is off, and the expansion stays

`kernels::kernel_module` builds this crate's shaders through
`create_shader_module_trusted` with `force_loop_bounding: false`; user WGSL
(`wgpu_gpu_custom`) does not come through it and keeps the guard. The opt-out is
an `unsafe` API, so the argument for it is part of the code: every loop in this
crate's WGSL makes guaranteed progress toward its own exit test, audited over
the whole set (the three shapes that are not an obvious counter, and what a
stride may be, are listed in `kernel_module`'s comment). Re-audit it whenever a
kernel gains a loop whose exit test, or the stride that reaches it, is computed
rather than read.

The one place the guard was paid for by hand — `attention_band.wgsl`, whose
loops are expanded so the driver keeps them in registers — keeps that expansion.
The flag does not reach the expanded form's speed, so an expansion is not made
redundant by turning the guard off; the four readings are in that shader's own
header, next to the expansion they price.

## 6. What must survive
Each of these was measured when it landed, so losing one is a regression even
where the tree still compiles. The list is a checklist, not the authority: the
authority is the fork's own diff against its base, enumerated before the first
merge action.

- encode chunking, so chunk n+1's host encode overlaps chunk n's execution
- the row-grouped 8-row packed GEMM and its split-k arm
- the cooperative-matrix packed GEMM, and its 16-row short last row group
- the direct row decode and the four-bit block's fixed-size arrangement in
  `rlx_gguf::q4k_fast` (`RLX_GGUF_ROW_DECODE`, reached by `rlx-cpu`'s `dequant_row` only)
- the vectorised four-bit one-row block dot in `rlx-cpu`'s `gguf_matmul` — the twelve
  scale bytes unpack with lane ops, the minimum correction is two widening
  multiply-accumulates and the eight group dots fold into two accumulators, which is
  2.4x on the block and bit-identical to `rlx_gguf::q4_k_dot_q8_k`. Upstream's arm is the
  same file's older NEON form: a horizontal reduction and a scalar scale multiply per
  group, a scalar unpack of the packed scale and minimum bytes, and a runtime `dotprod`
  probe inside each group's dot. A sync that takes it back reverts this with no compile
  error and no change to any answer
- the many-row and split decode attention routes
- the weighted decode attention body (`attention_decode` in
  `crates/backends/rlx-wgpu/src/kernels/attention.wgsl`) and the key-range split floor
  (`attention_route::ATTENTION_DECODE_SPLIT_MIN_KEYS`, 160 keys, was 256; a number set
  from measurement, stated on `attention_decode` in the shader). The body this fork
  shipped before it stays as `attention_decode_online`: the A/B arm and the escape hatch
  `RLX_WGPU_ATTN_DECODE_ONLINE`, picked per run so one compiled graph runs either. The
  readings are `tests/attention_decode_step_cost.rs` (two arms, paired round by round,
  each row printing the split depth the run takes) and, on the product's own call,
  `mahbot-inference`'s `tests/attention_decode_form.rs` (4-6 % off a recognition row,
  transcripts identical, CPU time flat). `tests/attention_decode_digest.rs` pins the
  weighted body's output bits, and its
  `a_masked_key_contributes_nothing_whatever_its_value` holds the dropped-key path to the
  one-pass body's early-out. A sync that takes the body or the floor back reverts this
  with no compile error and no change to any answer
- the head-major attention route's lane inner loops (`head_major_dots` over eight keys
  behind a per-call transposed K, `head_major_weights` over a block of the output's
  columns) in `rlx-cpu`'s `exec_dispatch.rs`: one accumulator per lane, summed in the
  scalar loop's own order, so both are its bits where a lane per reduced element — the
  rows-first route's `vfmaq`/`vaddvq` shape, over the head width in the dots and over the
  keys in the weights — reassociates that sum and moves transcripts.
  `RLX_CPU_ATTN_HEAD_MAJOR_SCALAR` and the geometry table in
  `tests/attention_head_major_route.rs` hold the two to the same bits, so a sync that
  takes the loops back reverts this with no compile error and no change to any answer
- broadcast-`Expand` elision in front of binary ops
- the mel framing fold
- 1×1 pointwise-GEMM and convolution route thresholds
- fused residual-plus-normalisation reduction
- packed-multiply and buffer-copy batch joins, tail-host deferral, KV row feed and
  deferred mirror delivery — all in the executor's main run loop, where losing
  one produces no compile error
- bounded weight upload at 16 MiB in flight, and the settle that retires a load's last
  piece before the process idles — once per graph, not once per call: `settle_uploads`
  carries the measurement that rejects deferring it over the sound half's four graphs, and
  `write_upload` the one that rejects coalescing the writes
- ladder-rung and sound-window release mid-call
- the lazy f16 arena mirror
- release of host weight duplicates
- the parameter host stash kept only for the cooperative host-activation mirror that
  reads it, with a clone taking its parameters off the device instead
- packed codec tables read as stored
- the buffered GGUF header parse (upstream reads one scalar per `read` syscall)
- the scope-keyed shared weight pool with re-upload skipping, and the range write that claims a
  parameter only once its pieces *cover* the parameter's storage — not when the piece holding
  its last byte lands, an order the upload's file-order walk does not guarantee
- packed parameters declared at their file's own tensor length with no host buffer behind
  them, and the compile checking that declaration against the file: a zero-length
  declaration is refused (the file's bytes would land at offset zero with no bound) and so
  is a length that is not the file's (it appends a second placement of the same tensor to
  the pool and loses the per-rung skip). The carrier is `rlx_flow::PackedBlob`, the type of
  `GgufPackedLinear.w_q` in that near-upstream crate: the parameter's shape is derived
  inside it, so no fork-local channel carries the length, and a sync that touches the
  struct keeps the fork's field type rather than upstream's `Vec<u8>`
- KV-append copy elision
- the ceiling policy as a whole-arena verdict
- the fork-only core surfaces the product calls: the packed gather op in the
  backend's custom lowering, the dequant-guarded memory plan, sample seeds, the
  stream-ceiling probe
- the graphics planner's elementwise in-place rule
  (`MemoryPlanOptions::elementwise_in_place`, the `elementwise_in_place` argument of
  `plan_memory_with_dequant_guard`):
  an elementwise step writes the buffer it reads, so a chain like `conv → bias-add →
  activation` holds one block instead of two. It refuses a broadcast or repeated
  operand, a non-identity view, a boundary tensor and a graph output, and the applied
  plan is the smaller of the rule's and the ordinary one so no graph's arena can rise.
  The processor path does not set the flag. Measured on the recognition encoder's
  compact activation plan: 512 frames 63,176,832 → 39,583,872 B and 768 frames
  94,765,184 → 59,375,744 B; the wake window's 76-frame encoder 9,377,920 →
  5,875,840 B (one window) and 18,755,712 → 11,751,552 B (the pair). The whole
  ladder is in the field's doc. `check_plan` checks that a member's slot *is* its
  root's block (`PlanFindingKind::InPlaceSlotMismatch`): folding members onto their
  root would otherwise hide exactly that mistake. The KV row relocation in `buffer.rs`
  (`place_kv_rows_in_place`) refuses a node that appears in the alias, because moving
  it off its root's block would break the claim. A sync that re-applies upstream's
  `memory.rs` without the rule restores the second block on every recognition and
  wake row with no compile error and no change to any answer
- `GgufFile::src_handle` in `rlx-gguf` — the one `pread` descriptor the loader's
  split reads share with its single-read route
- the mel and decode graph caches
- the sampler's branchless candidate order and its single-pass retained-set assembly
- the sixteen-window grouped encoder pass
- capacity-bucketed body planes and plane seeding
- the tagger's rank-2 `F16` matrices as f16 params — a kernel choice, not a
  host-image or device-side one
- the host keeping a file's half-precision tensors at the file's own width: the build records
  where the bytes are (`emit::take` / `emit::f32_param`) and the compile widens them a piece
  at a time into the parameter (`graphs::Runner::compile`, `crates/mahbot-inference/src/host_width.rs`).
  A sync that re-applies upstream's shape of those two emit functions restores 46 MiB on every
  recognition and wake row and 120 MiB on every synthesis row, with no compile error and no
  change to any answer
- the readahead request `loader::request_readahead` issues (`F_RDADVISE` on macOS,
  `POSIX_FADV_WILLNEED` on Linux, a documented no-op elsewhere):
  it is what keeps a cold upload's file read off the page-fault path, and losing it costs
  roughly three quarters of a second on a cold prefill read and about as much again on its
  upload, with no compile error (`loader.rs`, `tests/cold_read.rs`)
- the upload's read is that same request made in groups, in file order (`readahead::read_extents`,
  `Model::prefetch`, `Model::with_mapped_ready`): the plan is sorted by file offset, the copies
  walk forward, and one group of extents — never across a stretch the upload does not read — is
  asked for one group ahead of the copies it feeds. Asking before the compile, asking for the whole
  file up front, or asking per window over the old stack order are all worse than this and each is
  a measured comparison, not a preference; `readahead`'s module doc owns the mechanism and the
  figures, and the docs of its `GROUP_BYTES` and `SLACK_BYTES` own the sizes and the run counts.
  `tests/cold_read.rs` prices all three orders in one process. A platform whose advice cannot cover
  a group keeps the route it had — the reversed walk, each window asking for itself
  (`loader::covers_a_group`)
- the Windows adapter request as two sequential attempts, DX12 first and Vulkan only when the first
  yields no usable device (`device::fallback_backends` owns why sequential rather than a mask;
  `device::tests` pins the order and the short-circuit). Unlike the rest of this list it is coverage
  rather than a measured win — the stand's machine runs neither API. The calibration cache key
  carries the backend (`device::adapter_label`), so two APIs on one machine cannot swap numbers

## 7. Memory is not a currency for buying speed

Footprint has gone down across this fork's whole history. A sync that ends
faster by holding more in memory buys that time at the price below, and a
footprint that buys nothing comes out. Upstream's compiled-graph caches retain
graphs without releasing them, which is directly opposed to what this fork does
mid-call; that collision is resolved in favour of releasing.

What the columns mean when a sync is judged, so the argument is about the right
numbers:

- **Resting GPU is the model.** It is the arena, the shared weight pool and the
  staging buffers, and it is the column the price below is paid on: equal or
  lower on every row, unless the change buys that row's time and states the
  figure.
- **Resting system is the code.** It is the process's footprint minus the
  graphics-tagged pages: the binary, the compiled schedules, the per-step
  uniforms and bind groups, the pipeline objects, and whatever host-side weight
  copies the caches hold. A few MiB of drift here is the price of more kernels
  and more per-graph bookkeeping, and it is acceptable *because it is that* — say
  so, with the evidence. If instead it is a cache entry, an arena or a graph
  outliving its call, it comes out however small it is — unless it is what the
  row's price is paid on, and then it is stated and priced like any other.
- **Total peak is the measured lifetime maximum.** `peak system` and `peak GPU`
  are the same reading split at different instants, so their sum is that
  maximum, but neither column alone is a peak of anything. Compare it against the
  baseline's *highest across its takes*, never against one take: this column moves
  by more between two takes of one unchanged binary than a sync is likely to move
  it.

### The price of added memory

Resting memory is not free, and it is not forbidden: a route may raise a row's resting or peak
footprint when it buys a measured reduction in that row's time, at a price of **0.03–0.05 MiB
of added footprint per millisecond of row removed**. Above 0.05 the route is refused with the
figure it would have paid; below 0.03 it is cheaper than the band assumed and is reported as
such. Two things survive from before: a footprint that buys nothing still comes out, and a graph
no call's price is paid on is still not carried. What every route under this rule owes is both
numbers — the MiB and the milliseconds — stated where it lands.

The first change to spend under this rule is the decode's **lanes**
([batched-decode.md](batched-decode.md)): six independent key/value planes and the lane graph's
own arena, held for the process because a lane batch is a property of the pair's body rather
than of one call, so the price is paid once and every later row reads on it. Its figure is
0.035 MiB/ms of added **peak** footprint — 225.3 MiB of planes and arena for the 6.47 s of
decode the route is predicted to remove — inside the band, because the shorter pieces left more
of the row in the decode while the smaller capacity cut the planes; the peak is the column that
carries the batch, since the resting reading rises under the planes themselves. The note carries
the reading, the row that forms no batch and therefore pays nothing, and what gives the lanes back.

## 8. Records are files, and the comparison is paired takes

`STAND.md`, `STAND-CPU.md`, `TRANSCRIPTION-CORPUS.md` and `WAKE-WORD-BENCH.md` at
the repo root are the only place *record* figures live — no ticket log, no
separate note. Each is rewritten whole by the one run that can produce it, so
history in version control *is* the record of every take.

A reading that justifies a code decision has one home too, and it is not here:
the doc comment of the thing it justifies (`COOP_MIN_WORKGROUPS`,
`attention_route::decompose_attention`, `attention_band.wgsl`'s header,
`kernel_module`'s SAFETY note). This file names the decision and points there,
because a second copy of a number drifts and a number with no home is the note
this section exists to forbid.

Comparing a sync against the previous take:

- **Repeated paired takes, alternating the baseline and merged binaries in one
  session.** The per-round spread on this machine is large; one run compared with
  one run proves nothing. Keep the baseline binary aside — the merge rebuilds it.
- **Median of the rounds** is the statistic; the tree already carries that idiom
  in its rate harnesses (`time_rounds`, `time_round_robin`, `median`, win counts).
- **Warm times and resting footprints discriminate.** The peak columns do not, per
  take: each is a maximum sampled about once a millisecond, and they move by double
  digits between takes that agree to half a percent on warm time. §7 says which of
  them is the one to compare and against what — the total peak, against the
  baseline's highest across its takes.
- **Cold time is watched, not gated.** A merge that changes compilation order can
  move it without saying anything about steady-state speed. If it moves
  materially, say so.
- "Strictly faster" means the product as a whole — recognition and synthesis as a
  set — with no row worse than the baseline outside that spread. It does not mean
  every row improves by a particular margin.

`MAHBOT_MEASUREMENTS=<dir>` redirects a whole record to another directory, which
is how a take can be checked without editing the tree; a subset run
(`mahbot-inference 0 3`) prints its rows and writes nothing.

`MAHBOT_PHASE_SPLIT=1` prints one recognition call's phase split — tagger with the
overlapped mask, the plan, encoder front, prompt prefill and decode — on stderr. No
record carries it: the seven-row stand measures whole calls.

`MAHBOT_TAIL_GROUP=<n>` caps the chunks one grouped encoder-tail pass carries, and
`1` restores the per-chunk arrangement, so the two arms can be compared on one
tree. A run with it set writes no record — a take on the arm is not the shipped
arrangement's numbers — and a value above the ceiling or outside the whole numbers
is refused by name before any work. The wake bench is not screened by it: its sweep
groups by `GROUP`, which the variable does not touch. The size and the readings
behind it live in `crates/mahbot-inference/src/listen.rs`'s `TAIL_GROUP`.

`MAHBOT_HOST_F16=0` puts back the f32 image of the tensors a file stores at half
width, instead of widening them out of the file's own bytes as the compile writes
the device, so the two arms can be compared on one tree. A run with it set writes
no record — the wake bench's too, whose peak-resident column this arm moves — and a
value that is not a boolean is refused by name before any work. The route, the piece
it widens at and the figures behind it live in
`crates/mahbot-inference/src/host_width.rs`.

`MAHBOT_LANES=0` puts the one-row decode back in place of the decode's lanes, so the
two arms can be compared on one tree. A run with it set writes no record — a take on
the arm is not the shipped arrangement's numbers — and a value that is neither `0`
nor `1` is refused by name before any work. The lane count, the price a row pays for
a batch and the readings behind both live in `crates/mahbot-inference/src/lanes.rs`.

`MAHBOT_LANGUAGE=0` reads every piece of a recording on its own language verdict, in
place of deciding the recording's language once and holding it over the pieces that
named another, so the two arms can be compared on one tree. A run with it set writes
no record — a take on the arm is not the shipped arrangement's numbers — and a value
that is not a boolean is refused by name before any work. The rule, the vote it is
decided by and the readings behind both live in
`crates/mahbot-inference/src/transcribe.rs`.

`MAHBOT_DEVICE=<gpu|cpu|auto>` names the device a run compiles for, read before any
device is probed: `gpu` and `cpu` force the choice, `auto` (or unset) lets the product
ask for the graphics device first and continue on the processor where it does not come
up. A forced choice is honoured exactly — a forced `cpu` run never creates the graphics
device, a forced `gpu` run on a host without one fails by name at the first compile — and
a value that is none of the three is refused by name before any work. A take writes the
record of the device it ran on, and only that record: a graphics take writes the graphics
record, a processor take the stand's processor record (`STAND-CPU.md`), and the corpus and
wake-word bench have no processor record, so a processor take of either writes nothing — the
screen states it. A forced take is not the shipped arrangement's, so its `device` line names
the switch that produced it; the `command` line does too wherever the record's command is
device-dependent, which is the stand's, while the corpus and wake-word bench recipes are
fixed.

The decision, the fallback and the one line that says which device ran live in
`crates/mahbot-inference/src/device.rs`.

## 9. Re-pin, do not widen

Numerical results move, because upstream changes arithmetic and a sync changes
routes. Where a pinned witness in `crates/mahbot-inference/src/reference.rs`
moves, it is re-pinned deliberately with the reason recorded in that file — never
by widening a tolerance until it passes. The product's own behaviour is the gate,
not an op-level tolerance: transcripts must still be right, the synthesis round
trip must still be intelligible, and the wake path must not get worse.

## 10. The sequence

1. Commit the records and any in-flight work. Keep the baseline binary.
2. `git fetch upstream --tags`; pin the target commit in the ticket, not the tag.
3. Merge in a scratch clone, never in the working tree, and export the result as
   one patch: `git diff --binary HEAD` minus vendored submodules.
4. Resolve by port direction (§1) — the trivial files first (lockfiles, generated
   docs, submodule pointers), then the per-area groups.
5. Re-apply the rename layer and the test gating (§2, §3).
6. Regenerate what is generated and gate it: `docs/rlx-env-vars.md`,
   `docs/op-coverage.md`, license headers, the WGSL uniform-control-flow gate.
7. Run the whole set once — `just ci-workspace`, or `just ci-rig` on a rig (§3) —
   and the product checks the stand never runs: `just test-product-checks`, which
   is the only thing that reaches those `#[ignore]`d tests. It is not part of
   either gate: read what it says rather than expecting it green.
8. Re-take the records whole at one digest (§8), and compare (§8).

## License

MIT OR Apache-2.0.
