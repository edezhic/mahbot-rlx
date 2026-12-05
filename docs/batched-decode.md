# Batched multi-row decode: the reading, and the lanes that ship

A long recognition call cuts its recording into independent pieces and decodes them one
after another — 69 pieces, about 1 400 decode steps on the pinned recording,
each streaming the body's ~1.1 GB of packed weights
([`decode_token_rate.rs`](../crates/mahbot-inference/tests/decode_token_rate.rs) pins the
geometry and that figure). The pieces are independent, so several can decode in one pass
sharing one weight read.

The first attempt at this judged the route against a bar — a pass of `n` lanes at most half a
one-row pass per token, so at four lanes a pass at most 2× a one-row pass — and missed on
that and on memory, so nothing shipped. Its reading is the first table below: it is the cost
side of the price — what a pass costs against a one-row pass — and the shipped route's own
ratio is re-measured at the end of this note. What ships is **lanes**: six pieces stepping
together, each with its own key/value plane and its own key-padding row, so one weight read
serves every lane while no lane's answer depends on another's history
([`lanes.rs`](../crates/mahbot-inference/src/lanes.rs),
[`graphs::body_lanes_chain_planes`](../crates/mahbot-inference/src/graphs.rs)).

## The reading

One process on an M3 Pro 18 GiB, release, at capacity 181 — a 111-row prompt plus a 70-token
budget, the geometry the attempt priced. The product's rung path compiles its decode graph at 160
instead ([`listen.rs`](../crates/mahbot-inference/src/listen.rs)'s `RUNG_CAPACITY`): the longest
piece a 5 s aim can leave, 6.02 s — the aim plus two half-second allowances, the bound
`Cut::longest_piece_samples` is derived from and not the 1.5 s a cut may search for a pause — at its
640-frame rung's 95-row prompt, plus that piece's 61-token budget and the three ids a declared
language adds, 159 rounded up to the next multiple of eight. Every lane ratio
below is at planes 13 % larger than the product's, so each pass here reads more attention than
the same route would at 160. Each arm is one graph, warmed, then the median of nine passes; the
arms ran in one process, one after another (1, 4, 6, 8), not round-robin. The 6- and 8-lane arms
are past the attempt's per-lane plane budget; they show only how the pass scales. The one-row
arm is the shipped decode body, so the denominator is not a second route. The first-touch
ordering bias is not excluded, because a byte-identical control drifting is what the note in
[`gguf_gemm_grouped_weight_reuse.rs`](../crates/backends/rlx-wgpu/tests/gguf_gemm_grouped_weight_reuse.rs)
records, and it would flatter the grouped arms, which run after the one-row denominator; the
verdict does not rest on it.

| lanes | one pass | per token |
|---|---|---|
| 1 | 12.5–13.1 ms | 1.00× |
| 4 | 37.7–38.7 ms = 2.95–3.01× | 0.74–0.75× |
| 6 | 40.2–43.4 ms = 3.2–3.3× | 0.54–0.55× |
| 8 | 45.0–46.4 ms = 3.5–3.6× | 0.44–0.45× |

Every figure with a home is named where it appears: the decode geometry and the 1 100 961 792
bytes per token in `decode_token_rate.rs`, the grouped multiply's 1.72–1.82× band in
`gguf_gemm_grouped_weight_reuse.rs`, `GROUPED_ROWS` and `ceil(m / 8)` in `gguf_gpu.rs`, the
product's 160-row capacity in `listen.rs`, the record's take in `STAND.md`, and the token counts
and rung census in the `phases:` lines of the take below — a take, not a stored record.

## What ships

**Six lanes, one graph.** A lane batch is the product's own decode body with the plane cache
per lane instead of per call: each layer's cache is `[lanes, capacity + 1, hkv]`, the step's
row lands in every lane's own spare row at `capacity` by one in-graph `KvAppend` per layer,
the ragged row feed then moves lane `j`'s row to lane `j`'s own cursor, and the mask is
`[lanes, capacity + 1]` — one key-padding row per lane, so a lane attends to its own written
prefix and nothing of its neighbours'. The append is one row copy per lane: the
`KvAppend` alias rule already refused a batch>1 append, and a prefix that is the whole cache
along the axis is the one shape where aliasing is exact, so
[`kv_append_alias_is_contiguous`](../crates/core/rlx-fusion/src/lower_kv_append.rs) admits it
and every backend's lowering emits one copy per outer row. Six lanes is the count the price was
stated on; [`lanes::LANES`](../crates/mahbot-inference/src/lanes.rs) states what eight would cost
and why a different lane count is a re-measurement rather than a knob.

**The gate is the price, per row.** A batch's footprint is `lanes::planes_mib` — 211.3 MiB for
six lanes at the shipped capacity — plus the lane graph's own arena, booked at 14 MiB: the arms'
peak graphics rose 224.5 MiB where the planes are 211.3, and the peak is the column that carries
the batch (the resting column rises 100 MiB, under the planes themselves). It is bought with
the row time it removes, at 0.03–0.05 MiB per millisecond. The pinned recording's pieces cover
about 301 s of its 318; one row's decode over that is 14.93 s, and a six-lane pass removes
6.47 s of it, so the batch prices at **0.035 MiB/ms**, inside the band, and forms. The 30 s
row's pieces cover 27.3 s of its audio, so the model removes 0.59 s and the batch prices at
0.38 MiB/ms: it forms no batch and reads exactly as it did, with no graph, no planes and no host
buffer built. `MAHBOT_LANES=0` is the A/B arm and screens the take. A lane route that will not
build or feed on an adapter falls back to the one-row decode for the rest of the call, so the
route is never the reason a row fails; a build that was refused is remembered for that pair, so
no later row pays that compile again — unless the machine was short of memory when it failed, in
which case it is not remembered. `release_process_memory` drops the refusal with the graph, so
the call after it tries the route again.

**The tail is handed over, not paid for.** A lane whose piece ends gives its slot to the next
one, so a batch keeps its lanes busy while pieces are left. When the queue empties and fewer
than `lanes::MIN_LANES` lanes are still reading, a pass costs more than those pieces read one at
a time, so the rest are handed to the one-row decode with their caches intact and their reading
continues where it stopped — which is what keeps an unbalanced batch from costing a piece more
than reading it alone. The rows move out of a lane's plane into the one-row graph a layer at a
time, under the walk lock: the whole cache at once would be a host block of
`[layers, written, hkv]` f32 per hand-off — up to 17.5 MiB each way at the shipped capacity —
that the process keeps after freeing it, and one layer at a time is a couple of MiB.

**Resting, not per call.** A lane batch is a property of the pair's body rather than of one
call, so the graph and its planes are built by the first row whose price pays for them and held
by the pair (`listen::shared_lanes`, the shape the pair's decode graph already has), and
`release_process_memory` gives them back. On this platform that is the honest column: freeing
does not return the pages (the note on `release_process_memory` says so), so a per-call rebuild
measures the same footprint and pays the compile twice.

**The processor reads none.** A lane batch is the graphics device's route, so a processor run
forms no batch and builds no lane graph, and `STAND-CPU.md` does not move. The device is asked
where the decision is taken — after the rung's own graphs have compiled — so an automatic run
that fell back to the processor cannot have built one.

## The measured row

Two takes of one binary, one process per arm, `MAHBOT_PHASE_SPLIT=1`, on the pinned 318 s
recording at the shipped cut — the take [`lanes.rs`](../crates/mahbot-inference/src/lanes.rs)'s
`PASS_RATIO` and `DECODE_MS_PER_AUDIO_S` are derived from:

| | without lanes | with lanes |
|---|---|---|
| decode, warm | 15.77 s over 1 381 tokens | 8.99 s |
| row, cold | 28.18 s | 21.48 s |
| row, warm | 27.53 s | 20.95 s |

**6.78 s off the decode and 6.58 s off the warm row**, 0.570 of a one-row pass per token — 3.42
one-row passes a pass, rounded down to the 3.4 the gate uses, where the cost arm above is
3.2–3.3 at six lanes: the shipped route is slightly worse than the arm it was priced on. The
row's answer was unchanged in both takes: the same digest, 86 regions.

The footprint those seconds cost, from the same take:

| | one-row decode | lanes |
|---|---|---|
| resting system | 179.6 MiB | 198.2 MiB |
| resting GPU | 1.75 GiB | 1.85 GiB |
| peak system | 182.4 MiB | 200.3 MiB |
| peak GPU | 1.84 GiB | 2.06 GiB |

Resting rises by 18.6 MiB of host and 100 of graphics, and peak by 17.9 of host and 224.5 of
graphics; the device side is the route itself, against the 225.3 MiB `lanes::price` books, and
the host side is a rung's gathered projections and the batch's logits readback, which the
price's arithmetic does not book.

**The price is stated on the decode the route removes, not on the whole row, and on the peak
footprint** — the column that carries the batch, and the one whose rise matches the planes. The
resting column rises under the planes themselves, so it cannot be what the batch is charged for.
225.3 MiB of planes and arena against the 6.47 s the model predicts for the pinned recording's
~301 s of covered speech is **0.035 MiB/ms**; the take removed 6.78 s, so the model errs high,
which is the way a gate should err.

[`tests/lane_decode.rs`](../crates/mahbot-inference/tests/lane_decode.rs) holds both halves of
the claim: the six-lane graph against the shipped one-row body's logits, per lane and per step,
with the lanes at staggered prompt lengths, step counts and token streams; and this recording
read through the product call twice with the lanes and once without, region for region — the
second lane call is the one that shows the graph and its planes are the pair's, since it reuses
them and every lane's slot, cursor and padding row has to have been reset by the call before it.
Each lane arm must have formed a batch, or both would be the one-row route and compare equal for
the wrong reason.

## What the first attempt got wrong

**The bar, not the route.** 2.95–3.01× a one-row pass at four lanes is 0.74–0.75 per token
against a 2× bar the row-grouped tile cannot meet at four lanes: `GROUPED_ROWS` is the row
tile one workgroup covers and `grouped_base_geometry` dispatches `ceil(m / 8)` of them
([`gguf_gpu.rs`](../crates/backends/rlx-wgpu/src/gguf_gpu.rs)), so four rows are one row
group's work and the tile computes eight rows whatever `m` is. At six lanes the same reading
is 0.54–0.55 per token, which is the operating point the lanes take.

**The host side, which was unexplained.** The attempt's peak system rose 368–371 MiB and
nobody could say what it was. Most of it is the per-lane prefill seed: a piece's seed is
`[layers, prompt_rows, hkv]` f32, ~24 MiB, and holding one per lane to start a batch is 145
MiB of host memory that nothing in the row needs. The lanes seed one lane at a time — the
seed is written into that lane's plane and dropped before the next piece is prefilled — and the
hand-off's own rows are moved a layer at a time for the same reason. What is left is the
batch's own transients, and the record's columns carry them.

**The residual between the multiply and the pass.** The attempt could not explain what a pass
spends beyond the multiply. The re-measurement at the shipped aim answers it: 0.570 of a one-row
pass per token at six lanes is 3.42 passes a pass, the attempt's own arm reads 3.2–3.3× (its
planes 13 % larger), and the multiply's band is ~1.8× — so the rest is the six attention
chains and the feeds, which is why six lanes and not four is the count that pays.

## License

MIT OR Apache-2.0.
