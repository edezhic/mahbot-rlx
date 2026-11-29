# Batched multi-row decode: the reading, and the lanes that ship

A long recognition call cuts its recording into independent pieces and decodes them one
after another — about fifty pieces, about 1 300 decode steps on the pinned recording, each
streaming the body's ~1.1 GB of packed weights
([`decode_token_rate.rs`](../crates/mahbot-inference/tests/decode_token_rate.rs) pins the
geometry and that figure). The pieces are independent, so several can decode in one pass
sharing one weight read.

The first attempt at this judged the route against a bar — a pass of `n` lanes at most half a
one-row pass per token, so at four lanes a pass at most 2× a one-row pass — and missed on
that and on memory, so nothing shipped; its reading is below, because it is the reading the
shipped route is priced on. What ships is **lanes**: six pieces stepping together, each with
its own key/value plane and its own key-padding row, so one weight read serves every lane
while no lane's answer depends on another's history
([`lanes.rs`](../crates/mahbot-inference/src/lanes.rs),
[`graphs::body_lanes_chain_planes`](../crates/mahbot-inference/src/graphs.rs)).

## The reading

One process on an M3 Pro 18 GiB, release, at capacity 181 — the top rung's 111-row prompt
plus a 7 s piece's 70-token budget. The product's rung path compiles its decode graph at 192
instead: the same 111-row prompt plus the 76 tokens a 7.5 s piece (the cut's 7 s plus its
0.5 s search window) may generate, 187 rounded up to the next multiple of eight
([`listen.rs`](../crates/mahbot-inference/src/listen.rs)'s `RUNG_CAPACITY`). Every lane
ratio below is at planes ~6% smaller than the product's, and the attempt's memory column is
at that same capacity, so a reader re-deriving either from 192 will not match; the margin to
the bound at the four-lane operating point is wide enough that a flip is implausible. Each
arm is one graph, warmed, then the median of nine passes; the arms ran in one process, one
after another (1, 4, 6, 8), not round-robin. The 6- and 8-lane arms are past the attempt's
per-lane plane budget; they show only how the pass scales. The one-row arm is the shipped
decode body, so the denominator is not a second route. The first-touch ordering bias
[`gguf_gemm_grouped_weight_reuse.rs`](../crates/backends/rlx-wgpu/tests/gguf_gemm_grouped_weight_reuse.rs)
records — a byte-identical control drifting, later arms reading fast — is therefore not
excluded, and it would flatter the grouped arms, which run after the one-row denominator;
the verdict does not rest on it.

| lanes | one pass | per token |
|---|---|---|
| 1 | 12.5–13.1 ms | 1.00× |
| 4 | 37.7–38.7 ms = 2.95–3.01× | 0.74–0.75× |
| 6 | 40.2–43.4 ms = 3.2–3.3× | 0.54–0.55× |
| 8 | 45.0–46.4 ms = 3.5–3.6× | 0.44–0.45× |

Every figure with a home is named where it appears: the decode geometry and the 1 100 961 792
bytes per token in `decode_token_rate.rs`, the grouped multiply's 1.72–1.82× band in
`gguf_gemm_grouped_weight_reuse.rs`, `GROUPED_ROWS` and `ceil(m / 8)` in `gguf_gpu.rs`, the
product's 192-row capacity in `listen.rs`, the record's take in `STAND.md`, the 68 regions in the
stand's console detail line and the 1 287-token decode count in its `MAHBOT_PHASE_SPLIT`
`phases:` line — takes, not stored records.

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
stated on. Eight would add 337.6 MiB of planes, and whether it clears the ceiling depends on
which denominator is used (0.042–0.048); the step from six to eight alone prices at 0.056, above
the ceiling, so it is not built.

**The gate is the price, per row.** A batch's footprint is `lanes::planes_mib` — 253.2 MiB for
six lanes at the recognition capacity — plus the lane graph's own arena, booked at 23 MiB: the
paired arms' resting graphics rose 261 MiB where the planes at their smaller capacity are 239,
and the record's long-row peak rose 266 where the planes are 253, so the larger residual is
booked and the price errs high. It is bought with the row time it removes, at 0.03–0.05 MiB per
millisecond. The pinned recording's pieces cover about 301 s of its 318; one row's decode over
that is 13.5 s, and a six-lane pass removes 42.8 % of it — 5.8 s — so the batch prices at
**0.048 MiB/ms** and forms. The 30 s row cuts into six pieces, removes 0.52 s, and prices at
0.53 MiB/ms: it forms no batch and reads exactly as it did, with no graph, no planes and no host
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
`[layers, written, hkv]` f32 per hand-off — up to 21 MiB each way — that the process keeps after
freeing it, and one layer at a time is a couple of MiB.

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

Paired takes of one unchanged binary, one process per arm, `MAHBOT_PHASE_SPLIT=1`, on the
pinned 318 s recording:

| | without lanes | with lanes |
|---|---|---|
| decode, warm | 14.21 s over 1 287 tokens | 8.11 s |
| row, warm | 24.89 s | 18.59 s |
| row, cold | 26.23 s | 20.52 s |

**6.10 s off the decode and 6.30 s off the warm row**, 0.571 of a one-row pass per token — the
shipped route's own ratio, where the cost arm above is 3.3 one-row passes at six lanes, so the
shipped route is slightly worse than the arm it was priced on and the gate uses its figure. The
row's answer is unchanged in every take: the same `34cc9d83…` digest, 68 regions, 51 of them
read.

The footprint those seconds cost, from `STAND.md`'s two takes of the same row:

| | one-row decode | lanes |
|---|---|---|
| resting system | 176.7 MiB | 231.7 MiB |
| resting GPU | 1.66 GiB | 1.91 GiB |
| peak system | 210.8 MiB | 233.8 MiB |
| peak GPU | 1.90 GiB | 2.16 GiB |

Resting rises by 311 MiB and peak by 289 in the record's takes, and its long row goes from
25.45 s warm to 18.85 s and from 40.22 s cold to 19.51 s. The device side of that rise is the
route itself — 253 MiB of key/value planes and 23 MiB of the lane graph's own arena, the 276 MiB
`lanes::price` books — and both graphics columns show it: resting 1.66 GiB → 1.91 GiB is
+256 MiB, which is the six planes, and peak 1.90 GiB → 2.16 GiB is +266, which is the planes and
the arena. The host side is +55 MiB of resting and +23 of peak — a rung's gathered projections
and the batch's logits readback, which the price's arithmetic does not book.

**The price is stated on the decode the route removes, not on the whole row.** A paired take
that also carried the footprint columns removed 5.92 s of decode for 288 MiB of added resting
and 286 of peak: **0.0487 and 0.0483 MiB/ms**. It is a different round of the same row from the
record's takes above — the resting column reads 311 MiB there and 288 here — and it is the round
quoted because it removed the less decode; the speed table's 6.10 s would price 288 MiB at 0.047.
Both are inside the 0.05 ceiling and neither by much: the margin is 2–3 %, and the route's own
device cost alone is 0.047 at that denominator. That thinness is the honest figure.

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
spends beyond the multiply. The product's own arm answers it: 0.571 per token at six lanes is
3.43 one-row passes a pass, against the multiply's own ~1.8× band — the rest is the six
attention chains and the feeds, which is why six lanes and not four is the count that pays.

## License

MIT OR Apache-2.0.
