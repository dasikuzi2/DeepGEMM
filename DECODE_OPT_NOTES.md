# SM103 Mega MoE decode optimizations (reference branch)

This branch is for review and discussion, not for merging as is. It carries the decode-side changes exactly as
they were measured, on top of `9ee2c69` (an earlier head of `chunan/mega-moe-fast-dispatch`). The prefill-side
change is separate: sgl-project/DeepGEMM#223.

- Diff: 4 source files, +664 / -64, plus `sgl_deep_gemm/tests/test_mega_moe_decode_opt.py`.
- Measured on: 8x SM103, EP8, FP8xFP4, hidden 5120, intermediate 2304, 384 and 416 experts, top-6,
  1 shared expert, 16384 max tokens per rank, one kernel launch per step, cold L2.
- Result: 1.14x over `9ee2c69` on a weighted set of decode loads (1.139 and 1.145 on two nodes), output bitwise
  equal on every case.

File shorthand: **K** = `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh`,
**S** = `deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh`,
**H** = `csrc/jit_kernels/heuristics/mega_moe.hpp`. The JIT instantiation only passes one more template argument.

## Changes

Each change has its own bit in `DG_MEGA_MOE_OPT` (names in S:84-98, all on by default), except change 6, which is
`DG_MEGA_MOE_BM128_SIMT`. "Value" is the slowdown when only that change is switched off in the final version
(106 cases; below about 0.4% is noise). The changes depend on each other, so the values do not add up.

| # | Change | Bits | Tokens / rank | Value | Risk |
|---|---|---|---|---|---|
| 1 | Publish the expert counts before the CTA-pair sync | `EarlyDispatch`, `LargeEarlyDispatch` | 1-768 | 1-7: 9.0%; 8-256: 4-7%; above 257: 1-2% | high: cross-rank timing |
| 2 | Source index inlined in a count of one; one polling warp per CTA; balanced pull | `InlineSingletons`, `PollOncePerCTA`, `BalancedPull` | mostly 1-20 | 1.0% / 1.4% / -0.4% (1-7 tokens) | medium: cross-rank format |
| 3 | Sentinel combine next to a shared expert, up to 256 tokens | `SentinelCombine`, `MultiBankSentinel` | 1-256 | 1-7: 13.3%; 8-48: 7-8%; 49-256: about 4% | high: cross-rank protocol, reuses idle buffer space |
| 4 | Senders push the activations | `SentinelPush`, `Push48` | 1-48 | 1-7: 2.1%; 8-20: 1.0%; 21-48: 1.8% | high: cross-rank protocol, reuses the index buffer |
| 5 | Shared-expert L2 tasks after the routed ones | `SharedL2LastBM16`, `SharedL2LastBM64` | 1-96 | 1-7: 2.4%; 8-48: 1.5-1.8% | low: local task order |
| 6 | 128-row tiles with the SIMT pull; separate activation and weight rings | `DG_MEGA_MOE_BM128_SIMT` | 192 and above | 257-384: 8.3%; above 385: 2.6% | medium: MMA main loop |
| 7 | Interleave the blocks of hot experts | `SpreadHotBlocks` | 64-128-row tiles | above 257: about 1% | medium: claim order |
| 8 | Four top-k rows in flight per ordinary combine warp | `DeepCombine` | above 257 | about 0.3% | low |

With every bit off (`DG_MEGA_MOE_OPT=0`) the kernel is still 1.9% faster than `9ee2c69` on average, from change 6.

## Where to look

1. **Early count publish.** The tail SMs count and publish before the pair sync; the host adds a mode for 257-768
   tokens. K:860 (publish), K:1270 (skip of the old flow), H:677-688 (mode). Counts go out before indices, and a
   receiver polls on an empty index; counts are 13 bits wide, with a static assert in K.
2. **Count and pull details.** A count of one carries the source index in its high bits, saving one cross-rank
   round trip (K:911-940 send, K:1612-1690 receive). One warp per CTA polls the counts (K:1480). An expert with
   more rows than pull groups is spread over all groups (K:1614). `single_slot` must drop bit 62 first, which
   change 4 uses.
3. **Sentinel combine.** Written values are encoded as non-zero; the combiner polls row by row and clears what it
   read. Upstream enables this only without shared experts; here it also runs next to a shared expert and up to
   256 tokens. The sentinel data lives in the idle tail of the four ring signal arrays, with no new
   allocation; above 256 tokens it does not fit. K:388-470 (conditions and addresses), K:3920-3965 (polling combine), K:2084 (final sync),
   S:107-141 (capacity). Ranks may pick different tiles, so the enable condition only uses quantities that are
   equal on every rank.
4. **Sender push.** The sender writes the activation bytes, scale factors and weights to the peer in 128-bit
   groups; the top bit of every 32-bit word marks arrival and the original top bits travel in the fourth word.
   K:534-577 (conditions, encode/decode), K:943 (send), K:1797-1875 (receive), K:2069-2083 and K:2218 (cleanup).
   The push area borrows the last 1920 words of the index buffer, which is split by parity, so one round's cleanup
   cannot erase the next round's data. Limits: hidden 5120 only, at least 10112 max tokens per rank and enough
   SMs; otherwise it stays off.
5. **Shared L2 last.** On small tiles, claiming it early blocks the routed tasks behind it. S:884-888.
6. **128-row tiles and split rings.** From 192 tokens per rank (EP8, 384 experts, top-6), 64-row tiles become
   128-row tiles with the SIMT pull and 16/8 store tiles. Activations come from L2 and keep 8 stages; weights come
   from HBM and get 9 stages from the space saved. H:113-119, H:209-211, H:401-404, H:534-545; K:288-293,
   K:1102-1113 (rings), K:2250-2360 (loads), K:2848-2955 (main loop). The two rings initialize, wait and release
   their barriers separately, and fall back to the single ring when not split.
7. **Spread hot blocks.** An expert with three or more blocks has its later blocks spaced between other blocks, so
   HBM reads overlap with compute. S:341-350, S:539-552, S:628-665. The claim order changes, the pool position
   does not; it switches itself off when the ring would wrap. It slowed 1024-16384-token prefill by 1.6% on average,
   so it is limited to 64-128-row tiles.
8. **Deeper combine.** K:3846-3851, K:4209-4232, H:473.

Suggested order: S:82-141 (bits and limits), all of H (which load takes which path), then changes 3 and 4 in K
(cross-rank protocol, highest risk), then 1 and 2, then 6 and 7, then 5 and 8.

## Results

Speedup over `9ee2c69` by tokens per rank (1303 cases: replayed production routing and synthetic loads):

| tokens / rank | 1-8 | 9-21 | 22-48 | 49-96 | 97-128 | 129-192 | 193-256 | 257-384 | 385-512 | 513-768 |
|---|---|---|---|---|---|---|---|---|---|---|
| speedup | 1.21x | 1.11x | 1.09x | 1.08x | 1.08x | 1.10x | 1.08x | 1.15x | 1.11x | 1.09x |

| Set | Cases | Speedup | Output differs | Slower |
|---|---|---|---|---|
| Weighted decode set | 588 | 1.14x | 0 | 1 |
| Extra synthetic loads | 140 | 1.11x | 0 | 0 |
| 492 tokens per rank | 153 | 1.10x | 0 | 0 |
| Prefill, 1024-16384 tokens per rank | 27 | 1.00x | 0 | 0 |
| Mixed small and large batches | 13 | 1.04x | 0 | 0 |
| Masked selections (expert index -1) | 54 | 1.07x | 0 | 1 |

"Slower" means more than 2% and 2 us, confirmed on rerun. The two cases: 384 tokens with every selection on the
source rank, 175.7 -> 181.8 us; 300 tokens with all but one selection masked, 169.6 -> 172.2 us.

Known loss outside decode: with changes 6 and 7 on, forced 64- and 128-row tiles with many multi-block experts are
4-8% slower (prefill-size loads that would normally take larger tiles).

## Observation on the current branch head

The same case set on `c8b0eaf` against `9ee2c69`, our configuration: 0.999x overall, about 1.5% slower at 24-64
tokens per rank (worst cases above 10%), where the tile drops from 64 to 32 or 16 rows; output bitwise equal. The
new sentinel decode path requires no shared experts, so it does not engage with one shared expert.

## Test

`sgl_deep_gemm/tests/test_mega_moe_decode_opt.py`: 1-512 tokens per rank, equal and mixed loads (idle ranks,
1 next to 64 or 300), uniform / masked / local-only / single-hot-set routing, with a shared expert. The reference
is the same kernel with every optimization off. The arms alternate on one symmetric buffer with fresh inputs per
step, and `y` and the expert receive counts must be bitwise equal. `--ablate` also clears each bit in turn.
Passes on 8x SM103 with 2, 4 and 8 ranks, with and without a shared expert, and at the measured shape.

## Open points

- All eight ranks must run the same version and the same switch values: changes 1-4 alter the cross-rank format
  and nothing checks for a mismatch.
- Only measured on SM103 with up to 8 ranks. The bits are currently on for every architecture; they should be
  gated by architecture and rank count before merging.
- Changes 3 and 4 rely on idle buffer space; only 16384 max tokens per rank was measured.
- `DG_MEGA_MOE_PULL_TOKENS` above 1, or different per rank, can leave a rank unable to receive pushes.
- Candidates to drop: `DeepCombine` (about 0.3%, about 40 lines and one more barrier in the smem budget) and
  `BalancedPull` (0.2% slower on average; 5% faster only when every token selects the same six experts).
- Not tested: SM100, SM107, EP4 and EP16 for the decode changes, redundant experts, multi-layer runs inside an engine.
- Several changes overlap with the branch's newer commits (sentinel combine, early dispatch) and would need to be
  merged change by change when rebasing.
