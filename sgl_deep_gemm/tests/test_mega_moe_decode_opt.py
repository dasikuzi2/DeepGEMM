# Decode-size Mega MoE with a shared expert: the `DG_MEGA_MOE_OPT` paths only change when and how bytes move.
#
# The mask selects the decode optimizations (early count publish, inlined singleton counts, sentinel combine,
# sender push, shared L2 last, spread hot blocks, deeper combine); `DG_MEGA_MOE_BM128_SIMT` selects the 128-row
# tile with the SIMT pull. With every one of them off the kernel runs the previous protocol, which is the reference.
#
# Checks, for 1-512 tokens per rank, equal and mixed loads (idle ranks, 1 next to 64), and uniform / masked /
# local-only / single-hot-set routing:
#   - `y` and the expert receive counts are bitwise equal to the reference, for the default mask and, with
#     `--ablate`, for the default mask with each bit cleared in turn
#   - the arms alternate on one symmetric buffer and every load repeats with fresh inputs, so state left behind
#     by one protocol (sentinels, pushed activations, inlined indices) must not leak into the next launch
#   - the receive counts add up to the routed selections
#
# Usage:
#   python3 sgl_deep_gemm/tests/test_mega_moe_decode_opt.py --num-processes 8
#   # Every optimization bit cleared in turn (compiles one kernel per bit and tile):
#   python3 sgl_deep_gemm/tests/test_mega_moe_decode_opt.py --num-processes 8 --ablate
#   # No shared expert:
#   python3 sgl_deep_gemm/tests/test_mega_moe_decode_opt.py --num-processes 2 --num-shared-experts 0
#   # Larger shape:
#   python3 sgl_deep_gemm/tests/test_mega_moe_decode_opt.py --num-processes 8 --hidden 5120 \
#       --intermediate-hidden 2304 --num-experts 416 --num-max-tokens-per-rank 16384

import argparse
import os
import sys
import torch
import torch.distributed as dist
from typing import Dict, List, Optional, Tuple

import deep_gemm
from deep_gemm.utils.dist import dist_print, init_dist

# Bits of `DG_MEGA_MOE_OPT` (see `scheduler/mega_moe/inference.cuh`)
_OPT_BITS = {
    'EarlyDispatch': 0, 'SentinelCombine': 2, 'LargeEarlyDispatch': 3, 'PollOncePerCTA': 4, 'BalancedPull': 5,
    'InlineSingletons': 6, 'SharedL2LastBM16': 7, 'SharedL2LastBM64': 16, 'SentinelPush': 20,
    'MultiBankSentinel': 22, 'Push48': 23, 'SpreadHotBlocks': 24, 'DeepCombine': 29,
}
_OPT_DEFAULT = sum(1 << bit for bit in _OPT_BITS.values())
# Tokens per rank; a tuple gives (even ranks, odd ranks)
_LOADS = (1, 2, 7, 8, 9, 16, 20, 21, 32, 48, 49, 64, 65, 96, 128, 129, 192, 256, 257, 384, 512,
          (8, 33), (4, 65), (64, 0), (64, 1), (1, 300), (0, 0))
_ROUTINGS = ('uniform', 'masked', 'local', 'hot')


def make_routing(routing: str, num_tokens: int, num_experts: int, num_topk: int,
                 rank_idx: int, num_ranks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    num_local_experts = num_experts // num_ranks
    scores = torch.rand((num_tokens, num_experts), device='cuda')
    if routing == 'local':
        # Every selection stays on the source rank
        scores[:, :rank_idx * num_local_experts] = -1
        scores[:, (rank_idx + 1) * num_local_experts:] = -1
    elif routing == 'hot':
        # Every token of every rank selects the same experts
        scores = torch.arange(num_experts, device='cuda').flip(0).float().expand(num_tokens, -1).clone()
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(torch.int32)
    if routing == 'masked':
        topk_idx.masked_fill_(torch.rand(topk_idx.shape, device='cuda') < 0.3, -1)
    return topk_idx, topk_weights.float()


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    hidden, inter = args.hidden, args.intermediate_hidden
    num_experts, num_topk, num_shared = args.num_experts, args.num_topk, args.num_shared_experts
    num_local_experts = num_experts // num_ranks
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    mma_type = 'fp8xfp4'
    sf_layout = deep_gemm.transform_sf_into_required_layout

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, inter,
        num_shared_experts=num_shared, mma_type=mma_type)

    # Packed E2M1 expert weights with constant UE8M0 SFs, FP8 shared-expert weights
    generator = torch.Generator(device='cuda').manual_seed(rank_idx)
    def packed_fp4(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.randint(0, 120, (num_local_experts, n, k // 2), dtype=torch.uint8, device='cuda', generator=generator)
        sf = torch.full((num_local_experts, n, k // 32), 0.015625, device='cuda')
        return w.view(torch.int8), sf_layout(sf, n, k, (1, 32), num_local_experts)
    l1_weights, l2_weights = deep_gemm.transform_weights_for_mega_moe(
        packed_fp4(inter * 2, hidden), packed_fp4(hidden, inter), 'swiglu', mma_type)
    shared_kwargs = {}
    if num_shared > 0:
        def fp8(n: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
            w = (torch.randn((n, k), device='cuda', generator=generator) * 0.02).to(torch.float8_e4m3fn)
            return w, sf_layout(torch.full((n // 128, k // 32), 0.015625, device='cuda'), n, k, (128, 32))
        shared_l1_weights, shared_l2_weights = deep_gemm.transform_weights_for_mega_moe(
            fp8(inter * num_shared * 2, hidden), fp8(hidden, inter * num_shared))
        shared_kwargs = dict(shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights)
        # Unit UE8M0 SFs for the shared L1 activations, whatever the tile
        buffer.shared_l1_acts_sf.fill_(0x7f7f7f7f)

    # (name, `DG_MEGA_MOE_OPT`, `DG_MEGA_MOE_BM128_SIMT`); the first arm is the reference
    arms: List[Tuple[str, int, int]] = [('reference', 0, 0), ('default', _OPT_DEFAULT, 1), ('mask only', _OPT_DEFAULT, 0),
                                        ('BM128 only', 0, 1)]
    if args.ablate:
        arms += [(f'no {name}', _OPT_DEFAULT & ~(1 << bit), 1) for name, bit in _OPT_BITS.items()]
    dist_print(f'Config: {num_ranks} ranks x {num_local_experts} local experts, top-{num_topk}, hidden={hidden}, '
               f'inter={inter}, {num_max_tokens_per_rank} max tokens/rank, {num_shared} shared experts, '
               f'{len(arms) - 1} arms against the reference', once_in_node=True)

    def launch(mask: int, bm128: int, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
               stats: torch.Tensor) -> torch.Tensor:
        num_tokens = x.size(0)
        # Idle ranks launch one masked row, as SGLang does: the binding needs a non-null `y`.
        num_rows = max(num_tokens, 1)
        os.environ['DG_MEGA_MOE_OPT'] = str(mask)
        os.environ['DG_MEGA_MOE_BM128_SIMT'] = str(bm128)
        try:
            buffer.topk_idx[:num_rows].fill_(-1)
            buffer.topk_weights[:num_rows].zero_()
            if num_tokens > 0:
                deep_gemm.mega_moe_pre_dispatch(
                    x, topk_idx, topk_weights, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights,
                    num_tokens, 32, mma_type)
            y = torch.empty((num_rows, hidden), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(
                y, l1_weights, l2_weights, buffer, **shared_kwargs,
                cumulative_local_expert_recv_stats=stats, recipe=(1, 1, 32), fast_math=bool(args.fast_math))
            torch.cuda.synchronize()
        finally:
            os.environ.pop('DG_MEGA_MOE_OPT', None)
            os.environ.pop('DG_MEGA_MOE_BM128_SIMT', None)
        return y[:num_tokens]

    num_checked = 0
    for load in _LOADS:
        num_tokens = load if isinstance(load, int) else load[rank_idx % 2]
        if max(load if isinstance(load, tuple) else (load, )) > num_max_tokens_per_rank:
            continue
        for routing in _ROUTINGS:
            for step in range(args.num_steps):
                torch.manual_seed(1000 * step + rank_idx)
                x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
                topk_idx, topk_weights = make_routing(routing, num_tokens, num_experts, num_topk, rank_idx, num_ranks)
                reference: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                for name, mask, bm128 in arms:
                    stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                    dist.barrier()
                    y = launch(mask, bm128, x, topk_idx, topk_weights, stats)
                    dist.barrier()
                    if reference is None:
                        reference = (y, stats)
                        assert torch.isfinite(y).all(), f'[{load}, {routing}] non-finite reference output'
                        num_received = stats.sum().clone()
                        dist.all_reduce(num_received, group=group)
                        num_routed = (topk_idx >= 0).sum().to(torch.int)
                        dist.all_reduce(num_routed, group=group)
                        assert num_received.item() == num_routed.item(), \
                            f'[{load}, {routing}] received {num_received.item()} selections, routed {num_routed.item()}'
                        continue
                    assert torch.equal(y, reference[0]), \
                        f'[{load}, {routing}, step {step}] rank {rank_idx}: `{name}` changed the output, max |delta| ' \
                        f'{(y.float() - reference[0].float()).abs().max().item() if num_tokens else 0:.3e}'
                    assert torch.equal(stats, reference[1]), \
                        f'[{load}, {routing}, step {step}] rank {rank_idx}: `{name}` changed the receive counts'
                    num_checked += 1
        dist_print(f' > [{str(load):>9s} tokens/rank] {len(_ROUTINGS)} routings x {args.num_steps} steps: '
                   f'bitwise equal to the reference', once_in_node=True)

    dist_print(f'OK ({num_checked} comparisons per rank)', once_in_node=True)
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=1024)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate-hidden', type=int, default=512)
    parser.add_argument('--num-experts', type=int, default=64)
    parser.add_argument('--num-topk', type=int, default=6)
    parser.add_argument('--num-shared-experts', type=int, default=1)
    parser.add_argument('--fast-math', type=int, default=1)
    parser.add_argument('--num-steps', type=int, default=2, help='fresh inputs per load and routing')
    parser.add_argument('--ablate', action='store_true', help='also clear each optimization bit in turn')
    args = parser.parse_args()
    assert args.num_experts % args.num_processes == 0
    assert args.num_experts // args.num_processes >= args.num_topk, 'local-only routing needs top-k local experts'
    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
    sys.exit(0)
