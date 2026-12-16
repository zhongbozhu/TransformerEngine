# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

r"""Benchmark BF16 EP GEMMs with a shared expert and fixed expert replication.

Run on Blackwell GPUs in one NVLink domain, with TE built with NCCL EP and
the CuTe DSL EP GEMM backends installed. For example, on a 16-GPU host::

    torchrun --standalone --nproc-per-node=16 benchmarks/benchmark_expert_replication.py
    torchrun --standalone --nproc-per-node=4 benchmarks/benchmark_expert_replication.py \
        --smoke --modes baseline g4-serial g4-overlap --iterations 2 --warmup 1 --window 4

The default stagewise schedule runs shared FC1 during dispatch. The second
schedule runs both shared projections between the forward combine push and
reduction. Its budgets are tuned for 16 GB200 GPUs. It requires NCCL EP V3
with an unsplit DIRECT push. Leave NCCL EP *_LAST_CHUNK_SMS variables unset.
The launch settings below are also the defaults for this schedule::

    NCCL_EP_HT_COMBINE_PUSH_STORE=DIRECT NCCL_EP_SHUFFLE_SMS=152 \
        torchrun --standalone --nproc-per-node=16 benchmarks/benchmark_expert_replication.py \
        --shared-schedule combine_push_overlap

For multiple hosts, use torchrun's multi-node launcher arguments on each host.
All modes reuse the same logical routes and RNG seeds. An injected fraction
forces expert 7 into top-k for that fraction of tokens on each rank. The other
tokens can select it naturally. Planning and synthetic data generation are
outside timing. Replicated forwards include route remapping and weight exchange.

Rank zero reports JSON lines. Each latency is the median of per-sample rank
maxima in ms per microbatch. F+B spans both stages without a synchronization
or gradient reset. Sustained windows include FP32 gradient resets every GA
microbatches. Speedup is baseline time divided by the corresponding mode time.
Peak memory is from PyTorch's CUDA allocator and excludes external allocations.
"""

import argparse
import json
import os
from statistics import median

import torch
import torch.distributed as dist

import transformer_engine as te
from transformer_engine.pytorch.ep import EpBuffer, EpSmConfig, ep_bootstrap, ep_finalize
from transformer_engine.pytorch.eplb import ExpertReplication
import transformer_engine_torch as tex


TILE = 256
TOP_K = 6
LIMIT = 10.0
MODES = {"baseline": 0, "g4-serial": 4, "g4-overlap": 4, "g8-serial": 8, "g8-overlap": 8}


def parse_args():
    """Select the workload and the timing protocol."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, help="default: all supported sizes")
    parser.add_argument(
        "--shared-schedule", choices=("stagewise", "combine_push_overlap"), default="stagewise"
    )
    parser.add_argument("--hot-fractions", nargs="+", type=float, default=[0.0, 0.2, 0.5])
    parser.add_argument("--smoke", action="store_true", help="use 256 tokens, H=512, FFN=256, E=32")
    parser.add_argument(
        "--capacity",
        type=int,
        help="receive rows per rank including padding (default 262144, auto for smoke)",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20, help="samples per metric")
    parser.add_argument("--window", type=int, default=8, help="microbatches per sustained sample")
    parser.add_argument("--ga", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    args.tokens, args.hidden, args.ffn, args.experts = (
        (256, 512, 256, 32) if args.smoke else (16384, 5120, 2304, 384)
    )
    if args.capacity is None and not args.smoke:
        args.capacity = 262144
    size = int(os.environ.get("WORLD_SIZE", 1))
    if size < 2 or args.experts % size:
        parser.error(f"launch with torchrun on >=2 ranks evenly dividing {args.experts} experts")
    if args.modes is None:
        args.modes = [mode for mode, width in MODES.items() if not width or size % width == 0]
    if any(MODES[m] and size % MODES[m] for m in args.modes):
        parser.error("each replication group size must divide WORLD_SIZE")
    if any(not 0 <= p <= 1 for p in args.hot_fractions):
        parser.error("hot fractions must lie in [0, 1]")
    if min(args.warmup, args.iterations, args.window, *args.ga) < 1:
        parser.error("warmup, iterations, window and GA must be positive")
    if any(args.window % ga for ga in args.ga):
        parser.error("window must contain a whole number of accumulation cycles for each GA")
    if args.capacity is not None and (args.capacity < 1 or args.capacity % TILE):
        parser.error(f"capacity must be a positive multiple of {TILE}")
    return args


def _shared_sm_config(schedule):
    """Set the combine policy before NCCL EP initialization."""
    if schedule == "stagewise":
        return None
    for name in os.environ:
        if name.startswith("NCCL_EP_") and name.endswith("_LAST_CHUNK_SMS"):
            raise ValueError(f"Unset {name} for an unsplit combine push")
    store = os.environ.setdefault("NCCL_EP_HT_COMBINE_PUSH_STORE", "DIRECT")
    if store != "DIRECT":
        raise ValueError("combine_push_overlap requires NCCL_EP_HT_COMBINE_PUSH_STORE=DIRECT")
    os.environ.setdefault("NCCL_EP_SHUFFLE_SMS", "152")
    if not hasattr(tex, "ep_supports_shared_combine") or not tex.ep_supports_shared_combine():
        raise RuntimeError("combine_push_overlap requires TE and NCCL EP with V3 combine support")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count < 152:
        raise RuntimeError("The GB200 combine_push_overlap budgets require at least 152 SMs")
    return EpSmConfig(
        dispatch_fwd_num_sms=32,
        dispatch_bwd_num_sms=24,
        combine_fwd_num_sms=34,
        combine_bwd_num_sms=12,
    )


def _column_group(width):
    stride = dist.get_world_size() // width
    for column in range(stride):
        ranks = list(range(column, dist.get_world_size(), stride))
        group = dist.new_group(ranks)
        if dist.get_rank() in ranks:
            local_group = group
    return local_group


def _histogram(ids, experts):
    counts = torch.bincount(ids.flatten(), minlength=experts)
    dist.all_reduce(counts)
    return counts


def _cases(args, group):
    """Size a common, dropless receive capacity using the exact physical routes."""
    size = group.size()
    columns = {g: _column_group(g) for g in sorted({MODES[m] for m in args.modes} - {0})}
    generator = torch.Generator(device="cuda").manual_seed(args.seed + group.rank())
    scores = torch.rand(args.tokens, args.experts, device="cuda", generator=generator)
    order = torch.randperm(args.tokens, device="cuda", generator=generator)
    cases = []
    required = 0
    for fraction in args.hot_fractions:
        boosted = scores.clone()
        boosted[order[: round(fraction * args.tokens)], 7] = 1.0
        values, ids = boosted.topk(TOP_K)
        probs = values.softmax(dim=1)
        heat = _histogram(ids, args.experts).tolist()
        for mode in MODES:
            if mode not in args.modes:
                continue
            width = MODES[mode]
            plan = None
            physical = ids
            slots = args.experts // size
            if width:
                plan = ExpertReplication(
                    group, columns[width], heat, args.tokens, overlap=mode.endswith("overlap")
                )
                physical, slots = plan.remap(ids), plan.slots
            counts = _histogram(physical, size * slots).reshape(size, slots)
            peak = counts.sum(1).max().item()
            padded = ((counts + TILE - 1) // TILE * TILE).sum(1).max().item()
            required = max(required, padded)
            stats = dict(
                mode=mode,
                hot_fraction=fraction,
                hot_assignments=heat[7],
                slots=slots,
                max_rows=peak,
                max_padded_rows=padded,
                max_over_mean=peak / (args.tokens * TOP_K),
            )
            cases.append((stats, plan, ids, probs))
    if args.capacity is not None and args.capacity < required:
        raise ValueError(f"--capacity {args.capacity} would overflow, need >= {required} rows")
    args.capacity = args.capacity or required
    return cases


def _make_step(args, buffer, plan, ids, probs):
    """Build one complete forward and backward, with reusable storage for this case."""
    tokens, hidden, ffn = args.tokens, args.hidden, args.ffn
    slots, owned = buffer.num_local_experts, args.experts // dist.get_world_size()
    generator = torch.Generator(device="cuda").manual_seed(args.seed + dist.get_rank() + 1000)

    def bf16(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="cuda")

    x, dy = (bf16(tokens, hidden).normal_(generator=generator) for _ in range(2))
    # Initialize only the logical views so changing the replica count leaves all RNG draws intact.
    fc1, fc2 = bf16(slots, 2 * ffn, hidden), bf16(slots, hidden, ffn)
    w1, w2 = fc1[:owned], fc2[:owned]
    w1.normal_(std=hidden**-0.5, generator=generator)
    w2.normal_(std=ffn**-0.5, generator=generator)
    grad1, grad2 = (torch.empty_like(w, dtype=torch.float32) for w in (fc1, fc2))
    dw1, dw2 = grad1[:owned], grad2[:owned]
    if plan is not None:
        plan.bind_storage(fc1, fc2, grad1, grad2)

    generator.manual_seed(args.seed + 2000)
    shared1 = bf16(1, 2 * ffn, hidden).normal_(std=hidden**-0.5, generator=generator)
    shared2 = bf16(1, hidden, ffn).normal_(std=ffn**-0.5, generator=generator)
    shared_dw1, shared_dw2 = (torch.empty_like(w) for w in (shared1, shared2))
    accum1, accum2 = (torch.empty_like(w, dtype=torch.float32) for w in (shared1, shared2))
    gate_up, act, dgate_up = bf16(tokens, 2 * ffn), bf16(tokens, ffn), bf16(tokens, 2 * ffn)
    shared_y, dx_gate, dx_up, y, dx = (torch.empty_like(x) for _ in range(5))
    dprobs = torch.empty_like(probs)
    drecv_probs = torch.empty(args.capacity, device="cuda", dtype=torch.float32)
    # Align the first expert's end offset at a 16-byte boundary.
    offsets = torch.empty(slots + 2, device="cuda", dtype=torch.int64)[1:]
    handle = buffer.handle_mem

    # Prepare the same shared schedule for baseline and all replication modes.
    dispatch_fwd, combine_fwd, combine_bwd, dispatch_bwd = {}, {}, {}, {}
    if args.shared_schedule == "stagewise":
        dispatch_fwd = dict(
            shared_x=x, shared_weight=shared1, shared_gate_up=gate_up, shared_act=act
        )
    else:
        # Shared FC1 joins the push at exit. FC2 consumes its completed activation.
        combine_fwd = dict(
            shared_fc1_x=x,
            shared_fc1_weight=shared1,
            shared_fc1_gate_up=gate_up,
            shared_fc1_swiglu_limit=LIMIT,
            shared_fc1_atomic_counter_claim=True,
            shared_fc1_use_pdl=True,
            shared_fc1_max_active_clusters=76,
            shared_use_pdl=False,
            shared_max_active_clusters=48,
            combine_reduce_sms=152,
        )
        combine_bwd = dict(shared_use_pdl=True, shared_max_active_clusters=48)
        dispatch_bwd = dict(
            shared_use_pdl=True, shared_max_active_clusters=76, combine_bwd_reduce_sms=16
        )

    def reset():
        for grad in (dw1, dw2, accum1, accum2):
            grad.zero_()

    def step(split=None):
        execution = plan.forward(ids, w1, w2) if plan is not None else None
        indices, first, second = (
            (ids, w1, w2) if execution is None else (execution.ids, execution.fc1, execution.fc2)
        )
        recv_x, recv_probs, preact, activated = tex.ep_dispatch_gemm_fwd(
            handle, indices, x, probs, first, buffer.tokens_per_expert, offsets, TOP_K, TILE,
            buffer.total_recv_tokens, args.capacity, glu_gate_then_up=True, swiglu_limit=LIMIT,
            **dispatch_fwd,
        )  # fmt: skip
        if execution is not None:
            execution.after_fc1()
        scratch = torch.empty_like(recv_x)
        tex.ep_combine_gemm_fwd(
            handle, activated, offsets, second, scratch, y, TOP_K, TILE, indices.dtype,
            shared_act=act, shared_weight=shared2, shared_out=shared_y, **combine_fwd,
        )  # fmt: skip
        if execution is not None:
            execution.after_fc2()
        y.add_(shared_y)
        if split is not None:
            split.record()

        d1, d2 = (dw1, dw2) if execution is None else execution.begin_backward(dw1, dw2)
        dpreact = torch.empty_like(preact)
        drecv_probs.zero_()
        tex.ep_combine_gemm_bwd(
            handle, dy, preact, recv_probs, offsets, second, scratch, dpreact, drecv_probs,
            TOP_K, TILE, indices.dtype, wgrad_input=activated, weight_grad=d2,
            accumulate_weight_grad=True, glu_gate_then_up=True, swiglu_limit=LIMIT,
            shared_grad_out=dy, shared_weight=shared2, shared_gate_up=gate_up, shared_act=act,
            shared_grad_gate_up=dgate_up, shared_weight_grad=shared_dw2, **combine_bwd,
        )  # fmt: skip
        if execution is not None:
            execution.after_dw2()
        tex.ep_dispatch_gemm_bwd(
            handle, dpreact, drecv_probs, offsets, first, scratch, dx, dprobs, TOP_K, TILE,
            indices.dtype, wgrad_input=recv_x, weight_grad=d1, accumulate_weight_grad=True,
            shared_x=x, shared_weight=shared1, shared_grad_gate_up=dgate_up,
            shared_grad_x_gate=dx_gate, shared_grad_x_up=dx_up, shared_weight_grad=shared_dw1,
            **dispatch_bwd,
        )  # fmt: skip
        if execution is not None:
            execution.finish_backward()
        dx.add_(dx_gate.add_(dx_up))
        # Shared GEMMs emit BF16 dW. Accumulate in FP32, as for routed weights.
        accum1.add_(shared_dw1)
        accum2.add_(shared_dw2)

    return reset, step


def _measure(args, reset, step):
    """Reduce per-sample maxima outside the timed stream of microbatches."""
    events = [
        [torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.iterations)
    ]
    for triplet in events:
        for event in triplet:
            event.record()
    for _ in range(args.warmup):
        reset()
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    for start, split, end in events:
        reset()
        start.record()
        step(split)
        end.record()
    torch.cuda.synchronize()
    samples = {
        "fwd": [a.elapsed_time(b) for a, b, _ in events],
        "bwd": [b.elapsed_time(c) for _, b, c in events],
        "fwd_bwd": [a.elapsed_time(c) for a, _, c in events],
    }
    for ga in args.ga:
        dist.barrier()
        for start, _, end in events:
            start.record()
            for i in range(args.window):
                if i % ga == 0:
                    reset()
                step()
            end.record()
        torch.cuda.synchronize()
        samples[f"sustained_ga{ga}"] = [a.elapsed_time(c) / args.window for a, _, c in events]

    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], device="cuda"
    )
    times = torch.tensor(list(samples.values()), device="cuda")
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return dict(
        p50_ms=dict(zip(samples, map(median, times.tolist()))),
        peak_allocated_gib=peak[0].item() / 2**30,
        peak_reserved_gib=peak[1].item() / 2**30,
    )


def _benchmark(args, group, sm_config):
    cases = _cases(args, group)
    if group.rank() == 0:
        print(
            json.dumps(
                dict(
                    args=vars(args),
                    top_k=TOP_K,
                    swiglu_limit=LIMIT,
                    ranks=group.size(),
                    gpu=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    te=te.__version__,
                    cuda=torch.version.cuda,
                    nccl=torch.cuda.nccl.version(),
                    cudnn=torch.backends.cudnn.version(),
                )
            ),
            flush=True,
        )
    # One bootstrap per physical shape. Release each plan and its bound storage after use.
    cases.sort(key=lambda case: case[0]["slots"])
    buffer = None
    baseline = {}
    while cases:
        stats, plan, ids, probs = cases.pop(0)
        slots = stats["slots"]
        if buffer is None or slots != buffer.num_local_experts:
            ep_finalize()
            ep_bootstrap(
                group,
                slots * group.size(),
                args.tokens,
                args.hidden,
                TOP_K,
                recv_capacity_per_rank=args.capacity,
                sm_config=sm_config,
            )
            buffer = EpBuffer(TOP_K, args.tokens, args.hidden, slots, args.capacity, alignment=TILE)
        torch.cuda.empty_cache()
        stats.update(_measure(args, *_make_step(args, buffer, plan, ids, probs)))
        fraction = stats["hot_fraction"]
        if stats["mode"] == "baseline":
            baseline[fraction] = stats["p50_ms"]
        elif fraction in baseline:
            stats["speedup"] = {
                key: baseline[fraction][key] / value for key, value in stats["p50_ms"].items()
            }
        if group.rank() == 0:
            print(json.dumps(stats), flush=True)


def main():
    """Launch one benchmark process per GPU."""
    args = parse_args()
    os.environ["NVTE_MOE_OVERLAP"] = "1"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    sm_config = _shared_sm_config(args.shared_schedule)
    dist.init_process_group(
        backend="nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        _benchmark(args, dist.new_group(list(range(dist.get_world_size()))), sm_config)
    finally:
        ep_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
