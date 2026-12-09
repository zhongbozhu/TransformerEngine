# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""EP overlap tests of the signal-aware grouped GEMMs loaded through TVM-FFI."""

# pylint: disable=wrong-import-position

import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch

# The optional CuTeDSL dependencies are imported only when the overlap is requested, where a
# missing one fails the module.
OVERLAP = os.environ.get("NVTE_MOE_OVERLAP", "0") != "0"
if OVERLAP:
    import ctypes

    import tvm_ffi

    import transformer_engine.pytorch  # pylint: disable=unused-import
    from transformer_engine.common.CuTeDSL.ep_gemm import (
        combine_gemm,
        dispatch_gemm,
        wgrad_gemm,
    )

requires_kernels = pytest.mark.skipif(
    not OVERLAP
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="the kernels need NVTE_MOE_OVERLAP=1 and SM 10.0, 10.3 or 10.7",
)

TILE = dispatch_gemm.ROWS_PER_TILE if OVERLAP else 128
# Expert rows: an empty expert, and experts shorter than the others.
ROWS = [2 * TILE, TILE, 0, 3 * TILE]
ROWS_SHORT = [TILE, 0, 2 * TILE, TILE]
# SM 10.7 has no MXFP8 tail tiles.
MXFP8_TAILS = torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 7)


def _unit_e8m0(count, device):
    """``count`` unit E8M0 scales (127), which read the same in any scale layout."""
    return torch.full((count,), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def _run_gemm(rows_per_expert, rows_alignment, mxfp8, tail_clusters, device_layout):
    """Launch the forward GEMM with every row tile ready, and with ``tail_clusters`` a second
    launch behind it on the same workspace; return (a, b, alpha, prob, c, d, claims) with MXFP8
    operands at unit scales in float32, the MXFP8 ``d`` dequantized and the final claim counter.
    ``device_layout``: the row ends follow expert 0's offset, as the dispatch writes them."""
    device = torch.device("cuda")
    hidden, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    scaling_mode = dispatch_gemm.MXFP8_1D_SCALING if mxfp8 else dispatch_gemm.DELAYED_TENSOR_SCALING
    cfg = dispatch_gemm.DispatchGemmConfig(
        rows,
        hidden,
        n,
        experts,
        num_clusters=8,
        scaling_mode=scaling_mode,
        token_alignment=rows_alignment,
        device_layout=device_layout,
    )
    launches = []
    for num_clusters in (cfg.num_clusters, tail_clusters):
        if num_clusters == 0:
            continue
        name = (
            f"test_ep_gemm_{rows}_{rows_alignment}_{int(mxfp8)}_{num_clusters}_{int(device_layout)}"
        )
        assert dispatch_gemm.get_ep_dispatch_gemm_function(
            name,
            rows,
            hidden,
            n,
            experts,
            num_clusters,
            False,
            mxfp8,
            rows_alignment,
            device_layout,
        )
        launches.append(tvm_ffi.get_global_func(name))

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    a = torch.rand(rows, hidden, device=device, generator=gen).to(dtype)
    b = (torch.rand(experts, n, hidden, device=device, generator=gen) * 2 * hidden**-0.5).to(dtype)
    # Powers of two: alpha and prob cost no tolerance.
    alpha = torch.pow(2.0, (torch.arange(experts, device=device) % 5 - 2).float())
    prob = torch.pow(2.0, (torch.arange(rows, device=device) % 3 - 1).float())
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    if device_layout:
        # Offsets then the total: expert 0's offset is the entry before the 16-byte aligned ends.
        pad = 16 // ends.element_size()
        layout = torch.zeros(pad + experts, dtype=torch.int64, device=device)
        layout[pad:] = ends
        ends = layout[pad:]
    d_cols = n // 2
    c = torch.zeros(rows, n, dtype=torch.bfloat16, device=device)
    d = torch.zeros(rows, d_cols, dtype=dtype, device=device)
    # The public query canonicalizes scheduler capacity in dynamic-row mode.
    from transformer_engine.common.CuTeDSL.ep_gemm._dynamic_rows import canonical_config

    cfg = canonical_config(cfg)
    ws_bytes = dispatch_gemm.workspace_layout(cfg)[0]
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    _, counter_offset, signal_offset, _ = dispatch_gemm.workspace_layout(cfg)
    words = workspace.view(torch.int32)
    # Slot s is ready once signal[s] == s.
    words[signal_offset // 4 :][: cfg.signal_capacity] = torch.arange(
        cfg.signal_capacity, dtype=torch.int32, device=device
    )
    counter = words[counter_offset // 4]
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if not mxfp8:
        for gemm in launches:
            gemm(a, b, c, d, ends, alpha, prob, workspace, stream)
        torch.cuda.synchronize()
        return a.float(), b.float(), alpha, prob, c, d.float(), counter.item()

    # The forward takes no prob.
    sfd = torch.zeros(rows * d_cols // 32, dtype=torch.uint8, device=device)
    norm_const = torch.ones(1, dtype=torch.float32, device=device)
    for gemm in launches:
        gemm(
            a, b, _unit_e8m0(experts * n * hidden // 32, device),
            _unit_e8m0(rows * hidden // 32, device), c, d,
            sfd.view(torch.float8_e8m0fnu), ends, alpha, norm_const, workspace, stream,
        )  # fmt: skip
    torch.cuda.synchronize()
    # GEMM-swizzled scales of [rows, d_cols]: 128 x 4 atoms, rows 32 apart interleaved.
    scale_cols = d_cols // 32
    scales = sfd.view(rows // 128, scale_cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
    scales = torch.pow(2.0, scales.reshape(rows, scale_cols).float() - 127)
    d_float = d.float() * scales.repeat_interleave(32, dim=1)
    return a.float(), b.float(), alpha, torch.ones_like(prob), c, d_float, counter.item()


@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("tail_clusters", [0, 4])
@pytest.mark.parametrize("device_layout", [False, True])
@requires_kernels
def test_dispatch_gemm_matches_reference(mxfp8, tail_clusters, device_layout):
    """Grouped GEMM over padded slabs matches a float32 reference, also with a tail launch sharing
    the tiles and with the dispatch-written layout; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    args = (rows_per_expert, TILE, mxfp8)
    a, b, alpha, prob, c, d, claims = _run_gemm(*args, tail_clusters, device_layout)
    if tail_clusters:
        # The tail's schedulers claimed from the counter they share with the base's.
        assert claims > _run_gemm(*args, 0, device_layout)[-1]
    used = sum(rows_per_expert)
    ref_c = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float32, device=a.device)
    start = 0
    for e, count in enumerate(rows_per_expert):
        ref_c[start : start + count] = a[start : start + count] @ b[e].t() * alpha[e]
        start += count
    col = torch.arange(b.shape[1] // 2, device=a.device)
    gate = 64 * (col // 32) + col % 32
    ref_d = ref_c[:, gate + 32] * torch.nn.functional.silu(ref_c[:, gate]) * prob[:, None]
    # BF16 outputs round once; the MXFP8 d may round to either neighbor of its E4M3 value.
    for got, ref, tol in ((c, ref_c, 2.0**-8), (d, ref_d, 2.0**-3 if mxfp8 else 2.0**-8)):
        err = (got[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
        assert err.max() <= tol
        assert torch.count_nonzero(got[used:]) == 0


def _run_combine(rows_per_expert, rows_alignment, mxfp8, backward):
    """Launch the combine GEMM over padded slabs and return (a, b, alpha, prob, d, used) with
    MXFP8 operands at unit scales in float32. The forward weight is [E, n, k], backward [E, k, n];
    ``d`` [rows, n] is BF16 in both recipes. Rows past the last expert stay 0."""
    device = torch.device("cuda")
    k, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    name = f"test_ep_combine_gemm_{rows}_{rows_alignment}_{int(mxfp8)}_{int(backward)}"
    assert combine_gemm.get_ep_combine_gemm_function(
        name, rows, k, n, experts, 8, 0, False, backward, mxfp8, rows_alignment
    )
    gemm = tvm_ffi.get_global_func(name)

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    w_shape = (experts, k, n) if backward else (experts, n, k)
    a = torch.rand(rows, k, device=device, generator=gen).to(dtype)
    b = (torch.rand(w_shape, device=device, generator=gen) * 2 * k**-0.5).to(dtype)
    # Powers of two: alpha and prob cost no tolerance.
    alpha = torch.pow(2.0, (torch.arange(experts, device=device) % 5 - 2).float())
    prob = torch.pow(2.0, (torch.arange(rows, device=device) % 3 - 1).float())
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    d = torch.zeros(rows, n, dtype=torch.bfloat16, device=device)
    ws_bytes = combine_gemm.get_ep_combine_gemm_workspace_layout(
        rows, k, n, experts, 8, 0, False, backward, mxfp8, rows_alignment
    )[0]
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if mxfp8:
        gemm(
            a, b, _unit_e8m0(experts * n * k // 32, device),
            _unit_e8m0(rows * k // 32, device), d, ends, alpha, prob, workspace, stream,
        )  # fmt: skip
    else:
        gemm(a, b, d, ends, alpha, prob, workspace, stream)
    torch.cuda.synchronize()
    return a.float(), b.float(), alpha, prob, d, sum(rows_per_expert)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("mxfp8", [False, True])
@requires_kernels
def test_combine_gemm_matches_reference(backward, mxfp8):
    """Grouped combine GEMM over padded slabs, per expert ``d = (a @ weight) * alpha * prob``,
    matches a float32 reference; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    a, b, alpha, prob, d, used = _run_combine(rows_per_expert, TILE, mxfp8, backward)
    ref = torch.zeros(a.shape[0], b.shape[2] if backward else b.shape[1], device=a.device)
    start = 0
    for e, count in enumerate(rows_per_expert):
        sl = slice(start, start + count)
        weight = b[e] if backward else b[e].t()
        ref[sl] = a[sl] @ weight * alpha[e] * prob[sl, None]
        start += count
    # BF16 output rounds once, whether the operands are BF16 or MXFP8.
    err = (d[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
    assert err.max() <= 2.0**-8
    assert torch.count_nonzero(d[used:]) == 0


def _run_wgrad(
    rows_per_expert,
    mxfp8,
    fp32_out,
    accumulate,
    n=512,
    kernel_class=None,
    wait_primary=False,
    routed_tokens=None,
    weight_grad_target=None,
    kernel_module=None,
    name_suffix="",
    m=256,
):
    """Launch the weight gradient over padded slabs and return (grad, x, init, weight_grad) with
    MXFP8 operands at unit scales in float32. ``weight_grad[e] = grad[e]^T @ x[e]``, written or
    added to ``init``. With ``kernel_class``, the configuration must build that kernel."""
    device = torch.device("cuda")
    experts = len(rows_per_expert)
    module = wgrad_gemm if kernel_module is None else kernel_module
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    routed = sum(rows_per_expert) if routed_tokens is None else routed_tokens
    args = (rows, m, n, experts, 8, fp32_out, accumulate, wait_primary, 0, mxfp8, TILE, routed)
    if kernel_class is not None:
        assert isinstance(module.build_kernel(module._config(*args)), kernel_class)
    name = (
        f"test_ep_wgrad_{rows}_{m}_{n}_{int(mxfp8)}_{int(fp32_out)}_{int(accumulate)}"
        f"_{int(wait_primary)}{name_suffix}"
    )
    assert module.get_ep_wgrad_function(name, *args)
    launch = tvm_ffi.get_global_func(name)

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    # Powers of two keep every product and sum exact in float32; signs on grad add cancellation.
    signs = 1 - 2 * torch.randint(0, 2, (rows, m), device=device, generator=gen)
    grad = (
        signs
        * torch.pow(2.0, -torch.randint(0, 2, (rows, m), device=device, generator=gen).float())
    ).to(dtype)
    x = torch.pow(2.0, -torch.randint(0, 2, (rows, n), device=device, generator=gen).float()).to(
        dtype
    )
    out_dtype = torch.float32 if fp32_out else torch.bfloat16
    init = torch.pow(2.0, (torch.arange(experts * m * n, device=device) % 3 - 1).float()).reshape(
        experts, m, n
    )
    if weight_grad_target is None:
        weight_grad = (init if accumulate else torch.zeros_like(init)).to(out_dtype, copy=True)
    else:
        assert accumulate and weight_grad_target.shape == init.shape
        assert weight_grad_target.dtype == out_dtype
        weight_grad = weight_grad_target
        init = weight_grad.detach().float().clone()
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    ws_bytes = module.get_ep_wgrad_workspace_layout(*args)[0]
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    # Shared tile counter the launches claim from; the kernel does not reset it.
    counter = torch.zeros(1, dtype=torch.int32, device=device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if mxfp8:
        launch(
            grad, x, _unit_e8m0(rows * m // 32, device), _unit_e8m0(rows * n // 32, device),
            weight_grad, ends, workspace, counter, stream,
        )  # fmt: skip
    else:
        launch(grad, x, weight_grad, ends, workspace, counter, stream)
    torch.cuda.synchronize()
    base = init if accumulate else torch.zeros_like(init)
    return grad.float(), x.float(), base, weight_grad.float()


@pytest.mark.parametrize(
    "mxfp8,fp32_out,accumulate,rows_per_expert",
    [
        (False, False, False, ROWS),  # BF16 written
        (False, True, False, ROWS),  # FP32 written
        (False, False, True, ROWS_SHORT),  # BF16 accumulated
        (True, False, False, ROWS),  # MXFP8 operands
        (True, True, False, ROWS),  # MXFP8, FP32 written
        (True, False, True, ROWS_SHORT),  # MXFP8, BF16 accumulated
        (True, True, True, ROWS_SHORT),  # MXFP8, FP32 accumulated
    ],
)
@pytest.mark.parametrize("wait_primary", [False, True])
@requires_kernels
def test_wgrad_gemm_matches_reference(mxfp8, fp32_out, accumulate, rows_per_expert, wait_primary):
    """Grouped weight gradient matches a float32 reference; empty experts keep their input."""
    grad, x, base, weight_grad = _run_wgrad(
        rows_per_expert, mxfp8, fp32_out, accumulate, wait_primary=wait_primary
    )
    ref = base.clone()
    start = 0
    for e, count in enumerate(rows_per_expert):
        sl = slice(start, start + count)
        ref[e] += grad[sl].t() @ x[sl]
        start += count
    # A written FP32 gradient is exact; a BF16 one rounds once.
    tol = 2.0**-16 if fp32_out else 2.0**-8
    err = (weight_grad - ref).abs() / ref.abs().clamp_min(1e-6)
    assert err.max() <= tol


@requires_kernels
def test_wgrad_gemm_reuse_matches_reference():
    """An MXFP8 weight gradient written in BF16 over short experts, with three or more units of N
    tiles per M tile, keeps A across the N tiles of an expert (the A-reuse kernel) and matches a
    float32 reference."""
    rows_per_expert = ROWS
    reuse = wgrad_gemm._mxfp8_kernels()[2]
    grad, x, _, weight_grad = _run_wgrad(rows_per_expert, True, False, False, 3072, reuse)
    ref = torch.zeros_like(weight_grad)
    start = 0
    for e, count in enumerate(rows_per_expert):
        ref[e] = grad[start : start + count].t() @ x[start : start + count]
        start += count
    err = (weight_grad - ref).abs() / ref.abs().clamp_min(1e-6)
    assert err.max() <= 2.0**-8


@pytest.mark.parametrize("fp32_out", [False, True])
@pytest.mark.parametrize("wait_primary", [False, True])
@requires_kernels
def test_bf16_wgrad_pdl_options(fp32_out, wait_primary):
    """A BF16 weight gradient that waits for the kernel before it is a plain launch that lets the
    kernel behind it start at entry; otherwise it is a programmatic dependent."""
    cfg = wgrad_gemm._config(
        2 * TILE, 256, 512, 2, 8, fp32_out, False, wait_primary, 0, False, TILE, 2 * TILE
    )
    kernel = wgrad_gemm.build_kernel(cfg)
    assert kernel.use_pdl != wait_primary
    assert kernel.launch_pdl_dependents_at_entry == wait_primary


@requires_kernels
def test_mxfp8_wgrad_rejects_dispatch_flags():
    """An MXFP8 weight gradient waits on the GEMM before it, not on the dispatch flags."""
    with pytest.raises(ValueError, match="takes no dispatch flags"):
        wgrad_gemm.WgradConfig(
            rows=2 * TILE,
            m=256,
            n=256,
            num_experts=2,
            num_clusters=1,
            scaling_mode=wgrad_gemm.MXFP8_1D_SCALING,
            signal_unit_tokens=TILE,
        )


@pytest.fixture
def dynamic_rows_policy():
    """Load the CPU-only policy without changing the process's active EP configuration."""
    import importlib.util

    path = (
        Path(__file__).resolve().parents[2]
        / "transformer_engine/common/CuTeDSL/ep_gemm/_dynamic_rows.py"
    )
    spec = importlib.util.spec_from_file_location("_test_ep_dynamic_rows_policy", path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    return policy


@dataclass(frozen=True)
class _RowsConfig:
    rows: int
    num_experts: int = 4
    token_alignment: int = 256
    mxfp8: bool = True
    device_layout: bool = False
    signal_unit_tokens: int = 0


def test_dynamic_rows_contract_lifecycle(dynamic_rows_policy):
    """A compiled group keeps its bound; BF16 and the caller's actual rows stay unchanged."""
    policy = dynamic_rows_policy
    limits = dict(
        max_dispatch_tokens_per_rank=4096, ep_size=1, topk=4, num_local_experts=4, row_bucket=256
    )
    contract = policy.configure_dynamic_rows(**limits)
    bound = contract["scheduler_metadata_rows"]
    assert bound >= 4096 * 4 + 4 * 255
    cfg = _RowsConfig(rows=512)
    assert policy.canonical_config(cfg) == replace(cfg, rows=bound)
    assert cfg.rows == 512
    bf16 = replace(cfg, mxfp8=False)
    assert policy.canonical_config(bf16) is bf16
    assert policy.configure_dynamic_rows(**limits) == contract
    contract["scheduler_metadata_rows"] = 0
    assert policy.dynamic_rows_contract()["scheduler_metadata_rows"] == bound
    with pytest.raises(RuntimeError, match="Cannot change dynamic rows"):
        policy.configure_dynamic_rows(**{**limits, "max_dispatch_tokens_per_rank": 8192})


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"rows": 0}, "positive and aligned"),
        ({"rows": 257}, "positive and aligned"),
        ({"rows": 1 << 20}, "theoretical scheduler bound"),
        ({"num_experts": 2}, "expert count"),
        ({"token_alignment": 128}, "alignment differs"),
        ({"device_layout": True}, "host-prepared expert layouts"),
        ({"signal_unit_tokens": 256}, "signal-consuming weight gradients"),
    ],
)
def test_dynamic_rows_rejects_incompatible_launches(dynamic_rows_policy, changes, reason):
    """Never reuse a compiled scheduler for an incompatible group or unsupported layout."""
    policy = dynamic_rows_policy
    policy.configure_dynamic_rows(
        max_dispatch_tokens_per_rank=4096, ep_size=1, topk=4, num_local_experts=4, row_bucket=256
    )
    with pytest.raises(ValueError, match=reason):
        policy.canonical_config(replace(_RowsConfig(rows=512), **changes))


@requires_kernels
def test_dynamic_rows_reuses_compilers_and_matches_reference():
    """Variable-M kernels reuse compilation and match static-M and numerical references."""
    # The opt-in is process-wide and precedes all workspace queries. Keep it isolated from
    # the ordinary static-M and fixed-layout tests, regardless of pytest's execution order.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import runpy, sys, torch; torch.cuda.set_device(int(sys.argv[2])); "
                "runpy.run_path(sys.argv[1])['_check_dynamic_rows_in_fresh_process']()"
            ),
            str(Path(__file__).resolve()),
            str(torch.cuda.current_device()),
        ],
        check=True,
        timeout=900,
    )


def _check_dynamic_rows_in_fresh_process():
    """Run direct-kernel correctness and cache checks without distributed routing."""
    from transformer_engine.common.CuTeDSL.ep_gemm._dynamic_rows import configure_dynamic_rows

    configure_dynamic_rows(
        max_dispatch_tokens_per_rank=4096, ep_size=1, topk=4, num_local_experts=4, row_bucket=256
    )
    shapes = (
        [512, 256, 0, 768],
        [256, 0, 512, 256],
        [7680, 0, 256, 256],
        [8192, 4096, 0, 4864],
        [0, 0, 0, 0],
    )
    compile_counts = None
    main_grad = torch.full((4, 256, 512), 0.5, device="cuda", dtype=torch.bfloat16)
    main_grad_ptr = main_grad.data_ptr()
    for rows_per_expert in shapes:
        used = sum(rows_per_expert)
        a, b, alpha, prob, c, d, _ = _run_gemm(rows_per_expert, TILE, True, 4, False)
        ref_c = torch.zeros_like(c, dtype=torch.float32)
        start = 0
        for e, count in enumerate(rows_per_expert):
            ref_c[start : start + count] = a[start : start + count] @ b[e].t() * alpha[e]
            start += count
        col = torch.arange(b.shape[1] // 2, device=a.device)
        gate = 64 * (col // 32) + col % 32
        ref_d = ref_c[:, gate + 32] * torch.nn.functional.silu(ref_c[:, gate])
        for got, ref, tol in ((c, ref_c, 2.0**-8), (d, ref_d, 2.0**-3)):
            if used:
                err = (got[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
                assert err.max() <= tol
            assert torch.count_nonzero(got[used:]) == 0

        for backward in (False, True):
            a, b, alpha, prob, d, _ = _run_combine(rows_per_expert, TILE, True, backward)
            ref = torch.zeros_like(d, dtype=torch.float32)
            start = 0
            for e, count in enumerate(rows_per_expert):
                sl = slice(start, start + count)
                weight = b[e] if backward else b[e].t()
                ref[sl] = (a[sl] @ weight) * alpha[e] * prob[sl, None]
                start += count
            if used:
                err = (d[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
                assert err.max() <= 2.0**-8
            assert torch.count_nonzero(d[used:]) == 0

        for fp32_out, accumulate in ((False, False), (False, True), (True, True), (True, False)):
            _check_dynamic_wgrad(rows_per_expert, fp32_out, accumulate)
        _check_dynamic_wgrad(rows_per_expert, False, True, target=main_grad)
        assert main_grad.data_ptr() == main_grad_ptr
        _check_dynamic_dglu(rows_per_expert)

        counts = (
            dispatch_gemm._compile_forward_mxfp8.cache_info().misses,
            dispatch_gemm._compile_backward_mxfp8.cache_info().misses,
            combine_gemm._compile_mxfp8.cache_info().misses,
            wgrad_gemm._compile.cache_info().misses,
        )
        if compile_counts is None:
            compile_counts = counts
            assert counts == (2, 2, 2, 4)
        else:
            assert counts == compile_counts, "A new M must not compile another kernel"
    production_cache_counts = []
    for rows_per_expert in (shapes[0], shapes[2]):
        for m, n in ((1536, 2048), (2048, 768)):
            for fp32_out in (False, True):
                _check_dynamic_wgrad(rows_per_expert, fp32_out, True, m=m, n=n)
        production_cache_counts.append(wgrad_gemm._compile.cache_info().misses)
    assert production_cache_counts == [
        8,
        8,
    ], "Qwen FC1/FC2 shapes must also reuse the dynamic-M kernel"


def _static_ep_module(kind):
    """Compile this revision's static-M path with an independent module/cache instance."""
    import importlib.util

    name = f"transformer_engine.common.CuTeDSL.ep_gemm._test_static_{kind}"
    if name not in sys.modules:
        path = Path(dispatch_gemm.__file__).with_name(f"{kind}.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        # Only the row policy differs; kernels, flags, dtypes and all other options remain
        # identical. The normal Torch references below check the arithmetic independently.
        module.canonical_config = lambda cfg: cfg
        module.fake_rows = lambda cfg: cfg.rows
    return sys.modules[name]


def _check_dynamic_dglu(rows_per_expert):
    """dGLU row output/dprob vs FP32; all quantized column outputs vs static M."""
    original = _static_ep_module("dispatch_gemm")
    device = torch.device("cuda")
    rows, hidden, ffn, experts = sum(rows_per_expert) + TILE, 1024, 512, 4
    gen = torch.Generator(device=device).manual_seed(11)

    def powers(shape, shift, dtype):
        exponent = torch.randint(0, 2, shape, device=device, generator=gen).float() - shift
        return torch.pow(2.0, exponent).to(dtype)

    a = powers((rows, hidden), 4, torch.float8_e4m3fn)
    b = powers((experts, hidden, ffn), 6, torch.float8_e4m3fn)
    c = powers((rows, 2 * ffn), 2, torch.bfloat16)
    prob = powers((rows,), 1, torch.float32)
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    alpha = torch.ones(experts, device=device)
    norm = torch.ones(1, device=device)
    sfa, sfb = _unit_e8m0(rows * hidden // 32, device), _unit_e8m0(
        experts * hidden * ffn // 32, device
    )
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def run(module, label):
        args = (rows, hidden, ffn, experts, 8, True, 1, 256, False, True, True, False, False)
        layout = module.get_ep_dispatch_gemm_workspace_layout(*args)
        workspace = torch.zeros(layout[0], dtype=torch.uint8, device=device)
        flags = workspace.view(torch.int32)[layout[2] // 4 :]
        # Only actual rows have ready flags, as in the real C++ caller.
        flags[: rows // TILE] = torch.arange(rows // TILE, dtype=torch.int32, device=device)
        result = {
            name: torch.zeros(shape, dtype=dtype, device=device)
            for name, shape, dtype in (
                ("d", (rows, 2 * ffn), torch.float8_e4m3fn),
                ("d_col", (rows, 2 * ffn), torch.float8_e4m3fn),
                ("h", (rows, ffn), torch.float8_e4m3fn),
                ("sfd_row", (rows * 2 * ffn // 32,), torch.uint8),
                ("sfd_col", (rows * 2 * ffn // 32,), torch.uint8),
                ("sfh_col", (rows * ffn // 32,), torch.uint8),
                ("dprob", (rows,), torch.float32),
            )
        }
        for clusters in (8, 4):
            name = f"dynamic_dglu_{label}_{rows}_{clusters}"
            cfg_args = (rows, hidden, ffn, experts, clusters, *args[5:])
            assert module.get_ep_dispatch_gemm_function(name, *cfg_args)
            fn = tvm_ffi.get_global_func(name)
            fn(
                a,
                b,
                sfb,
                sfa,
                c,
                result["d"],
                result["d_col"],
                result["sfd_row"].view(torch.float8_e8m0fnu),
                result["sfd_col"].view(torch.float8_e8m0fnu),
                result["h"],
                result["sfh_col"].view(torch.float8_e8m0fnu),
                result["dprob"],
                ends,
                alpha,
                prob,
                norm,
                workspace,
                stream,
            )
        torch.cuda.synchronize()
        return result

    expected, got = run(original, "static"), run(dispatch_gemm, "dynamic")
    for name in ("d", "d_col", "h", "sfd_row", "sfd_col", "sfh_col"):
        assert torch.equal(got[name].view(torch.uint8), expected[name].view(torch.uint8)), name
    torch.testing.assert_close(got["dprob"], expected["dprob"], rtol=1e-5, atol=1e-5)

    used = sum(rows_per_expert)
    col = torch.arange(ffn, device=device)
    gate_idx = 64 * (col // 32) + col % 32
    gate, up = c[:, gate_idx].float(), c[:, gate_idx + 32].float()
    sigmoid = torch.sigmoid(gate)
    dh = torch.zeros(rows, ffn, device=device)
    start = 0
    for e, count in enumerate(rows_per_expert):
        dh[start : start + count] = a[start : start + count].float() @ b[e].float()
        start += count
    ref_d = torch.zeros(rows, 2 * ffn, device=device)
    ref_d[:, gate_idx] = dh * prob[:, None] * up * sigmoid * (1 + gate * (1 - sigmoid))
    ref_d[:, gate_idx + 32] = dh * prob[:, None] * torch.nn.functional.silu(gate)
    ref_prob = (dh * torch.nn.functional.silu(gate) * up).sum(dim=1)
    if used:
        scale_cols = 2 * ffn // 32
        sf = got["sfd_row"].view(rows // 128, scale_cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
        scales = torch.pow(2.0, sf.reshape(rows, scale_cols).float() - 127)
        dequant = got["d"].float() * scales.repeat_interleave(32, dim=1)
        assert (
            (dequant[:used] - ref_d[:used]).abs() / ref_d[:used].abs().clamp_min(1e-6)
        ).max() <= 2.0**-3
        torch.testing.assert_close(got["dprob"][:used], ref_prob[:used], rtol=1e-4, atol=1e-4)
    assert torch.count_nonzero(got["d"].view(torch.uint8)[used:]) == 0
    assert torch.count_nonzero(got["dprob"][used:]) == 0


def _check_dynamic_wgrad(rows_per_expert, fp32_out, accumulate, target=None, m=256, n=512):
    """Check the native output dtype's arithmetic, plus a static-M control."""
    original = _static_ep_module("wgrad_gemm")
    static_target = None if target is None else target.detach().clone()
    args = (rows_per_expert, True, fp32_out, accumulate)
    kwargs = dict(routed_tokens=4096, m=m, n=n)
    static_grad, static_x, static_base, control = _run_wgrad(
        *args,
        **kwargs,
        kernel_module=original,
        name_suffix="_static_control",
        weight_grad_target=static_target,
    )
    grad, x, base, got = _run_wgrad(*args, **kwargs, weight_grad_target=target)
    assert torch.equal(grad, static_grad) and torch.equal(x, static_x)
    assert torch.equal(base, static_base)
    torch.testing.assert_close(got, control, rtol=0, atol=0)
    contribution = torch.zeros_like(base)
    start = 0
    for e, count in enumerate(rows_per_expert):
        sl = slice(start, start + count)
        contribution[e] = grad[sl].t() @ x[sl]
        start += count
    exact = base + contribution
    if fp32_out:
        expected = exact
    elif accumulate:
        # The epilogue converts dW to BF16 before TMA reduce adds it to BF16 main_grad.
        # This is two rounding operations, not a relaxed one-round error tolerance.
        expected = (base + contribution.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    else:
        expected = contribution.to(torch.bfloat16).float()
    label = (
        f"rows={sum(rows_per_expert) + TILE}, expert_rows={rows_per_expert}, m={m}, n={n},"
        f" fp32={fp32_out}, accumulate={accumulate}"
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=label)
