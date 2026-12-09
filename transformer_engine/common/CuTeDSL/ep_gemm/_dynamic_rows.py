# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Opt-in experiment: reuse MXFP8 kernels across eager receive row counts.

The upper bound sizes only the dispatch scheduler's flags and state. It does not
size, pad, truncate, or replace the caller's activation tensors or expert ends.
Configure once before the first EP workspace query or kernel compilation.
"""

from dataclasses import replace


_contract = None
_used = False


def configure_dynamic_rows(
    *,
    max_dispatch_tokens_per_rank,
    ep_size,
    topk,
    num_local_experts,
    row_bucket,
    token_alignment=256,
):
    """Derive an exhaustive scheduler bound from the EP group's routing limits."""
    global _contract
    values = {
        "max_dispatch_tokens_per_rank": max_dispatch_tokens_per_rank,
        "ep_size": ep_size,
        "topk": topk,
        "num_local_experts": num_local_experts,
        "row_bucket": row_bucket,
        "token_alignment": token_alignment,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in values.values()
    ):
        raise ValueError("Dynamic rows requires positive integer group limits")
    if token_alignment != 256 or row_bucket % token_alignment:
        raise ValueError("This prototype requires 256-row alignment and an aligned row bucket")
    if topk > ep_size * num_local_experts:
        raise ValueError("topk exceeds the EP group's expert count")
    # Same conservative bound as NCCL EP eager expert-major local permutation.
    unpadded = ep_size * max_dispatch_tokens_per_rank * topk
    padded = unpadded + num_local_experts * (token_alignment - 1)
    metadata_rows = (padded + row_bucket - 1) // row_bucket * row_bucket
    if metadata_rows >= 2**31:
        raise ValueError("Scheduler row bound must fit signed 32-bit indexing")
    candidate = {
        **values,
        "unpadded_receive_bound": unpadded,
        "padded_receive_bound": padded,
        "scheduler_metadata_rows": metadata_rows,
        "signal_capacity": metadata_rows // token_alignment,
    }
    if _used and candidate != _contract:
        raise RuntimeError("Cannot change dynamic rows after an EP config has been used")
    _contract = candidate
    return dict(candidate)


def dynamic_rows_contract():
    """Return a copy of the explicitly selected limits, or None when disabled."""
    return None if _contract is None else dict(_contract)


def canonical_config(cfg):
    """Keep every kernel option except the actual receive row count in the key."""
    global _used
    _used = True
    if _contract is None or not cfg.mxfp8:
        return cfg
    if cfg.token_alignment != _contract["token_alignment"]:
        raise ValueError("Kernel alignment differs from the configured EP group")
    if cfg.num_experts != _contract["num_local_experts"]:
        raise ValueError("Kernel expert count differs from the configured EP group")
    if getattr(cfg, "device_layout", False):
        raise ValueError("Dynamic-row prototype covers eager host-prepared expert layouts only")
    if getattr(cfg, "signal_unit_tokens", 0):
        raise ValueError("Dynamic-row prototype does not cover signal-consuming weight gradients")
    if cfg.rows <= 0 or cfg.rows % cfg.token_alignment:
        raise ValueError("Receive rows must be positive and aligned")
    if cfg.rows > _contract["scheduler_metadata_rows"]:
        raise ValueError("Receive rows exceed the EP group's theoretical scheduler bound")
    return replace(cfg, rows=_contract["scheduler_metadata_rows"])


def fake_rows(cfg):
    """Symbolic rows for tensor descriptors; static rows when the opt-in is off."""
    if _contract is None or not cfg.mxfp8:
        return cfg.rows
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.sym_int(divisibility=256)


def flat_row_extent(rows, elements_per_row):
    """A flattened dynamic operand has its own symbolic length in TVM FFI."""
    if isinstance(rows, int):
        return rows * elements_per_row
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.sym_int(divisibility=256 * elements_per_row)
