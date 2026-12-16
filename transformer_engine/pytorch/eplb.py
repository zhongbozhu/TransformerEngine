# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Static BF16 expert replication for PyTorch expert-parallel GEMMs."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import torch
import torch.distributed as dist

from .quantization import FP8GlobalStateManager
from .quantized_tensor import QuantizedTensorStorage


# PyTorch renamed the tensor collective APIs in 2.14.
_all_gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
_reduce_scatter = getattr(dist, "reduce_scatter_single", None) or dist.reduce_scatter_tensor


def _placement(heat, world, replicas):
    """Assign one hot expert per owner to the tail slots in its column."""
    if replicas < 2 or world % replicas or len(heat) % world or len(heat) <= world:
        raise ValueError(
            "Require equal ownership, at least two experts per rank and rectangular groups"
        )
    if any(not isinstance(value, Integral) or value < 0 for value in heat):
        raise ValueError("Expected nonnegative integer counts for all logical experts")
    owned = len(heat) // world
    width = world // replicas
    slots = owned + replicas
    if slots * world > 65535:
        raise ValueError("Too many physical experts for EP transport")
    selected = []
    tables = [[] for _ in range(replicas)]
    for rank in range(world):
        start = rank * owned
        hot = max(range(owned), key=lambda i: heat[start + i])
        selected.append(hot)
        for local in range(owned):
            for row, table in enumerate(tables):
                if local == hot:
                    destination = row * width + rank % width
                    table.append(destination * slots + owned + rank // width)
                else:
                    table.append(rank * slots + local)
    return selected, tables


def _check_precision():
    if FP8GlobalStateManager.is_fp8_enabled() or FP8GlobalStateManager.with_fp8_parameters():
        raise NotImplementedError(
            "Expert replication supports BF16 only, including weights (no MXFP8)"
        )


class ExpertReplication:
    """Schedule one hot expert per owner across a fixed column of EP ranks.

    Construct collectively on the EP group, on the CUDA stream used by the
    layer. The caller owns both process groups. Use a dedicated NCCL column
    group with global members in EP order, spaced EP_size / column_size apart.
    All ranks must agree on the logical expert counts, layout and call order.
    Ties in the calibration histogram favor the lowest logical ID.

    Bootstrap EP with slots experts per rank and a bound on the physical
    received rows including per-slot padding. The optimizer continues to own
    the original experts. Both backward calls must accumulate gradients.
    Only one forward/backward may be live per plan.
    """

    def __init__(
        self,
        ep_group: dist.ProcessGroup,
        column_group: dist.ProcessGroup,
        heat: Sequence[int],
        max_tokens: int,
        *,
        overlap: bool = True,
    ):
        _check_precision()
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        world = dist.get_world_size(ep_group)
        rank = dist.get_rank(ep_group)
        replicas = dist.get_world_size(column_group)
        selected, tables = _placement(heat, world, replicas)
        width = world // replicas
        members = dist.get_process_group_ranks(ep_group)
        expected = members[rank % width :: width]
        self._stream = torch.cuda.current_stream()
        self._device = self._stream.device
        self.ep_group = ep_group
        self.column_group = column_group
        self.max_tokens = max_tokens
        self.owned = len(heat) // world
        self.slots = self.owned + replicas
        self._row = rank // width
        self._hot = selected[rank]
        self._overlap = overlap
        self._active = False
        self._storage = None
        self._clear_stream = None

        # Check agreement before issuing any column collective.
        valid = dist.get_process_group_ranks(column_group) == expected
        signature = torch.tensor(
            [valid, replicas, self.owned, max_tokens, overlap, *selected],
            dtype=torch.int64,
            device=self._device,
        )
        gathered = signature.new_empty((world, signature.numel()))
        _all_gather(gathered.view(-1), signature, group=ep_group)
        if not valid or not torch.equal(gathered, signature.expand_as(gathered)):
            raise ValueError("Inconsistent EP replica plan or column membership")
        self._num_experts = len(heat)
        self._table = torch.tensor(tables, device=self._device, dtype=torch.int64).roll(
            -rank, dims=0
        )

    def _check_stream(self):
        if torch.cuda.current_stream() != self._stream or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Expert replication requires the plan's eager CUDA stream")

    def _check_tensor(self, tensor, size, dtype):
        if isinstance(tensor, QuantizedTensorStorage):
            raise NotImplementedError(
                "Expert replication does not support quantized or MXFP8 storage"
            )
        if tensor.is_inference():
            raise ValueError("Replica buffers require versioned tensors")
        if (
            tensor.device != self._device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.ndim != 3
            or tensor.size(0) != size
        ):
            raise ValueError(f"Expected contiguous {dtype} [{size}, M, K] on {self._device}")

    def bind_storage(self, fc1, fc2, grad1, grad2):
        """Optionally supply full physical weight and gradient buffers.

        Owner tensors must remain leading views of these buffers. Only the
        suffix is scratch. Omit this call for independent execution buffers.
        """
        self._check_stream()
        if self._active or self._storage is not None:
            raise RuntimeError("Cannot replace active or bound replica storage")
        for weight, grad in ((fc1, grad1), (fc2, grad2)):
            self._check_tensor(weight, self.slots, torch.bfloat16)
            self._check_tensor(grad, self.slots, torch.float32)
            if weight.shape != grad.shape:
                raise ValueError("Gradient and weight buffers must match")
        buffers = (fc1, fc2, grad1, grad2)
        spans = sorted((x.data_ptr(), x.data_ptr() + x.nbytes) for x in buffers)
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError("Replica buffers must not overlap")
        self._storage = buffers
        if self._overlap:
            self._clear_stream = torch.cuda.Stream(device=self._device)

    def _check_ids(self, ids):
        if (
            ids.ndim != 2
            or not 0 < ids.size(1) <= self._num_experts
            or ids.dtype != torch.int64
            or ids.device != self._device
            or not 0 < ids.size(0) <= self.max_tokens
        ):
            raise ValueError("Expected int64 [tokens, top_k] IDs within the plan's token bound")

    def remap(self, ids: torch.Tensor) -> torch.Tensor:
        """Map dense, distinct logical top-k IDs to physical slots in the same order."""
        self._check_stream()
        self._check_ids(ids)
        return self._remap(ids)

    def _remap(self, ids):
        # Gather within one logical row. Flattened offsets could silently
        # turn invalid IDs (including -1) into valid IDs of a neighboring row.
        rows = self._table.size(0)
        padding = -ids.size(0) % rows
        indices = torch.nn.functional.pad(ids, (0, 0, 0, padding)) if padding else ids
        indices = indices.reshape(-1, rows, ids.size(1))
        table = self._table.expand(indices.size(0), -1, -1)
        return table.gather(2, indices).flatten(0, 1)[: ids.size(0)]

    def _buffers(self, owners, *, gradients):
        buffers = []
        for index, owner in enumerate(owners):
            self._check_tensor(owner, self.owned, torch.float32 if gradients else torch.bfloat16)
            if self._storage is None:
                full = owner.new_empty((self.slots, *owner.shape[1:]))
                if gradients:
                    full.zero_()
                else:
                    full[: self.owned].copy_(owner)
            else:
                full = self._storage[index + (2 if gradients else 0)]
                if owner.data_ptr() != full.data_ptr() or owner.shape != full[: self.owned].shape:
                    raise RuntimeError("Owner is no longer a prefix of the bound storage")
            buffers.append(full)
        return tuple(buffers)

    def _gather(self, full):
        work = _all_gather(
            full[self.owned :], full[self._hot], group=self.column_group, async_op=True
        )
        if not self._overlap:
            work.wait()
            return None
        return work

    @torch.no_grad()
    def forward(self, ids, fc1, fc2) -> ReplicaExecution:
        """Start an invocation. Consume FC1 first, then call after_fc1."""
        self._check_stream()
        _check_precision()
        if self._active:
            raise RuntimeError("Finish the outstanding replica execution before starting another")
        self._check_ids(ids)
        first, second = self._buffers((fc1, fc2), gradients=False)
        self._active = True
        if self._clear_stream is not None:
            self._clear_stream.wait_stream(self._stream)
            with torch.cuda.stream(self._clear_stream):
                for grad in self._storage[2:]:
                    grad[self.owned :].zero_()
        ready = self._gather(first)
        physical = self._remap(ids)
        pending = self._gather(second)
        if ready is not None:
            ready.wait()
        return ReplicaExecution(self, physical, (fc1, fc2), first, second, pending)


class ReplicaExecution:
    """One invocation of the four EP GEMMs, including their communication dependencies."""

    def __init__(self, plan, ids, owners, first, second, pending):
        self._plan = plan
        self.ids = ids
        self.fc1 = first
        self.fc2 = second
        self._weights = owners
        self._versions = tuple(w._version for w in owners)
        self._pending = pending
        self._next = "after_fc1"
        self._owners = None
        self._gradients = None

    def _check(self, stage):
        self._plan._check_stream()
        if self._next != stage:
            raise RuntimeError(f"Unexpected replica call {stage}, expected {self._next}")

    def after_fc1(self):
        """Join the second weight transfer before reading fc2."""
        self._check("after_fc1")
        if self._pending is not None:
            self._pending.wait()
            self._pending = None
        self._next = "after_fc2"

    def after_fc2(self):
        """Complete forward and keep the weights live for backward."""
        self._check("after_fc2")
        if self._plan._clear_stream is not None:
            self._plan._stream.wait_stream(self._plan._clear_stream)
        self._next = "begin_backward"

    def discard(self):
        """Release a completed forward that will never be differentiated."""
        self._check("begin_backward")
        self._release()

    @torch.no_grad()
    def begin_backward(self, grad1, grad2):
        """Return physical FP32 accumulation targets for both weight GEMMs."""
        self._check("begin_backward")
        if self._versions != tuple(w._version for w in self._weights):
            raise RuntimeError("An owner weight was modified before backward")
        if grad1.shape != self._weights[0].shape or grad2.shape != self._weights[1].shape:
            raise ValueError("Expected owner gradients matching the original weights")
        self._owners = (grad1, grad2)
        self._gradients = self._plan._buffers(self._owners, gradients=True)
        if self._plan._storage is not None and not self._plan._overlap:
            for grad in self._gradients:
                grad[self._plan.owned :].zero_()
        self._next = "after_dw2"
        return self._gradients

    def _reduce(self, index):
        plan = self._plan
        partial = self._gradients[index]
        owner = self._owners[index]
        # NCCL in-place reduce-scatter writes the column rank's own slice.
        pieces = partial[plan.owned :]
        result = pieces[plan._row]
        work = _reduce_scatter(
            result, pieces, op=dist.ReduceOp.SUM, group=plan.column_group, async_op=True
        )
        if plan._storage is None:
            owner.add_(partial[: plan.owned])
        return work, owner[plan._hot], result

    @staticmethod
    def _join(pending):
        work, owner, result = pending
        work.wait()
        owner.add_(result)

    @torch.no_grad()
    def after_dw2(self):
        """Start returning the second weight gradient while the first is computed."""
        self._check("after_dw2")
        if self._plan._overlap:
            self._pending = self._reduce(1)
        self._next = "finish_backward"

    @torch.no_grad()
    def finish_backward(self):
        """Make both accumulated owner gradients available on the caller's stream."""
        self._check("finish_backward")
        self._join(self._pending if self._pending is not None else self._reduce(1))
        self._join(self._reduce(0))
        self._release()

    def _release(self):
        self._pending = None
        self._gradients = None
        self._owners = None
        self.ids = self.fc1 = self.fc2 = None
        self._weights = None
        self._next = "completed"
        self._plan._active = False
