<!--
Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

See LICENSE for license information.
-->

# Expert-parallel MoE overlap examples and checks

The EP examples compose dispatch, two grouped linear operations, SwiGLU, and
combine. FusedMoE overlaps NCCL-EP communication with the expert GEMMs. See the
repository installation instructions for the supported CUDA, cuDNN Frontend,
and framework dependencies. The overlap kernels require a supported SM 10.x
device; distributed EP tests require at least four GPUs in one NVLink domain.

Run commands below from the Transformer Engine repository root with the selected
build installed. Verify which `transformer_engine` package and native library
the process imports before interpreting results.

The EP workspace CUDA source participates in the common library's per-source
architecture selection. Registering it after that selection would omit the
configured GPU targets because the target disables CMake's automatic CUDA
architecture flags. A build could then succeed but fail during workspace
initialization when the driver cannot JIT the compiler's default PTX. The source
is now registered before architecture flags are assigned; EP-disabled builds
continue to exclude it.

## Eager MXFP8 kernels with variable receive rows

In eager MoE, routing changes the number of received rows on each rank. Compiling
against each concrete row count can repeatedly compile otherwise equivalent
kernels. The experimental dynamic-row policy uses symbolic tensor row extents
and a fixed scheduler-metadata bound so that MXFP8 kernels can reuse compilation
across receive sizes.

Enable the policy explicitly **before the first EP workspace query or kernel
compilation**. Configure the actual group's limits, not an observed average or
the largest receive count from a short run:

```python
from transformer_engine.common.CuTeDSL.ep_gemm._dynamic_rows import configure_dynamic_rows

contract = configure_dynamic_rows(
    max_dispatch_tokens_per_rank=16384,
    ep_size=8,
    topk=8,
    num_local_experts=16,
    row_bucket=1024,  # Match FusedMoE's actual allocation bucket.
    token_alignment=256,
)
# Construct and use the matching eager EP configuration after selecting this policy.
```

The conservative bound is the number of possible routed tokens,
`ep_size * max_dispatch_tokens_per_rank * topk`, plus per-expert alignment
padding, rounded up to `row_bucket`. It sizes scheduler flags and state only.
It does **not** allocate fixed-capacity activations, pad all inputs to the bound,
truncate receive tensors, or drop tokens. Runtime tensors and expert row ends
continue to describe the actual padded receive layout.

`row_bucket` must match the actual FusedMoE allocation bucket
(`moe_overlap._EAGER_ROW_BUCKET`, currently 1024). Configuring the metadata bound
does not change that allocation setting. An eager rank receiving no tokens
still allocates one full bucket, so a smaller metadata bucket can produce an
insufficient bound for small groups. A caller changing the allocation bucket
must configure the matching metadata policy before the first workspace query.

The policy is disabled by default and has the following constraints:

- It applies to MXFP8 kernels with host-prepared expert layouts in eager mode.
  BF16 kernels retain static row extents.
- The alignment must be 256 rows, and the bucket must be a positive multiple of
  that alignment. Receive rows must be positive, aligned, and within the bound.
- The configuration is process-global. After any EP configuration has been
  used, its limits cannot be changed. Repeating the identical configuration is
  allowed; returned contract dictionaries are copies.
- Different incompatible EP groups cannot share this policy in one process.
  Device-generated expert layouts and signal-consuming weight-gradient
  configurations are rejected by the dynamic-row path.
- **Keep this policy disabled for fixed-receive or full CUDA graph runs.** Use
  separate processes for the eager dynamic-row and fixed-receive graph tests.

This is an experimental internal API. It does not change the public EP buffer
contract or select a routing, capacity, or token-dropping policy for the caller.

The CPU policy tests check state transitions and invalid limits. The GPU test
uses an isolated process, changes expert row counts, compares with static-row
kernels and independent numerical references, and checks that the compile
counts stop growing for previously compiled configurations:

```bash
NVTE_MOE_OVERLAP=0 python -m pytest -v tests/pytorch/test_ep_gemm.py \
  -k 'dynamic_rows_contract_lifecycle or dynamic_rows_rejects_incompatible_launches'

NVTE_MOE_OVERLAP=1 python -m pytest -v tests/pytorch/test_ep_gemm.py \
  -k dynamic_rows_reuses_compilers_and_matches_reference
```

The GPU checks include empty experts, unused receive rows, BF16/FP32 gradient
outputs, accumulation into an existing buffer, and FC1/FC2 weight-gradient
dimensions representative of Qwen3-30B-A3B. These direct-kernel checks do not
exercise distributed routing or a complete optimizer step.

## Fixed-receive CUDA graph regression

`test_moe_overlap_cuda_graph` covers captured forward/backward with changed
inputs, routing, and weights, including native MXFP8 parameters.
`test_moe_overlap_cuda_graph_main_grad` additionally covers two accumulated
microbatches, BF16/FP32 `main_grad`, frozen FC1, and three replays that move from
balanced routing to two different pairs of hot ranks. It checks empty experts
and ranks, unused capacity, outputs, input and routing-weight gradients, expert
weight gradients, and gradient-buffer ownership.

The latter test initializes `main_grad` to a nonzero value and compares gradient
updates after subtracting that value. It preserves the existing MXFP8 graph
test's relative-norm tolerance. For frozen FC1, the reference uses the five basic
operations so that FC1 and FC2 independently honor `requires_grad`; the fused
GroupedMLP reference currently shares that flag across the two weight contexts.

For a focused four-GPU run:

```bash
env -u NVTE_EP_OVERLAP_CONFIG -u NCCL_EP_DISPATCH_SMS \
  NVTE_MOE_OVERLAP=1 NVTE_EP_OVERLAP=1 NVTE_EP_MXFP8_PASS=1 \
  NVTE_EP_ZERO_COPY=0 NVTE_EP_EAGER=0 NVTE_EP_OVERFLOW=0 \
  NVTE_EP_FUSED_PREPARE_DISPATCH=1 \
  NVTE_EP_HIDDEN_DIM=512 NVTE_EP_TOKENS_PER_RANK=64 \
  NVTE_EP_COMM_SMS=0,0,0,0 \
  NVTE_EP_TEST_FILTER=test_moe_overlap_cuda_graph_main_grad \
  torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  tests/pytorch/distributed/run_ep.py
```

Use the direct worker for a single-method filter. The complete EP launcher
expects a minimum number of executed overlap tests in each applicable pass:

```bash
NVTE_MOE_OVERLAP=1 bash tests/pytorch/distributed/run_test_ep.sh
```

Check the output for actual execution, not just a successful exit: unsupported
hardware or missing overlap dependencies can cause launcher passes to skip.

## Backward PDL and interpreting results

The development base `2d93a219b5b691edd537c6fe1ad0608de5371e19` pins NCCL-EP
`4a78a91d03ee8411b8b792f53b233bf3171db9d2`. NCCL-EP at that revision supports an
unsignaled backward push as a programmatic dependent after a PDL forward
dispatch. It applies to the expert-major, fused-sync path. The launch enables
PDL for either a readiness signal or the recorded forward PDL state and retains
the dependency wait at the push tail.

Consequently, the fixed-layout trainable-FC1 path can keep its null readiness
signal. An older downstream workaround that supplied preinitialized flags is
not needed with this dependency revision. The current changes do not modify
`transformer_engine/common/ep/ep_gemm_api.cpp`; they preserve upstream's
no-weight-gradient chunk signaling and BF16 weight-gradient launch ordering.

Numerical correctness is separate from scheduling. The graph regression can
pass both with and without useful communication/computation overlap. Use a
profile to verify the intended PDL launch and kernel intersections, and use a
separate unprofiled benchmark for performance. An intersection of kernel
lifetimes is not itself the amount of E2E time saved.

Full-model graph capture, paged activation stashing, optimizer integration, and
their E2E performance belong to the higher-level training integration. Results
from an older dependency stack do not validate a newly rebased build.
