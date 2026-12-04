# Qwen4

This recipe serves Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with
MXFP4 weights on AMD.

## Before you begin

- Install a TokenSpeed version that supports Qwen4 mixture-of-experts (MoE)
  models. The NVIDIA commands also need NVFP4 KV cache support. For
  instructions, see [Get started with TokenSpeed](../guides/getting-started.md).
- Use a checkpoint with QSA in both the target model and its multi-token
  prediction (MTP) head.
- Use one of the following GPUs:
  - One NVIDIA Blackwell or Hopper GPU for FP8 or BF16 weights.
  - One AMD MI350X or MI355X (gfx950) GPU for MXFP4 weights.

## Launch the server

Select your hardware and a configuration.

<RecipeBuilder :models="['qwen4']" />

The host KV cache is on by default.

## Serve on NVIDIA GPUs

- **FP8 weights**: The command uses the `flashinfer_trtllm` MoE backend, which
  requires Blackwell. On Hopper, replace `--moe-backend flashinfer_trtllm`
  with `--moe-backend flashinfer_cutlass`.
- **BF16 weights**: The command uses the `flashinfer_cutlass` MoE backend.

## Serve on AMD GPUs

The command starts one replica with `--tensor-parallel-size 1` and serves the
[AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4),
which stores the routed and shared experts in MXFP4 and keeps the rest,
including the MTP layer, in BF16.

The draft quantization flags apply only to the draft steps, with an FP8 LM
head copy and MXFP4 draft experts. They don't change the target's
verification.

## Query context parallelism

For a Qwen4 QSA checkpoint with MegaMoE-compatible experts, use these
settings for aggregated serving on eight ranks.

```bash
--attn-tp-size 8 --query-context-parallel-size 8 --ep-size 8 \
--lm-head-tp-size 8 --data-parallel-size 1 --moe-backend mega_moe \
--all2all-backend none --disable-prefill-graph
```

Each rank processes its own prefill query rows and stores the full KV
history in BF16 or FP8 E4M3. Keep prefill and decode batches separate.
For chain MTP, set `index_share_for_mtp_iteration` to `false` and select
a draft backend compatible with the draft weights, such as
`--draft-moe-backend flashinfer_cutlass` for BF16 experts where available.
