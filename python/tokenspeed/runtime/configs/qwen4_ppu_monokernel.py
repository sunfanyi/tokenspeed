# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Startup requirements for Qwen4 target and MTP monokernels on PPU."""

from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.utils.env import envs


def use_chain_block_fusion() -> bool:
    """Use one cooperative launch for each post-PLE chain block."""
    value = envs.TOKENSPEED_PPU_CHAIN_BLOCK_FUSION.get()
    if value not in ("0", "1"):
        raise ValueError("TOKENSPEED_PPU_CHAIN_BLOCK_FUSION must be 0 or 1")
    return value == "1"


def use_int8_draft_head() -> bool:
    """Select the private proposal projection without changing the target head."""
    mode = envs.TOKENSPEED_PPU_DRAFT_HEAD.get()
    if mode not in ("bf16", "int8"):
        raise ValueError("TOKENSPEED_PPU_DRAFT_HEAD must be bf16 or int8")
    return mode == "int8"


def validate_tp8_decode(config: Qwen4ExpTextConfig, args) -> None:
    """Check the shared target and draft contract before allocating peer memory."""
    mapping = args.mapping
    flash_next = config.hidden_size == 2560
    # Prefill uses EP8 because 640/8 cuts through MXFP4 quantization groups.
    # The decode-only packing partitions whole groups across the same peers.
    moe_layout = (1, 8) if flash_next else (8, 1)
    if (
        mapping.attn.tp_size != 8
        or mapping.attn.dp_size != 1
        or (mapping.moe.tp_size, mapping.moe.ep_size) != moe_layout
        or args.nnodes != 1
        or mapping.world_size != 8
    ):
        raise ValueError(
            "Qwen4 PPU --decode-monokernel requires single-node attention TP8/DP1 with EP8 for Flash Next or MoE TP8 for Qwen4"
        )
    proposal = (
        args.speculative_num_steps,
        args.speculative_eagle_topk,
        args.speculative_num_draft_tokens,
    )
    tree = proposal == (5, 4, 16)
    long_chain = flash_next and proposal == (5, 1, 6)
    if (
        args.speculative_algorithm != "MTP"
        or not (tree or long_chain or proposal == (3, 1, 4))
        or args.speculative_draft_moe_quantization != "none"
        or args.speculative_draft_lm_head_quantization != "none"
    ):
        raise ValueError(
            "Qwen4 PPU --decode-monokernel needs MTP 3/1/4, Flash Next 5/1/6 or tree 5/4/16 with the BF16 draft"
        )
    # Tree drafts expose raw vocabulary shards to the ordinary tree scorer.
    # Sonic can sample these proposals and verify the target without draft q.
    if use_int8_draft_head():
        if flash_next and not (
            long_chain
            and args.sampling_backend == "sonic"
            and args.sampling_stream == "batch"
        ):
            raise ValueError(
                "The Flash Next INT8 proposal head requires 5/1/6, sonic, "
                "--sampling-stream batch"
            )
        if not flash_next and not tree:
            raise ValueError("The Qwen4 INT8 proposal head requires Tree 5/4/16")
    if tree:
        if args.sampling_backend not in ("greedy", "sonic"):
            raise ValueError("Tree MTP requires greedy or sonic")
    elif flash_next:
        if args.sampling_backend != "sonic":
            raise ValueError("Flash Next chain MTP requires sonic")
    elif args.sampling_backend not in ("greedy", "triton", "sonic"):
        raise ValueError(
            "Qwen4 PPU --decode-monokernel requires --sampling-backend greedy, triton or sonic"
        )
    if (tree or flash_next) and mapping.lm_head.tp_size != 8:
        raise ValueError("Sharded TP8 proposals require LM head TP8")
    if (
        not args.enable_replay_ssm
        or args.mamba_ssm_dtype != "bfloat16"
        or args.kv_cache_dtype != "fp8_e4m3"
    ):
        raise ValueError(
            "Qwen4 PPU --decode-monokernel requires BF16 ReplaySSM and FP8 E4M3 KV"
        )
    if args.enable_memory_saver or args.model_update_config is not None:
        raise ValueError(
            "Qwen4 TP8 packed weights and IPC buffers do not support memory release or weight updates"
        )
    _validate_layout(config, flash_next=flash_next)


def _validate_layout(config: Qwen4ExpTextConfig, *, flash_next: bool) -> None:
    layers = 48 if flash_next else 40
    expert_width = 640 if flash_next else 512
    if (
        config.hidden_size not in (2048, 2560)
        or config.rms_norm_eps != 1e-6
        or config.hc_count != 4
        or config.hc_lowrank != (320 if flash_next else 256)
        or config.num_hidden_layers != layers
        or config.num_experts != (512 if flash_next else 256)
        or config.num_experts_per_tok != (10 if flash_next else 8)
        or config.moe_intermediate_size != expert_width
        or config.shared_expert_intermediate_size != expert_width
        or not config.norm_topk_prob
        or config.vocab_size != 248320
        or config.ple_layer_ids != [2]
        or config.ple_table_layout not in ("global_sharded", "attn_tp_sharded")
        or config.num_attention_heads != (24 if flash_next else 16)
        or config.num_key_value_heads != 2
        or config.head_dim != 256
        or config.layer_types
        != (["linear_attention"] * 3 + [FULL_ATTENTION]) * (layers // 4)
        or config.linear_num_key_heads != 16
        or config.linear_num_value_heads != (48 if flash_next else 32)
        or config.linear_key_head_dim != 128
        or config.linear_value_head_dim != 128
        or config.linear_conv_kernel_dim != 4
        or getattr(config, "output_gate_type", None) != "sigmoid"
        or getattr(config, "indexer_head_dim", None) != 128
        or getattr(config, "indexer_n_heads", None) != 4
        or getattr(config, "indexer_kv_heads", None) != 1
        or getattr(config, "indexer_budget", None) != 2048
        or getattr(config, "indexer_compress_ratio", None) != 4
        or getattr(config, "index_share_for_mtp_iteration", False)
    ):
        raise ValueError(
            "Qwen4 PPU --decode-monokernel requires the Qwen4-35B-A3B or Qwen3.8-Flash-Next layout with independent MTP indices"
        )
