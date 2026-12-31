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

"""Single-request Qwen4 TP8 verification and MTP on the shared runtime caches."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from safetensors import safe_open

from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import tp8

    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig

logger = logging.getLogger(__name__)

_SHARD_COLUMNS = 248320 // 8


def use_chain_block_fusion() -> bool:
    """Use one cooperative launch for each post-PLE chain block."""
    from tokenspeed.runtime.utils.env import envs

    value = envs.TOKENSPEED_PPU_CHAIN_BLOCK_FUSION.get()
    if value not in ("0", "1"):
        raise ValueError("TOKENSPEED_PPU_CHAIN_BLOCK_FUSION must be 0 or 1")
    return value == "1"


def use_int8_draft_head() -> bool:
    """Select the private proposal projection without changing the target head."""
    from tokenspeed.runtime.utils.env import envs

    mode = envs.TOKENSPEED_PPU_DRAFT_HEAD.get()
    if mode not in ("bf16", "int8"):
        raise ValueError("TOKENSPEED_PPU_DRAFT_HEAD must be bf16 or int8")
    return mode == "int8"


def validate_decode(config: Qwen4ExpTextConfig, args) -> None:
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


def _tp8():
    # The model registry imports this module on hosts without the PPU package.
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import tp8

    return tp8


class _Weights:
    """Read one layer at a time in the checkpoint's original MoE layout.

    The prefill modules no longer expose the original packed MXFP4 scales.
    Map the same checkpoint shards as the model loader, excluding PLE tables.
    """

    def __init__(self, directory: str, *, online_fp8: frozenset[str]):
        self.online_fp8 = online_fp8
        if not directory:
            raise ValueError("Qwen4 TP8 requires a local safetensors checkpoint")
        self.directory = Path(directory).resolve()
        config = json.loads((self.directory / "config.json").read_text())
        quant = config.get("quantization_config") or {}
        if quant.get("quant_method") != "mxfp4":
            raise ValueError("Qwen4 TP8 requires an MXFP4 checkpoint")
        index = self.directory / "model.safetensors.index.json"
        self.shards = json.loads(index.read_text())["weight_map"]
        # Native text checkpoints omit the multimodal language_model wrapper.
        self.text_prefix = (
            "model.language_model."
            if "model.language_model.embed_tokens.weight" in self.shards
            else "model."
        )

    def read(self, prefix: str) -> dict[str, torch.Tensor]:
        from tokenspeed.runtime.models.qwen4_exp_dense_fp8 import qwen4_dense_weights

        groups = defaultdict(list)
        for key, shard in self.shards.items():
            if key.startswith(prefix) and ".ple." not in key:
                if Path(shard).name != shard:
                    raise ValueError(
                        f"Expected a checkpoint shard filename, got {shard!r}"
                    )
                groups[shard].append(key)
        if not groups:
            raise ValueError(f"No Qwen4 TP8 weights for {prefix!r} in {self.directory}")
        result = {}
        for shard, keys in groups.items():
            with safe_open(
                str(self.directory / shard), framework="pt", device="cpu"
            ) as f:
                weights = ((key, f.get_tensor(key)) for key in keys)
                for key, tensor in qwen4_dense_weights(weights, self.online_fp8):
                    result[key.removeprefix(prefix)] = tensor
        return result


def _paged(
    layer, backend, pool, mode, positions, *, draft: bool, ctx, narrowing=None
) -> tp8.PagedCache:
    from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
        qwen4_exp_backend,
    )

    indexer = qwen4_exp_backend(backend).indexer_backend
    meta = indexer.metadata_for(mode)
    full = indexer.full_attn_backend.group_view(FULL_ATTENTION, 1)
    k, v = pool.get_kv_buffer(layer.layer_id)
    if (
        k.dtype != torch.float8_e4m3fn
        or v.dtype != k.dtype
        or k.stride(0) != 256
        or v.stride(0) != 256
    ):
        raise ValueError("Qwen4 TP8 requires FP8 E4M3 KV with 256 channels")
    pos = positions.to(torch.int64)
    if pos.ndim == 1:
        pos = pos.unsqueeze(0).expand(3, -1)
    if pos.shape[-1] > 1 and pos.stride(-1) != 1:
        pos = pos.contiguous()
    rows = pos.shape[-1]
    tree = None
    lanes = draft and indexer.tree_draft is not None and indexer.tree_draft.active
    if lanes or (not draft and rows == 16):
        from tokenspeed.runtime.layers.attention.qsa.metadata import qsa_forward_layout

        layout = qsa_forward_layout(
            ctx,
            rows,
            compressed_token_page_size=256,
            recent_page_size=64,
            compress_ratio=4,
            reset_draft_tags=None,
            block_topk=512,
        )
        nodes = layout.tree
        if nodes is None:
            raise ValueError("TP8 tree attention requires a live tree layout")
        if lanes:
            raw, rope, boundary = indexer.tree_lane_buffers(layer.layer_id)
            slots = backend.padded_write_locations(layer.attn, mode, rows)
            staging = (raw, rope, layout.logical_positions, slots)
        else:
            boundary = indexer.tree_boundary_keys(layer.layer_id, 1)
            staging = indexer.verify_staging_buffers(layer.layer_id, 1)
        tree = (
            nodes.path,
            nodes.prefix,
            layout.logical_positions,
            boundary,
            nodes.self_slots,
            nodes.width,
        )
    elif draft:
        scratch = layer.indexer.draft_scratch(1, torch.bfloat16, k.device)
        if narrowing is not None:
            narrowing.publish_accepted_prefix()
        slots = backend.padded_write_locations(layer.attn, mode, rows)
        staging = (*scratch, slots)
    else:
        staging = indexer.verify_staging_buffers(layer.layer_id, 1)
    fields = layer.indexer.cache_fields(pool)
    pitch = ((indexer.max_context_len + 255) // 256) * 64
    scores = torch.empty((max(4, rows), pitch), device=k.device, dtype=torch.float32)
    strides = (
        full.kernel_page_size,
        indexer.max_context_len,
        pos.stride(0),
        *(x.stride(0) for x in fields),
    )
    return _tp8().PagedCache(
        meta.seq_lens,
        full.page_table,
        meta.recent_block_table,
        meta.qsa_block_table,
        k.view(torch.uint8),
        v.view(torch.uint8),
        pos,
        layer.rotary_emb.cos_sin_cache,
        staging,
        fields,
        strides,
        scores,
        pitch,
        tree,
    )


class TP8Target:
    """One all-layer plan for chain and tree verification on TP8."""

    def __init__(self, model, directory: str, *, online_fp8: frozenset[str]):
        device = torch.device("cuda", torch.cuda.current_device())
        checkpoint = _Weights(directory, online_fp8=online_fp8)
        if tuple(model.mapping.attn.tp_group) != tuple(range(8)):
            raise ValueError("Qwen4 TP8 requires attention ranks in global rank order")
        self.full_attention = tuple(
            t == FULL_ATTENTION for t in model.config.layer_types
        )
        tp8 = _tp8()
        self.kernels = tp8.for_hidden_size(model.config.hidden_size)
        self.flash_next = self.kernels is tp8.flash_next
        self.block_rows = (
            self.kernels.LAYOUT.chain_block_rows if use_chain_block_fusion() else 0
        )
        self.run = self.kernels.TP8Decode(dist.group.WORLD, device, max_rows=16)
        self.final = self.kernels.pack_hc(
            checkpoint.read(f"{checkpoint.text_prefix}hyper_connection_mixer."),
            "",
            device,
            False,
        )
        self.weights = [
            self.kernels.pack_target(
                checkpoint.read(f"{checkpoint.text_prefix}layers.{i}."),
                self.run.rank,
                device,
            )
            for i in range(len(model.layers))
        ]
        self.ple_weight = None
        if not self.flash_next:
            ple = model.layers[1].ple
            lookup = ple.ple_embedding.lookup
            projection = ple.kv_proj.weight.detach()
            if (
                projection.shape != (10240, 2048)
                or projection.dtype != torch.bfloat16
                or tuple(lookup.ngram_embedding.tp_group) != tuple(range(8))
                or lookup.shared_table is not None
            ):
                raise ValueError(
                    "Qwen4 TP8 needs a sharded PLE lookup and BF16 projection"
                )
            self.ple_weight = tp8.pack_matrix(
                projection.chunk(8)[self.run.rank].contiguous()
            )
        logger.info(
            f"{self.kernels.__name__} TP8 monokernel ready: {len(self.weights)} target layers on rank {self.run.rank}"
        )

    def can_verify(self, ids, ctx) -> bool:
        return (
            ctx.forward_mode.is_decode()
            and ctx.bs == 1
            and ids is not None
            and (ids.shape in ((4,), (16,)) or (self.flash_next and ids.shape == (6,)))
        )

    def broadcast_verify(self, packed):
        if not 0 < packed.numel() <= self.run.verify_capacity:
            return False
        self.run.broadcast_verify(packed)
        return True

    def forward(self, model, ids, positions, ctx):
        ple = model.layers[1].ple
        model._start_ple_prefetch(ple, ids, ctx)
        x = self.run.reduce_embedding(model.embed_tokens(ids, reduce_results=False))
        # Only the 2048-wide chain packs PLE for overlap with layer zero.
        inputs = (
            self.ple_inputs(ple)
            if ids.numel() == 4 and self.ple_weight is not None
            else None
        )
        x = self.layer(model.layers[0], x, positions, ctx, inputs)
        x = ple(x, ids, ctx, projected_kv=inputs[2] if inputs is not None else None)
        if self.block_rows and ids.numel() == self.block_rows:
            for end in range(3, len(model.layers), 4):
                x = self._block(model.layers, x, positions, ctx, end)
        else:
            for i in range(1, len(model.layers)):
                x = self.layer(model.layers[i], x, positions, ctx)
        # The final QSA launch folds the mixer, while MTP needs the HC streams.
        return self.run.scratch.mixed[: x.shape[0]], [x]

    def ple_inputs(self, ple):
        raw = ple.local_verify_embeddings()
        projected = raw.new_empty((4, 10240))
        return raw, self.ple_weight, projected, torch.empty_like(raw)

    def _delta_state(self, layer, ctx, rows):
        backend = ctx.attn_backend.linear_attn_backend
        i = layer.layer_id
        page, _, conv, state = backend.layer_state(i)
        windows, dest, replay = backend.fused_verify_operands(
            i, layer.linear_attn.A_log.detach(), layer.linear_attn.dt_bias.detach()
        )
        tree = None
        if rows == 16:
            verify = backend.tree_verify
            tree = (verify.parent, verify.mask)
        return self.kernels.DeltaState(conv, state, page, windows, dest, replay, tree)

    def _block(self, layers, x, positions, ctx, end):
        first = max(1, end - 3)
        last = end == len(self.weights) - 1
        states = tuple(
            self._delta_state(layers[i], ctx, x.shape[0]) for i in range(first, end)
        )
        cache = _paged(
            layers[end],
            ctx.attn_backend,
            ctx.token_to_kv_pool,
            ctx.forward_mode,
            positions,
            draft=False,
            ctx=ctx,
        )
        y = torch.empty_like(x)
        self.run.block(
            x,
            y,
            self.weights[first : end + 1],
            states,
            cache,
            prepared=first > 1,
            next_layer=None if last else self.weights[end + 1],
            final_hc=self.final if last else None,
        )
        return y

    def layer(self, layer, x, positions, ctx, ple_inputs=None):
        i = layer.layer_id
        last = i == len(self.weights) - 1
        # PLE changes layer one's input. Across every later boundary the
        # producer computes the next mixer and the consumer checks its identity.
        next_hc = self.final if last else None
        if i == 0:
            next_hc = self.weights[1][0][0]
        next_layer = self.weights[i + 1] if not last and i > 0 else None
        y = x.new_empty((x.shape[0], self.run.scratch.hidden.shape[-1]))
        if self.full_attention[i]:
            cache = _paged(
                layer,
                ctx.attn_backend,
                ctx.token_to_kv_pool,
                ctx.forward_mode,
                positions,
                draft=False,
                ctx=ctx,
            )
            self.run.qsa(
                x,
                y,
                self.weights[i],
                cache,
                final_hc=self.final if last else None,
                next_hc=next_hc,
                prepared=i > 1,
                next_layer=next_layer,
            )
        else:
            # The first layer still ends before PLE. Only its post-attention
            # HC and MoE can reuse the six-row block schedules.
            first = i == 0 and self.flash_next and x.shape[0] == self.block_rows
            self.run.gdn(
                x,
                y,
                self.weights[i],
                self._delta_state(layer, ctx, x.shape[0]),
                next_hc=next_hc,
                prepared=i > 1,
                next_layer=next_layer,
                ple=ple_inputs,
                first_block=first,
            )
        return y


class TP8Draft:
    """The draft owns separate peer generations, QSA staging and embedding."""

    def __init__(self, layer, directory: str):
        self.layer = layer
        device = torch.device("cuda", torch.cuda.current_device())
        checkpoint = _Weights(directory, online_fp8=frozenset())
        tp8 = _tp8()
        self.kernels = tp8.for_hidden_size(layer.hidden_size)
        self.flash_next = self.kernels is tp8.flash_next
        self.run = self.kernels.TP8Decode(dist.group.WORLD, device, max_rows=16)

        def shard(key):
            return (
                checkpoint.read(key)[""].chunk(8)[self.run.rank].contiguous().to(device)
            )

        self.weights = self.kernels.pack_draft(
            checkpoint.read("mtp."), self.run.rank, device
        )
        self.embedding = self.run.prepare_draft_embedding(
            shard(f"{checkpoint.text_prefix}embed_tokens.weight"), self.weights
        )
        weight = shard("lm_head.weight")
        self.chain_head = None
        int8 = use_int8_draft_head()
        if int8 and not self.flash_next:
            self.head = self.run.prepare_int8_tree_head(weight)
            logger.info(f"Tree INT8 proposal head on rank {self.run.rank}")
        else:
            # Flash Next keeps BF16 for catch-up and requests outside the
            # compact sampler's top-k range. Qwen4 chains always use BF16.
            self.head = tp8.pack_matrix(weight)
            if int8:
                self.chain_head = self.run.prepare_q38_proposal(weight, self.head)
                logger.info(
                    f"Qwen3.8 5/1/6 private int8 proposal head, rank {self.run.rank}"
                )
        logger.info(
            f"{self.kernels.__name__} TP8 monokernel ready: MTP draft on rank {self.run.rank}"
        )

    def forward(self, ctx, ids, positions, hidden, processor, lm_head):
        rows = ids.numel()
        narrowing = ctx.draft_narrowing is not None
        tree = rows == 16 or (rows == 4 and not narrowing)
        if rows not in ((4, 6, 16) if narrowing else (1, 4)):
            raise ValueError("Unexpected TP8 MTP catch-up or lane count")
        cache = _paged(
            self.layer,
            ctx.attn_backend,
            ctx.token_to_kv_pool,
            ctx.forward_mode,
            positions,
            draft=True,
            narrowing=ctx.draft_narrowing,
            ctx=ctx,
        )
        gather = ctx.gather_ids if narrowing else ids
        if tree and not narrowing and cache.tree is None:
            raise ValueError("Four parallel MTP lanes require tree visibility")
        live = 1 if narrowing else rows
        logits = hidden.new_empty((live, _SHARD_COLUMNS))
        sampled_chain = not tree and (self.flash_next or not processor.do_argmax)
        token = None if tree or sampled_chain else ids.new_empty((1,), dtype=torch.long)
        y = hidden.new_empty((live, self.run.scratch.hidden.shape[-1]))
        self.run.draft(
            ids.contiguous().view(-1),
            hidden.contiguous(),
            gather.view(-1)[:1],
            y,
            self.weights,
            cache,
            self.embedding,
            self.head,
            logits.view(-1),
            token,
        )
        if ctx.draft_narrowing is not None:
            ctx.attn_backend.sparse_topk.clear_qsa()
        captured = y if ctx.capture_hidden_mode.need_capture() else None
        if sampled_chain:
            return self._sampled_output(logits, processor, lm_head, captured)
        if tree:
            # The MTP scorer can send four candidates and their normalizer
            # directly to its peers. Wider proposal pools keep the usual gather.
            shard = processor.sampled_vocab_shard(logits, lm_head)
            if (
                processor.config.vocab_size == 248320
                and shard.tp_size == 8
                and tuple(shard.tp_group) == tuple(range(8))
                and shard.softcap is None
                and shard.logit_scale in (None, 1.0)
                and logits.dtype == torch.bfloat16
            ):
                if (
                    shard.vocab_start != self.run.rank * _SHARD_COLUMNS
                    or shard.columns != _SHARD_COLUMNS
                ):
                    raise ValueError(
                        "Qwen4 TP8 requires evenly partitioned LM head shards"
                    )
                shard = replace(shard, tree_top4=self.run.tree_top4)
            return LogitsProcessorOutput(
                next_token_logits=None,
                vocab_shard=shard,
                hidden_states=captured,
            )
        return LogitsProcessorOutput(
            next_token_logits=logits,
            next_token_ids=token,
            hidden_states=captured,
        )

    def _sampled_output(self, logits, processor, lm_head, hidden=None):
        # An isolated shard must never be normalized as a full vocabulary.
        shard = None
        if processor.sampled_logits_vocab_sharded:
            shard = processor.sampled_vocab_shard(logits, lm_head)
            if (
                shard.tp_size != 8
                or tuple(shard.tp_group) != tuple(range(8))
                or shard.vocab_start != self.run.rank * _SHARD_COLUMNS
                or shard.columns != _SHARD_COLUMNS
            ):
                raise ValueError("Expected the draft head in TP8 rank order")
            logits = None
        else:
            logits = processor._finish_logits(
                logits,
                lm_head,
                None,
                None,
                local_dp_rows=None,
                require_full_vocab=True,
                is_decode=True,
            )
        return LogitsProcessorOutput(
            next_token_logits=logits, vocab_shard=shard, hidden_states=hidden
        )

    @staticmethod
    def _proposal_inputs(inputs):
        if (
            inputs is None
            or inputs.ranks != 8
            or inputs.draft_probs.shape[2] != _SHARD_COLUMNS
            or inputs.draft_probs.stride(2) != 1
            or inputs.draft_probs.dtype != torch.float32
        ):
            return None
        return inputs

    def _propose_flash_next(self, shard, inputs, step):
        # _sampled_output checked the rank order and vocabulary partition.
        x, first = shard.logits, shard.vocab_start
        if (
            shard.logit_scale not in (1.0, None)
            or shard.softcap is not None
            or x.shape != (1, _SHARD_COLUMNS)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return None
        if not 0 <= step < inputs.spec_num_tokens - 1:
            raise ValueError("Draft step has no verify column")

        from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import ppu_proposal

        if inputs.spec_num_tokens == 6:
            return ppu_proposal.exchange_candidates(
                x,
                first,
                inputs,
                step,
                self.run.peers,
                self.run.rank,
                self.run.sample_epoch,
            )
        from tokenspeed.runtime.layers.sampled_vocab_shard import gather_topk_pairs

        packet = ppu_proposal.prepare_candidates(x, first, inputs, step)
        landing = inputs.landing[: 8 * 128].view(8, 128)
        gathered = gather_topk_pairs(packet, landing, 8, shard.tp_group)
        return ppu_proposal.finish_candidates(x, first, inputs, step, gathered)

    def chain(
        self,
        inp,
        *,
        processor,
        lm_head,
        attn_backend,
        token_to_kv_pool,
        positions,
        pool_index,
        valid_lengths,
        on_window,
        sample_draft_step,
        shard_inputs,
        record_draft_samples,
    ):
        cache = _paged(
            self.layer,
            attn_backend,
            token_to_kv_pool,
            inp.forward_mode,
            positions,
            draft=True,
            ctx=None,
        )
        inputs = None
        if self.flash_next and processor.sampled_logits_vocab_sharded:
            inputs = self._proposal_inputs(shard_inputs)

        def sample(logits, step):
            output = self._sampled_output(logits, processor, lm_head)
            if inputs is not None and output.vocab_shard is not None:
                token = self._propose_flash_next(output.vocab_shard, inputs, step)
                if token is not None:
                    record_draft_samples(inputs.writes[:1], token, step=step)
                    return token
            return sample_draft_step(output, step=step)

        head = self.head
        if (
            inputs is not None
            and inp.input_num_tokens == inputs.spec_num_tokens == 6
            and self.chain_head is not None
            and processor.logit_scale in (1.0, None)
            and not processor.final_logit_softcapping
        ):
            head = self.run.bind_q38_proposal(
                self.chain_head, inputs.slots, inputs.top_k
            )
        return self.run.draft_chain(
            inp.base_model_output.contiguous().view(-1),
            inp.base_out_hidden_states.contiguous(),
            self.weights,
            cache,
            self.embedding,
            head,
            accepted=inp.accept_lengths.view(-1),
            pool_index=pool_index,
            valid_lengths=valid_lengths,
            on_prefix=attn_backend.sparse_topk.clear_qsa,
            on_window=on_window,
            sample=sample if sample_draft_step is not None else None,
        )
