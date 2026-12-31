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

"""Exercise the TP8Target scheduler with observable CPU cache writes."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


class _CPUDecode:
    """Stand in for TP8 IPC and device launches. Each layer adds its own weight."""

    rank = 0

    def __init__(self, group, device, *, max_rows):
        self.scratch = SimpleNamespace(
            hidden=torch.empty(max_rows, 1), mixed=torch.empty(max_rows, 1)
        )
        self.pending = None
        self.blocks = 0
        self.first_blocks = 0

    @staticmethod
    def reduce_embedding(x):
        return x

    def _apply(self, x, y, packed, states, cache, prepared, next_layer, final_hc):
        if self.pending is None:
            assert not prepared
        else:
            activation, weight = self.pending
            assert prepared and activation is x and weight is packed[0]
        self.pending = None if next_layer is None else (y, next_layer)
        if cache is not None:
            assert (final_hc is None) != (next_layer is None)
        y.copy_(x)
        for weight, state in zip(packed[: len(states)], states, strict=True):
            assert (state.tree is not None) == (len(x) == 16)
            y.add_(weight[0][0])
            state.replay.copy_(y)
        if cache is not None:
            y.add_(packed[-1][0][0])
            cache.copy_(y)
        if final_hc is not None:
            self.scratch.mixed[: len(y)].copy_(y * final_hc)

    def gdn(
        self,
        x,
        y,
        weight,
        state,
        *,
        prepared,
        next_layer,
        next_hc,
        ple,
        first_block=False,
    ):
        if first_block:
            assert not prepared and next_layer is None and len(x) == 6
            self.first_blocks += 1
        self._apply(x, y, (weight,), (state,), None, prepared, next_layer, None)

    def qsa(self, x, y, weight, cache, *, prepared, next_layer, next_hc, final_hc):
        self._apply(x, y, (weight,), (), cache, prepared, next_layer, final_hc)

    def block(self, x, y, packed, states, cache, *, prepared, next_layer, final_hc):
        assert len(states) == (3 if prepared else 2)
        assert len(packed) == len(states) + 1
        self.blocks += 1
        self._apply(x, y, packed, states, cache, prepared, next_layer, final_hc)


class _PLE:
    def __init__(self, group, rows):
        self.ple_embedding = SimpleNamespace(
            lookup=SimpleNamespace(ngram_embedding=group, shared_table=None)
        )
        self.kv_proj = torch.nn.Linear(
            2048, 10240, bias=False, dtype=torch.bfloat16, device="meta"
        )
        self.rows = rows

    def local_verify_embeddings(self):
        return torch.zeros(self.rows, 2048)

    def __call__(self, x, ids, ctx, *, projected_kv):
        # Make the layer-zero boundary visible in all subsequent outputs.
        return x * 3


def _target(monkeypatch, tmp_path, width, n, rows):
    from tokenspeed.runtime.models import qwen4_tp8 as tp

    # Real index reader, with a scalar weight representing each packed layer.
    weights = {
        f"model.language_model.layers.{i}.value": torch.tensor([i + 1])
        for i in range(n)
    }
    weights["model.language_model.embed_tokens.weight"] = torch.tensor([0])
    weights["model.language_model.hyper_connection_mixer.value"] = torch.tensor([2])
    shard = "sample.safetensors"
    save_file(weights, str(tmp_path / shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, shard)})
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp4"}})
    )
    group = SimpleNamespace(tp_group=tuple(range(8)))
    linear = SimpleNamespace(A_log=torch.ones(1), dt_bias=torch.zeros(1))
    layers = [SimpleNamespace(layer_id=i, linear_attn=linear) for i in range(n)]
    layers[1].ple = _PLE(group, rows)
    layout = ["linear_attention"] * 3 + [tp.FULL_ATTENTION]
    model = SimpleNamespace(
        layers=layers,
        mapping=SimpleNamespace(attn=group),
        config=SimpleNamespace(hidden_size=width, layer_types=layout * (n // 4)),
        embed_tokens=lambda ids, reduce_results: ids[:, None].float(),
        _start_ple_prefetch=lambda ple, ids, ctx: None,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    api = SimpleNamespace(
        __name__="mock_tp8",
        LAYOUT=SimpleNamespace(chain_block_rows={2048: 4, 2560: 6}[width]),
        TP8Decode=_CPUDecode,
        DeltaState=lambda conv, state, page, windows, dest, replay, tree: (
            SimpleNamespace(replay=replay, tree=tree)
        ),
        pack_target=lambda w, rank, device: ((w["value"],),),
        pack_hc=lambda w, *args: w["value"],
    )
    interface = SimpleNamespace(
        for_hidden_size=lambda hidden: api,
        flash_next=api if width == 2560 else None,
        pack_matrix=lambda t: t,
    )
    monkeypatch.setattr(tp, "_tp8", lambda: interface)
    monkeypatch.setattr(
        tp, "_paged", lambda layer, backend, pool, *a, **kw: pool[layer.layer_id]
    )
    return tp.TP8Target(model, str(tmp_path), online_fp8=frozenset()), model


@pytest.mark.parametrize(
    "width,n,rows,setting,blocks",
    [
        (2048, 40, 4, "1", 10),
        (2560, 48, 6, "1", 12),
        (2048, 40, 4, None, 0),
        (2560, 48, 4, "1", 0),
        (2048, 40, 16, "1", 0),
        (2560, 48, 16, "1", 0),
    ],
)
def test_chain_block_dispatch(monkeypatch, tmp_path, width, n, rows, setting, blocks):
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    flag = "TOKENSPEED_PPU_CHAIN_BLOCK_FUSION"
    if setting is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, setting)
    plan, model = _target(monkeypatch, tmp_path, width, n, rows)
    ids = torch.arange(rows)
    writes = torch.full((n, rows, 1), float("nan"))
    backend = SimpleNamespace(
        layer_state=lambda i: (ids, None, ids, ids),
        fused_verify_operands=lambda i, a, b: (ids, ids, writes[i]),
        tree_verify=SimpleNamespace(parent=ids, mask=ids),
    )
    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(linear_attn_backend=backend),
        token_to_kv_pool=writes,
        forward_mode=ForwardMode.DECODE,
        bs=1,
    )
    assert plan.can_verify(ids, ctx)
    assert not plan.can_verify(ids[:1], ctx)
    assert plan.can_verify(torch.arange(6), ctx) == (width == 2560)
    assert not plan.can_verify(
        ids, SimpleNamespace(forward_mode=ForwardMode.DECODE, bs=2)
    )
    assert not plan.can_verify(
        ids, SimpleNamespace(forward_mode=ForwardMode.EXTEND, bs=1)
    )
    mixed, (hidden,) = plan.forward(model, ids, ids, ctx)
    assert plan.run.blocks == blocks
    assert plan.run.first_blocks == int(blocks > 0 and rows == 6)
    expected = ids[:, None].float() + 1
    torch.testing.assert_close(writes[0], expected)
    expected *= 3
    for i in range(1, n):
        expected += i + 1
        torch.testing.assert_close(writes[i], expected)
    torch.testing.assert_close(hidden, expected)
    torch.testing.assert_close(mixed, expected * 2)


def test_invalid_chain_block_setting(monkeypatch):
    from tokenspeed.runtime.configs.qwen4_ppu_monokernel import use_chain_block_fusion

    monkeypatch.setenv("TOKENSPEED_PPU_CHAIN_BLOCK_FUSION", "2")
    with pytest.raises(ValueError, match="TOKENSPEED_PPU_CHAIN_BLOCK_FUSION"):
        use_chain_block_fusion()


@pytest.mark.parametrize(
    "hidden,chain_rows,heads,channels,payload",
    [(2048, 4, 4, 1024, 776), (2560, 6, 6, 1280, 1036)],
)
def test_shared_chain_state_layout(hidden, chain_rows, heads, channels, payload):
    pytest.importorskip("tokenspeed_kernel_ppu")
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import tp8

    plan = tp8.for_hidden_size(hidden)
    assert plan.LAYOUT.chain_block_rows == chain_rows
    scratch = plan.allocate_scratch("meta", chain_rows)
    assert scratch.normal.shape == (chain_rows, 4 * hidden)
    state = plan.DeltaState.allocate("cpu", state_dtype=torch.bfloat16)
    assert state.state.shape == (1, heads, 128, 128)
    assert state.conv.shape == (1, channels, 3)
    state = state._replace(
        windows=state.conv.new_empty(chain_rows, channels, 3),
        destinations=torch.arange(chain_rows, dtype=torch.int32),
        replay=state.conv.new_empty(chain_rows, payload),
    )
    strides = state.kernel_args(chain_rows)[6]
    assert strides == (3 * channels, 3, 1, 3 * channels, payload, heads * 128 * 128)
    with pytest.raises(ValueError, match="ReplaySSM"):
        state._replace(replay=state.replay[:, :-1]).kernel_args(chain_rows)


def test_unknown_tp8_width_fails_before_packing():
    pytest.importorskip("tokenspeed_kernel_ppu")
    from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import tp8

    with pytest.raises(ValueError, match="hidden size"):
        tp8.for_hidden_size(3072)
