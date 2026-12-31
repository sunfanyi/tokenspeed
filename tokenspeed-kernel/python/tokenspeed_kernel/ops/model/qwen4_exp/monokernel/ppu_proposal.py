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

"""Bind the shared sampling primitives to the Flash Next TP8 proposal kernels."""

from functools import partial

from tokenspeed_kernel.ops.sampling.triton.rejection import DRAFT_SAMPLE_OFFSET_SALT
from tokenspeed_kernel.ops.sampling.triton.vocab_shard_draft import (
    _vocab_shard_draft_record_kernel,
    _vocab_shard_draft_stats_kernel,
)
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _ordered_key16,
    _vocab_shard_topk_kernel,
    _vocab_topk_merge_kernel,
)
from tokenspeed_kernel_ppu.ops.monokernel import proposal as _proposal

prepare_candidates = partial(
    _proposal.prepare_candidates,
    salt=DRAFT_SAMPLE_OFFSET_SALT,
    shard_topk=_vocab_shard_topk_kernel,
    merge_topk=_vocab_topk_merge_kernel,
    draft_stats=_vocab_shard_draft_stats_kernel,
)
finish_candidates = partial(
    _proposal.finish_candidates,
    salt=DRAFT_SAMPLE_OFFSET_SALT,
    merge_topk=_vocab_topk_merge_kernel,
    draft_record=_vocab_shard_draft_record_kernel,
)
exchange_candidates = partial(
    _proposal.exchange_candidates,
    salt=DRAFT_SAMPLE_OFFSET_SALT,
    ordered_key16=_ordered_key16,
    draft_stats=_vocab_shard_draft_stats_kernel,
    draft_record=_vocab_shard_draft_record_kernel,
)
