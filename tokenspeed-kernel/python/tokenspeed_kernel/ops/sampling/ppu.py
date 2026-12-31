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

"""Tree sampling entry points for the PPU drafter."""

from functools import partial

from tokenspeed_kernel.thirdparty.sonic_sampler.ops.base import (
    NOISE_STRIDE,
    philox_gumbel,
)
from tokenspeed_kernel_ppu.ops.sampling.draft_tree import (
    tp8_finalize_tree,
    tp8_seed_tree,
    tp8_tree_plan,
)
from tokenspeed_kernel_ppu.ops.sampling.logprob_topk import (
    logprob_topk_partials,
    logprob_topk_shard_supports,
    merge_logprob_topk,
)
from tokenspeed_kernel_ppu.ops.sampling.sonic import (
    prioritize_tree_lanes,
)
from tokenspeed_kernel_ppu.ops.sampling.sonic import tree_proposal as _tree_proposal

__all__ = [
    "logprob_topk_partials",
    "logprob_topk_shard_supports",
    "merge_logprob_topk",
    "prioritize_tree_lanes",
    "tp8_finalize_tree",
    "tp8_seed_tree",
    "tp8_tree_plan",
    "tp8_tree_proposal",
    "tree_proposal",
]

# Use the target sampler's exact noise stream without importing it in the PPU package.
_propose = partial(
    _tree_proposal, noise_stride=NOISE_STRIDE.value, philox_gumbel=philox_gumbel
)
tree_proposal = partial(_propose, shared_alternatives=False)
tp8_tree_proposal = partial(_propose, shared_alternatives=True)
