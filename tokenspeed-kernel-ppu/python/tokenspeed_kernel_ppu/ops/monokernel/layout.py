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

"""Static per-rank geometry for the two Qwen TP8 implementations."""

from dataclasses import dataclass

# Peer mailboxes use 64-bit words. Each new generation must fit even when
# all 16 tree rows and eight ranks are active.
VERIFY_EPOCH_WORDS = 16 * 8
VERIFY_SYNC_WORDS = 512
TREE_TOP4_ROW_WORDS = 8 * 8 * 8


@dataclass(frozen=True)
class QwenLayout:
    hidden: int
    hc_rank: int
    query_heads: int
    value_heads: int
    qkv_width: int
    ple_epochs: int
    proposal_words: int
    chain_block_rows: int

    @property
    def value_channels(self):
        return self.value_heads * 128

    @property
    def conv_channels(self):
        return 2 * 256 + self.value_channels

    @property
    def replay_width(self):
        return 256 + self.value_channels + 2 * self.value_heads

    @property
    def draft_max(self):
        # Three TP exchanges, each with up to 16 rows of BF16 pairs.
        return 3 * 8 * 16 * (self.hidden // 2)

    @property
    def verify_max(self):
        return self.draft_max + 8

    @property
    def verify_sync(self):
        return self.verify_max + 2 * VERIFY_EPOCH_WORDS

    @property
    def embedding(self):
        return self.verify_sync + 2 * VERIFY_SYNC_WORDS

    @property
    def ple(self):
        return self.embedding + 2 * 8 * 16 * (self.hidden // 2)

    @property
    def tree_top4(self):
        return self.ple + 2 * (32768 + 20480)

    @property
    def sample(self):
        return self.tree_top4 + 2 * 4 * TREE_TOP4_ROW_WORDS

    @property
    def peer_words(self):
        return self.sample + 2 * self.proposal_words


QWEN4 = QwenLayout(
    hidden=2048,
    hc_rank=256,
    query_heads=2,
    value_heads=4,
    qkv_width=1664,
    ple_epochs=10,
    proposal_words=0,
    chain_block_rows=4,
)
QWEN38 = QwenLayout(
    hidden=2560,
    hc_rank=320,
    query_heads=3,
    value_heads=6,
    qkv_width=2048,
    ple_epochs=0,
    proposal_words=8 * 128,
    chain_block_rows=6,
)
