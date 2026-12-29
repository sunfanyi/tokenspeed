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

"""Fixtures for multi-rank PPU tests."""

import os
import sys
from pathlib import Path

import pytest

# Running torchrun -m pytest from this directory bypasses the parent conftest.
_test_dir = str(Path(__file__).resolve().parent.parent)
if _test_dir not in sys.path:
    sys.path.insert(0, _test_dir)


@pytest.fixture(scope="session")
def qwen_tp8_device():
    """Keep one process group across Qwen graph tests in a torchrun job."""
    import torch
    import torch.distributed as dist
    from tokenspeed_kernel.platform import current_platform

    if (
        os.environ.get("LOCAL_WORLD_SIZE") != "8"
        or os.environ.get("WORLD_SIZE") != "8"
        or not torch.cuda.is_available()
        or not current_platform().is_ppu
    ):
        pytest.skip("Requires eight local PPU ranks")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", device_id=device)
    try:
        yield device
    finally:
        dist.destroy_process_group()
