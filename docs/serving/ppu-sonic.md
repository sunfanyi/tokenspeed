# Sonic sampling on PPU

Use `--sampling-backend sonic` to select the portable Triton sampler.
It does not support attention DP or top-k output logprobs on PPU.

Chain speculation uses rejection sampling with the recorded draft
probabilities. Tree speculation samples from the target distribution
at each node and follows the matching path.

BF16 rounding of logits and sampling parameters can affect top-k and
top-p selection. Different samplers can produce different sequences
with the same seed.
