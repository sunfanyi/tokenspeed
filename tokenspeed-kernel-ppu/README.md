# TokenSpeed kernels for T-HEAD PPU

This package provides PPU implementations for sparse attention, Gated DeltaNet,
GEMM, MoE, residual mixing and sampling. The shared `tokenspeed-kernel`
package registers and selects these implementations.

Use the T-HEAD SDK image for PyTorch, Triton, TileLang and TVM FFI. The wheel
includes native sources compiled on demand with `hgcc`. See the
[PPU installation instructions](../tokenspeed-kernel/README.md#t-head-ppu-source-installation)
to install both packages from source.

## Greedy BF16 LM head

During greedy decode, the fused projection writes only DP-local logits
and reduces the gathered rows to argmax keys. The TP reduction compares
rounded BF16 scores and breaks ties by lowest token ID.

This path requires even-width vocabulary shards, PPU 1.5 or newer,
`hgcc` and SAIL DeepGEMM with its BF16 and ACTLIZE headers. Custom
projections, bitwise execution and full-vocabulary requests keep the
ordinary projection.
