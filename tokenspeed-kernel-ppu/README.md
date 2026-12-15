# TokenSpeed kernels for T-HEAD PPU

This package provides PPU implementations for sparse attention, Gated DeltaNet,
GEMM, MoE, residual mixing and sampling. The shared `tokenspeed-kernel`
package registers and selects these implementations.

Use the T-HEAD SDK image for PyTorch, Triton, TileLang and TVM FFI. The wheel
includes native sources compiled on demand with `hgcc`. See the
[PPU installation instructions](../tokenspeed-kernel/README.md#t-head-ppu-source-installation)
to install both packages from source.
