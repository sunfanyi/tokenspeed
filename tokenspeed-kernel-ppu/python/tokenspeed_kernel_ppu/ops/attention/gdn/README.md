# GDN on T-HEAD PPU

## Chain verification

Value tiles sharing one query head can reuse its Q/K Gram products. These
products live only for the current verification step.

For deferred replay, convolution commits full windows at acceptance. The
next verification applies the accepted prefix while reading recurrent state.
Both implementations require BF16 and equal key and value widths of 64 or 128.

- `triton_gdn_deferred_mtp` handles 2–8 tokens. A CTA reuses one triangular
  solve across value tiles. For up to five tokens the old keys, new keys and
  queries share one product. Longer chains project queries separately on the
  same state tile. Small grids split each head across multiple CTAs. Startup
  warms all reachable layouts.
- `ppu_hgcc_gdn_deferred_mtp` handles normalized four-token chains. Automatic
  selection checks actual storage alignment and estimated resident waves
  before choosing the native kernel.

## Pipelined replay

Aligned BF16 payloads and states can use a two-stage shared-memory ring when
keys are 128-wide, values are a multiple of 64 and the window has at most
eight tokens. Each key head needs at least two value tiles. A single tile
would lower to an unsupported two-byte async copy, so it uses per-tile replay.

The SDK kernel stages value and state copies without inline L1 prefetch
assembly. Its reduction order matches per-tile replay on PPU.

## Tree verification

For BF16 input and state, keep up to 4096 state elements in a panel.
At head width 128 the V tiles of 32, 64 and 128 rows read K in panels
of 128, 64 and 32 elements. Multi-panel tiles use two pipeline stages.
The normalization loop still reduces 32 keys at a time, so a batch split
does not change the reduction order. V stays in BF16 until the final solve.

For BF16 input with FP32 state, use 16-row V tiles when the expanded
grid fits one program per compute unit. At K=V=128, a full 128-row
tile defers loading V and copying it to the replay payload until the
triangular inverse is ready. This reduces register pressure during the
four K32 products. Use one state panel at a time for a single wave.
For larger grids use two stages if the compiled kernel's occupancy
permits it without adding another wave. Warmup prepares both schedules
before graph capture. The choice uses the number of request/head pairs
and requires no device data readback.

Smaller FP32 tiles keep four warps and the original reduction order.
Shards that fit one wave at BV16 use three stages for these tiles.
On larger K=V=128 shards, 64-row tiles use two stages and strided or
multi-wave 32-row tiles use four. Other tiles keep three.
