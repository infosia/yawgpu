# Block 172 — Metal: no native draw for a zero vertex, index or instance count

Status: **COMPLETE (2026-12-06)**. Phase Review: 0 CRITICAL, 0 MAJOR after one round (MAJOR-1,
the direct-draw skip disagreeing with the occlusion "did draw" bookkeeping, fixed by
following Dawn).
Source: consumer defect report (an empty mesh drawn with `drawIndexed(0, …)` aborts under
Metal API validation, `MTL_DEBUG_LAYER=1`, Apple M2).
Tier: 1 (Metal). HAL-only; `yawgpu-core` is unchanged.
Oracle: Dawn `src/dawn/native/metal/CommandBufferMTL.mm`, `Command::Draw` /
`Command::DrawIndexed`: the draw state is applied, then the native draw is skipped when
`instanceCount == 0` (direct) or `indexCount == 0 || instanceCount == 0` (indexed).

## Problem

WebGPU accepts `draw(0, …)`, `drawIndexed(0, …)` and an instance count of 0 as valid
draws that draw nothing. `encode_render_draw` (`yawgpu-hal/src/metal/encode.rs`) passes
the counts to `drawPrimitives` / `drawIndexedPrimitives` unchanged. The Metal debug layer
rejects `indexCount(0)` with a failed assertion that aborts the process. Xcode enables
API validation in a debug scheme, so an application that draws an empty mesh aborts there.

Vulkan (`vkCmdDraw` / `vkCmdDrawIndexed`) and GLES (`glDraw*Instanced`) define a zero
count as a no-op, so they are unchanged.

## Rules

### R1 — skip empty direct and indexed draws

`encode_render_draw` encodes no native draw for:

- `HalDraw::Direct` with `instance_count == 0`;
- `HalDraw::Indexed` with `index_count == 0` or `instance_count == 0`.

A direct draw with `vertex_count == 0` and a non-zero instance count is still encoded, as in
Dawn: Metal validation accepts it. The skip condition must equal the occlusion-query
"did draw" condition (`render_command_draws`): a query whose only draws are skipped takes
the zero-fill path rather than copying a visibility slot no draw wrote.

The draw state that precedes the native draw (bindings, immediates) is still encoded, and
the index buffer is still resolved, so an error that the call would return for a non-empty
draw is returned for an empty one too. Indirect draws are unchanged: their counts live in
GPU memory.

The decision is a pure function of `HalDraw`, unit-tested without a GPU.

## Verification

- Inline unit test of the predicate: each zero count, non-zero counts, indirect variants,
  and agreement with `render_command_draws` for the equivalent pass commands.
- `yawgpu/tests/e2e_metal_zero_count_draw.rs` (Claude): `drawIndexed(0, 1, …)`,
  `drawIndexed(3, 0, …)`, `draw(0, 1, …)`, `draw(3, 0, …)` followed by a real draw in the
  same pass; the pass completes, no uncaptured error, and the real draw's pixels are
  written. An occlusion query around only empty draws resolves to 0. Run under
  `MTL_DEBUG_LAYER=1`.
