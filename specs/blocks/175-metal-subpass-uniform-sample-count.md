# Block 175 — Metal: a subpass pass layout uses one sample count

Status: **COMPLETE (2026-12-08)**. Phase Review: 0 CRITICAL, 0 MAJOR; MINORs fixed
(`#[non_exhaustive]` on `TiledCapabilities`, spec wording on R1 tests, R2 scope and
message order).
Source: Block 174 "Known limits"; user request to clear the remaining Metal API
validation (`MTL_DEBUG_LAYER=1`) failures of the tiled path.
Tier: 1 (Metal). Core validation, gated on a backend capability; the HAL is unchanged.

## Problem

A Metal subpass pass is one `MTLRenderPassDescriptor`, and Metal requires every
attachment of a render pass, and the pipeline's `rasterSampleCount`, to have one sample
count (resolve textures aside). Core accepts:

- a layout whose subpasses write attachments of different sample counts (rule C-3 checks
  one subpass at a time), e.g. a 4x G-buffer subpass followed by a 1x lighting subpass;
- a subpass pipeline whose subpass writes no color and does not use depth, with any
  `multisample.count` (rule C-2 checks only written attachments).

On Vulkan both are valid: a `VkRenderPass` may mix sample counts across subpasses, and
`tiled_msaa` / Block 168 rely on it. On Metal both reach the HAL and abort under API
validation (or render undefined results without it). Metal per-sample input attachments
are deferred (Block 55), so a mixed layout has no Metal mapping today.

## Rules

### R1 — capability

`TiledCapabilities` (core, `yawgpu-core/src/adapter.rs`) gains
`uniform_sample_count: bool` — "every attachment of a subpass pass layout, and every
subpass pipeline built for it, must use one sample count". `true` on Metal, `false` on
Vulkan and Noop. The adapter (`Adapter::tiled_capabilities`) and the device
(`tiled_capabilities_for_device`) report the same value. The C struct
`YaWGPUTiledCapabilities` is unchanged (no ABI change); the FFI conversion ignores the
field.

### R2 — layout

With `uniform_sample_count`, layout validation rejects a layout whose color attachments
(all slots, defined format) and depth-stencil attachment do not all share one sample
count, with `subpass pass layout attachments must share one sample count on this
backend`. Every defined slot and the depth-stencil attachment take part, including ones no
subpass references and the Metal pass therefore never binds: the rule describes the layout,
not one pass's bindings. It runs after the subpass-count cap and before the per-subpass
rules, so a layout invalid in several ways reports this message on Metal and another one
on Vulkan; both reject it.

### R3 — pipeline

With `uniform_sample_count`, subpass render pipeline creation rejects a pipeline whose
`multisample.count` differs from the layout's sample count (the count of its color
attachments, or of its depth-stencil attachment when it has no color attachment), with
`subpass render pipeline multisample count must match the pass layout sample count on
this backend`. Without the capability, the existing C-2 rule alone applies.

### R4 — unchanged

Vulkan and Noop behave as today. Both rules are capability-gated like the existing
`max_subpasses` caps, so core validation stays one code path for every backend; the
capability states a real Metal constraint, it does not relax any rule.

## Tests

Inline, `yawgpu-core` (Noop; drive the caps through
`validate_subpass_pass_layout_descriptor_with_caps` and a matching `_with_caps` (or
caps-parameterised) helper for the pipeline rule):

- R2: a 4x/4x/1x layout with `uniform_sample_count = true` → error; with `false` → valid;
  a uniform 4x layout with depth 4x → valid; color 4x with depth 1x → error.
- R3: uniform 4x layout, subpass with no color and no depth, pipeline count 1 → error
  with the capability, valid without; pipeline count 4 → valid.
- R1: Metal true, Vulkan false, Noop false. The adapter and the device both derive their
  caps from one helper, `tiled_capabilities_for_backend(backend, max_color_attachments)`,
  so the per-backend test is on that helper, plus an adapter-equals-device check on Noop.

Real GPU (Claude): `e2e_metal_tiled` stays green under `MTL_DEBUG_LAYER=1`; a Metal e2e
asserts a mixed 4x/1x layout is rejected with the R2 message (device error, no abort);
`e2e_vulkan_tiled` (mixed layouts) stays green.

## Verification

- Noop: `cargo test -p yawgpu-core --features tiled --lib` 864 passed; `cargo test
  --workspace` and `cargo test -p yawgpu --features tiled` green.
- Metal (Apple M2) under `MTL_DEBUG_LAYER=1`: `e2e_metal_tiled` 5/5 (new
  `metal_tiled_rejects_mixed_sample_count_layout`), and a per-test sweep of every
  `e2e_metal_*` case (195) with no failure.
- Vulkan (MoltenVK, Khronos layer): `e2e_vulkan_tiled` 7/7 and the external-texture variant
  3/3 with 0 messages; `examples/tiled_msaa --verify` (4x G-buffer + 1x output) unchanged.
