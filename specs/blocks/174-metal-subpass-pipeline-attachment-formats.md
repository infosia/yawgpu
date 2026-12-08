# Block 174 — Metal: a subpass pipeline declares every attachment format of its pass

Status: **COMPLETE (2026-12-08)**. Phase Review: 0 CRITICAL; one MAJOR (a pipeline's
depth-stencil state was never checked against its subpass, a pre-existing gap of the same
class) fixed by R4; MINORs fixed (debug-layer run command, unit-test gaps) or recorded under
Known limits.
Source: found while verifying Block 173: `examples/tiled_deferred` and all three
`e2e_metal_tiled` tests abort under Metal API validation (`MTL_DEBUG_LAYER=1`, Apple M2)
in `-[MTLDebugRenderCommandEncoder setRenderPipelineState:]`:
"For color attachment 2, the render pipeline's pixelFormat (MTLPixelFormatInvalid) does
not match the framebuffer's pixelFormat (MTLPixelFormatRGBA8Unorm)". Xcode enables API
validation in a debug scheme, so a tiled application aborts there.
Tier: 1 (Metal). Core HAL-descriptor conversion only; Vulkan and the HAL are unchanged.

## Problem

A Metal subpass pass is one `MTLRenderPassDescriptor`
(`subpass_render_pass_descriptor`, `yawgpu-hal/src/metal/encode.rs`) that binds:

- every color slot in the union of `color_attachment_indices` over **all** subpasses
  (`subpass_color_attachment_indices`);
- the depth-stencil attachment when the layout has one and **any** subpass has
  `uses_depth_stencil`.

Metal requires each pipeline set in the encoder to declare the pixel format of every
attachment bound in the pass (color, depth, stencil). `hal_subpass_render_pipeline_descriptor`
(`yawgpu-core/src/render_pipeline.rs`) declares on Metal only the slots this subpass
writes plus its input-attachment source slots, and a depth-stencil state only when the
WebGPU descriptor has one. A G-buffer subpass therefore leaves the lighting output slot
`Invalid`, and a subpass that does not use depth leaves the depth format `Invalid` while
another subpass binds it.

## Rules (Metal backend only)

### R1 — color

The HAL color targets of a subpass pipeline cover every slot in the pass's color union
(union over all subpasses of the layout of `color_attachment_indices`, plus this
subpass's input-attachment source color slots as today). A slot this subpass writes keeps
its target state as today. Any other slot in that set gets
`{ format: layout format of the slot, blend: None, write_mask: 0 }`. Slots outside the
set stay `None`.

### R2 — depth-stencil

When the layout has a depth-stencil attachment, some subpass of the layout has
`uses_depth_stencil`, and the pipeline's descriptor has no depth-stencil state, the HAL
descriptor gets a depth-stencil state that does nothing:
`format` = the layout's depth-stencil format, `depth_write_enabled = false`,
`depth_compare = Always`, both stencil faces `compare = Always`, all ops `Keep`,
`stencil_read_mask = 0`, `stencil_write_mask = 0`, depth bias 0, slope scale 0, clamp 0.
(The Metal HAL already sets a depth-stencil state object with every pipeline, so no
depth test set by an earlier subpass carries over; R2 only adds the pixel formats.)

A pipeline whose descriptor has a depth-stencil state is unchanged.

### R4 — core: a pipeline's depth-stencil state agrees with its subpass (all backends)

`yawgpuDeviceCreateSubpassRenderPipeline` validation (identical on every backend) rejects
a pipeline whose descriptor has a depth-stencil state when:

- its subpass does not have `uses_depth_stencil` (message: `subpass render pipeline
  depthStencil requires a subpass that uses the depth-stencil attachment`), or
- its format differs from the layout's depth-stencil attachment format (message:
  `subpass render pipeline depthStencil format must match the pass layout depth-stencil
  attachment format`).

This is WebGPU render-pass compatibility (the pipeline's `depthStencil.format` equals the
pass's depth-stencil format) applied per subpass. Without it a pipeline can declare a
depth format the Metal pass does not bind, or a different one (Metal API validation
aborts), or depth-test on Metal in a subpass that has no depth attachment on Vulkan. A
subpass that uses depth may still omit the depth-stencil state (R2 covers Metal).

### R3 — unchanged

Vulkan (and any non-Metal backend) gets the same HAL descriptor as today. Apart from R4,
core validation is unchanged.

## Known limits (Metal)

- Sample counts: layout and pipeline rules check sample counts within one subpass only.
  Metal binds every subpass's attachments in one pass descriptor, so a layout that mixes
  sample counts across subpasses, or a subpass pipeline with no color writes and no depth
  whose `multisample.count` differs from the pass, still fails Metal API validation.
  Not addressed here.
- A fragment output at a location whose slot this subpass does not write now meets a real
  pixel format (write mask 0) instead of `Invalid`; an output type that does not fit that
  format (float into an integer slot) is unverified on hardware.

## Tests

Inline unit tests (`yawgpu-core/src/render_pipeline.rs`, next to
`hal_subpass_render_pipeline_descriptor_fills_metal_input_color_targets`):

- a two-subpass layout (subpass 0 writes 0 and 1, subpass 1 reads 0 and 1 and writes 2):
  the subpass-0 pipeline on Metal has 3 color targets, slot 2 = layout format with
  write mask 0; the subpass-1 pipeline has slots 0 and 1 with layout format and write
  mask 0, slot 2 as written;
- the same layout on Vulkan: unchanged from today (no filler slots);
- depth used by subpass 0 only: the subpass-1 pipeline (no depth-stencil state) on Metal
  gets the R2 state with the layout's depth format; on Vulkan it stays `None`; the
  subpass-0 pipeline with its own depth-stencil state keeps it;
- a layout with a depth attachment no subpass uses: no depth-stencil state is added;
- flat (globally indexed) targets on Metal: a user target at a slot this subpass does not
  write, with a different format or a non-zero write mask, becomes the layout format with
  write mask 0;
- R2 with a Depth24PlusStencil8 layout and with a Stencil8 layout: the format reaches the
  HAL descriptor;
- R4: depth-stencil state in a subpass without `uses_depth_stencil` → error; format
  different from the layout's → error; matching format in a depth subpass → valid; no
  depth-stencil state in a depth subpass → valid.

Real GPU (Claude): `e2e_metal_tiled` (all tests) and `examples/tiled_deferred --verify`
pass under `MTL_DEBUG_LAYER=1`; a new e2e covers a depth attachment used only by
subpass 0 under the debug layer.

## Verification

- Noop: `cargo test -p yawgpu-core --features tiled --lib` 859 passed;
  `cargo test -p yawgpu --features tiled` and `cargo test --workspace` green.
- Metal (Apple M2) under `MTL_DEBUG_LAYER=1`: `e2e_metal_tiled` 4/4 (new
  `metal_tiled_depth_used_only_by_first_subpass`), `e2e_metal_tiled_external_texture` 3/3,
  `examples/tiled_deferred --verify` in all three Block 173 modes, center pixel
  (110, 109, 109, 255). Before the fix every one of these aborted in
  `setRenderPipelineState:`.
- Vulkan (MoltenVK, `VK_LAYER_KHRONOS_validation`): `e2e_vulkan_tiled` 7/7,
  `e2e_vulkan_tiled_external_texture` 3/3, the example in all three modes; 0 validation
  messages.
