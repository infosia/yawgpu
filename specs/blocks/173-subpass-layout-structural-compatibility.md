# Block 173 — Subpass pipeline compatibility by pass-layout content

Status: **COMPLETE (2026-12-08)**. Phase Review: 0 CRITICAL, 0 MAJOR; four MINORs fixed
(example env-flag parsing, shim-copy comment, stale Block 55 open question, stray output
image).
Source: consumer request (a renderer that recreates its frame plan, and with it the
subpass pass layouts, on resize, while keeping its subpass pipelines for the life of
the device).
Tier: 1 (Metal, Vulkan). Core-only; `yawgpu-hal` is unchanged.
Oracle: WebGPU "render pass compatible" (a pipeline is compatible with every pass whose
attachment formats and sample count match) and Vulkan "Render Pass Compatibility"
(structural, not by object).

## Problem

`validate_subpass_pipeline_compatible` (`yawgpu-core/src/subpass.rs`) compares the
pipeline's pass layout with the pass's pass layout by `SubpassPassLayout::same`
(`Arc::ptr_eq`). A second `YaWGPUSubpassPassLayout` created from an equal descriptor is
therefore incompatible, and every draw after `setPipeline` records
`subpass render pipeline is not compatible with the active subpass`.

Both backends already derive everything from the layout *content*:

- Vulkan builds the pipeline's `VkRenderPass` with
  `create_subpass_render_pass_for_layout(HalSubpassPassLayout)` and the pass's own
  `VkRenderPass` at encode time from the same content, so equal content is
  Vulkan-render-pass-compatible.
- Metal builds the pipeline from the layout descriptor (attachment formats, color-slot
  map from the input-attachment mapping); nothing refers to the layout object.

## Rules

### R1 — compatibility is structural

A subpass render pipeline created for `(layoutA, i)` is compatible with the active
subpass `j` of a pass begun with `layoutB` iff `i == j` and `layoutA` and `layoutB`
have equal content:

1. color attachments: count, and each slot's format and sample count (an `Undefined`
   slot compares like any other format);
2. depth-stencil attachment: presence, format, sample count;
3. subpasses: count, and per subpass the color attachment indices (order significant),
   `uses_depth_stencil`, and the input attachments (count, order, and each
   `group`, `binding`, `source_subpass`, `source_attachment`);
4. dependencies: count, order, and each `src_subpass`, `dst_subpass`,
   `dependency_type`, `by_region`.

Labels and the FFI conversion error do not take part. Identical objects are
trivially compatible. An error layout is compatible only with itself (an error
layout already yields error pipelines and error passes, which are rejected before
this check; the rule only keeps the comparison total).

Order is compared as given (no canonicalization), matching Vulkan, where attachment
references and dependencies are positional.

### R2 — the pipeline does not depend on the creating layout handle staying alive

A pipeline keeps what it needs for R1 for its own lifetime, so releasing the layout
handle that created it (`yawgpuSubpassPassLayoutRelease`) does not affect later
compatibility checks. (The pipeline already holds an `Arc` to the layout; this rule
records the contract and is covered by a test.)

## API

`yawgpu-core`:

- `SubpassPassLayout::is_compatible_with(&self, other: &SubpassPassLayout) -> bool` —
  R1. `#[must_use]`, doc comment, inline unit test.
- `validate_subpass_pipeline_compatible` uses `is_compatible_with` instead of `same`.
- `SubpassPassLayout::same` stays (identity) for any remaining identity use.

No C ABI change.

## Tests

Inline (`yawgpu-core/src/subpass.rs`, Noop, `tiled` feature):

- `is_compatible_with`: same object → true; equal descriptor, distinct object → true;
  one test per R1 item differing → false: a color format, a color sample count, the
  depth-stencil format, depth presence, a subpass color attachment index,
  `uses_depth_stencil`, an input attachment field, a dependency field, subpass count;
  error layout vs equal-content valid layout → false.
- Pass with a second, content-equal layout: pipelines for subpass 0 and 1 created
  from layout A, pass begun with layout B, draw in both subpasses → finish succeeds.
- Same, with layout A dropped (all handles) after pipeline creation → succeeds.
- Pass with layout B differing in each of: a color format, the depth format, a color
  attachment index, an input attachment, a dependency → the existing
  `subpass render pipeline is not compatible with the active subpass` error.
- Subpass-0 pipeline used in subpass 1 of a content-equal layout → same error.

Real GPU (Claude): `examples/tiled_deferred` gains an opt-in second-layout mode
(`SECOND_LAYOUT=1`, optionally `RELEASE_FIRST=1`); `--verify` exits 0 with center
pixel (110, 109, 109, 255) on Metal (`metal,tiled`) and Vulkan (`vulkan,tiled`).

## Spec text updated

`55-tiled-rendering.md` B4/T15: "the SAME layout" becomes "a layout with equal
content (Block 173)".

## Verification

- Noop: `cargo test -p yawgpu-core --features tiled --lib` 853 passed;
  `cargo test -p yawgpu --features tiled` 498 passed; `cargo test --workspace` 1544 passed.
- Metal (Apple M2, `metal,tiled`): `tiled_deferred --verify` default, `SECOND_LAYOUT=1`,
  and `SECOND_LAYOUT=1 RELEASE_FIRST=1` each exit 0 with center pixel (110, 109, 109, 255).
- Vulkan (MoltenVK, `vulkan,tiled`, `VK_LAYER_KHRONOS_validation`): the same three runs
  exit 0 with the same pixel and 0 validation messages.
- Under `MTL_DEBUG_LAYER=1` all three Metal runs, the default one included, abort in
  `setRenderPipelineState:` (a subpass pipeline leaves the color formats of slots it
  neither writes nor reads `Invalid`); that defect predates this block and is tracked
  separately.
