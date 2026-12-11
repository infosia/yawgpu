# Block 179 — Color bytes per sample: Metal GPU family as Dawn, and subpass pass layouts

Status: **COMPLETE (2026-12-11)**. Phase Review: 0 CRITICAL, 0 MAJOR; the 2 MINORs were fixed
in this spec (the FFI test scope and the iOS note in Known limits).
Source: consumer request (subscript-render): a five-attachment native pass costs 40 bytes per
sample and runs, while the same attachments in a render pass fail the
`maxColorAttachmentBytesPerSample` check. The request also reports that the Metal adapter limit
is 32 on every Apple GPU.
Tier: 1 (Metal) for R1–R2; tier-independent core for R3.
Oracle: Dawn `src/dawn/native/metal/PhysicalDeviceMTL.mm`: `GetMTLGPUFamily`, the `kMTLLimits`
table, and `InitializeSupportedLimitsImpl`.

## Findings

- On Apple M2 at `3cea057`, the yawgpu **adapter** limit `maxColorAttachmentBytesPerSample` is
  **64**, and the **device** limit is 32. The device limit is 32 because the device did not
  request more, as WebGPU requires. The consumer read the device limit.
- Dawn reports 128 on the same M2. Dawn's `GetMTLGPUFamily` checks `MTLGPUFamilyMac2` first on
  macOS and reads the Mac2 column of `kMTLLimits`. yawgpu's `MetalAdapter::gpu_family`
  (`yawgpu-hal/src/metal/mod.rs`) checks Apple9…Apple1 first, so an Apple-silicon Mac reads the
  Apple8 column. The table values are the same as Dawn's.
- Dawn's `kMTLLimits` gives `maxTotalRenderTargetSize` 64 for Apple4 to Apple9, and 128 for
  Mac1 and Mac2. iOS (A15 = Apple8) gets 64 in Dawn and in yawgpu.
- `begin_subpass_render_pass` and `yawgpuDeviceCreateSubpassPassLayout` do not check color bytes
  per sample. On Metal, a subpass pass is one `MTLRenderCommandEncoder` whose descriptor binds
  **every** pass-level color attachment for the whole pass. Metal's
  `maxTotalRenderTargetSize` therefore bounds the pass-level total, not the attachments of one
  subpass.

## Rules

R1. **Family selection as Dawn.** `MetalAdapter::gpu_family` returns the family that Dawn's
`GetMTLGPUFamily` returns:
- on macOS, `Mac2` first when `supportsFamily(Mac2)`;
- then Apple9 → Apple1;
- then `Mac1`.

On iOS there is no `Mac2` check. The `MetalDeviceLimits` table is unchanged. On Apple M2 the
adapter then reports:
- `maxColorAttachmentBytesPerSample` 128;
- `minUniformBufferOffsetAlignment` and `minStorageBufferOffsetAlignment` 256 (from 4).

Both match Dawn.

R2. **"Apple GPU" is a vendor property, not the table family.** Dawn uses
`gpu_info::IsApple(vendorId)` for `maxInterStageShaderVariables` and for its Apple-specific
workarounds. yawgpu currently uses `gpu_family().is_apple()` at two sites:
- the inter-stage limit in `limits()`;
- `HalShaderWorkarounds::for_metal(..)` in device creation.

Both sites use one helper instead: `MetalAdapter::is_apple_gpu()`. It is true when the device
supports any of `MTLGPUFamily::Apple1`…`Apple9`, and false otherwise (for example Intel or AMD
Macs). After R1, on M2:
- `maxInterStageShaderVariables` stays 31 (`min(32, 124 / 4)` from the Mac2 column, as Dawn);
- the shader workaround flags are unchanged.

`MetalGpuFamily::is_apple` may stay for tests, or be removed if unused.

R3. **Subpass pass layout color bytes.** `yawgpuDeviceCreateSubpassPassLayout` rejects a layout
when the sum of the color-attachment byte costs is greater than the device's
`maxColorAttachmentBytesPerSample`. The sum runs over **all** pass-level color attachments, in
slot order, and uses the existing alignment-aware `color_attachment_bytes_per_sample`
(`yawgpu-core/src/render_pipeline.rs`):
- overflow is an error: `subpass pass layout color attachment byte count overflows`;
- over the limit: `subpass pass layout color attachment bytes per sample exceed the device
  limit`.

The check runs in `validate_subpass_pass_layout_descriptor`, which has the device. It is
tier-independent: it is the same on Noop, Metal, Vulkan, and GLES. A layout that fails is an
error layout, so the pass and pipelines created from it fail as for any error layout.

R4. No change to render pass, render bundle, or render pipeline validation, or to the Vulkan
and GLES limits.

## Tests

- **HAL (pure, no device).** A unit test for the family-selection decision. Factor the decision
  into a pure function of (`is_macos`, a `supportsFamily` predicate), and test:
  - an Apple-silicon Mac (Mac2 + Apple1..8) → Mac2;
  - an Intel Mac (Mac2 only) → Mac2;
  - an iOS A15 (Apple1..8) → Apple8;
  - none → Mac1.

  Also test `is_apple_gpu`'s decision the same way.
- **HAL (real Metal, `#[ignore]`).** The existing Metal limits test, or a new one, asserts on
  this M2:
  - `max_color_attachment_bytes_per_sample == 128`;
  - `max_inter_stage_shader_variables == 31`.

  Claude runs it.
- **Core.** Unit tests on `validate_subpass_pass_layout_descriptor` (or its `_with_caps`
  variant extended with a limit argument):
  - 5 attachments `rgba8unorm`, `rgba16float` × 3, `rgba8unorm` (40 bytes) are rejected with
    limit 32 and accepted with limit 40;
  - an empty color table passes;
  - the error text is exact.
- **FFI integration (Noop, `yawgpu/tests/tiled_color_attachment_bytes.rs`, `tiled` feature).**
  The Noop adapter reports the default limits (32), as Dawn's Null backend does, so a Noop device
  cannot request 40. The test uses the default limit:
  - a 32-byte set (`rgba8unorm` + `rgba16float` × 3) is accepted by the layout and by a render
    pass;
  - the 40-byte five-attachment set is rejected by both paths, each with its own message.

  The accept case at 40 is covered by the core unit test (`noop_device_with_limits`) and, on real
  hardware, by the M2 adapter limit of 128.

## Known limits

- The consumer asked for 128 on Apple7 and later on all platforms. Dawn's table gives 64 for
  Apple4–Apple9. yawgpu follows Dawn, so iOS A14+ reports 64. A 40-byte layout fits.
- R3 checks the pass-level total, not each subpass, because Metal binds every attachment of the
  pass at once. On Vulkan this is stricter than the hardware needs, by design: one portable rule.
- R2 is a family check, not Dawn's PCI vendor check. On macOS the two agree: Apple-silicon Macs
  pass, and Intel and AMD Macs do not. On iOS, Dawn's `GetDevicePCIInfo` returns vendor 0, so
  Dawn treats iOS GPUs as not Apple. It then uses `maxFragmentInputs - 4` for the inter-stage
  limit, sets `DisableDemoteToHelper`, and uses subgroup sizes 4..64. yawgpu treats iOS GPUs as
  Apple GPUs, as it did before this block. This is a deliberate difference from Dawn on iOS.
- Consumers that use more than 32 bytes must request the limit at device creation, as for a
  render pass.

## Verification

- `cargo test -p yawgpu-core --features tiled --lib`
- `cargo test -p yawgpu-hal --features metal --lib`
- `cargo test -p yawgpu --features tiled` (the new integration test)
- Claude: the ignored Metal limits test on M2, `device_info` on M2 (adapter 128), and a Phase
  Review.
