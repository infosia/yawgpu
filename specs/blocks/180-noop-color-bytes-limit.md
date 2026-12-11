# Block 180 — Noop adapter: `maxColorAttachmentBytesPerSample` 256

Status: **COMPLETE (2026-12-12)**. Phase Review: 0 CRITICAL, 0 MAJOR; the 1 MINOR (a stale
Block 179 test paragraph) was fixed.
Source: consumer request (subscript-render), `44db6dd`. The consumer's no-GPU gate builds a
40-byte subpass pass layout on Noop. Since Block 179 that layout needs a device limit of at least
40, and the Noop adapter offers only 32, so the device request fails.
Tier: Noop (test backend). HAL-only.

## Decision

The Noop adapter reports `max_color_attachment_bytes_per_sample` = 32 × `max_color_attachments`
= **256**, for every build. This is the rule of the Vulkan HAL (`hal_limits_from_vk`). Noop has no
tile or render-target memory, so the WebGPU default of 32 is not a physical bound for it.

This makes Noop differ from Dawn's Null backend, which reports the default limits:
- Noop is yawgpu's no-GPU test backend, not a conformance surface; the CTS runs on real GPUs.
- The **device** default is unchanged (32). Validation at the default limit behaves as before;
  only a device that explicitly requests more than 32 now succeeds.

Block 179 rejected a Noop value of 40 under the `tiled` feature only. The objection was that the
limit depended on a cargo feature. The 256 rule here does not.

## Rules

R1. `NoopAdapter::limits()` sets `max_color_attachment_bytes_per_sample` to
`32 * max_color_attachments` of the same returned limits (256 with the default 8), computed with
saturating multiplication. No `cfg` gating. Every other Noop limit is unchanged.

R2. No change to Metal, Vulkan, or GLES limits, or to core validation.

## Tests

- **HAL unit (Noop).** `NoopAdapter::limits()` reports 256, and every other field equals
  `HalLimits::DEFAULT`, except `max_immediate_size` 64.
- **FFI integration (Noop).** Extend `yawgpu/tests/tiled_color_attachment_bytes.rs` (tiled) and
  the limits tests (not tiled) so that:
  - the adapter reports 256;
  - requests for 40 and for 256 each return a device with that limit;
  - a request for 257 fails;
  - with the default limit (32), the 40-byte subpass layout is rejected with the Block 179 message;
  - with the limit 40, the 40-byte subpass layout and a render pass with the same attachments are
    accepted.
- Existing Noop tests that assumed the adapter value 32 are updated to the new value; none may be
  weakened otherwise.

## Verification

- `cargo test -p yawgpu-hal --lib`
- `cargo test -p yawgpu-core --lib`
- `cargo test -p yawgpu --features tiled`
- `cargo test --workspace` (Claude)
