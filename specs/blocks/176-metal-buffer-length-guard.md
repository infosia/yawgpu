# Block 176 — Metal: no `newBufferWithLength` call past `maxBufferLength`

Status: **COMPLETE (2026-12-08)**. Phase Review: 0 CRITICAL, 0 MAJOR; MINORs recorded under
Known limits.
Source: per-test `MTL_DEBUG_LAYER=1` sweep of the Metal HAL ignored tests (2026-12-08):
`metal::device::tests::metal_device_oversized_allocations_return_out_of_memory` aborts in
`-[MTLDebugDevice newBufferWithLength:options:]` ("length 0xffffffffffffffff must not exceed
9093 MB"). The e2e sweep (194 cases) was otherwise clean.
Tier: 1 (Metal). HAL-only.
Oracle: Dawn `src/dawn/native/metal/BufferMTL.mm` `Buffer::Initialize`: the allocation size
is aligned (overflow-checked), then `if (currentSize > maxBufferSize)` returns an
OutOfMemory error before `newBufferWithLength` is called.

## Problem

`MetalDevice::create_buffer` (`yawgpu-hal/src/metal/device.rs`) passes the requested size
straight to `newBufferWithLength:options:` and maps a nil result to
`HalError::OutOfMemory`. Metal returns nil only without API validation; with it, a length
above `MTLDevice.maxBufferLength` is an assertion that aborts the process. Core rejects
`size > maxBufferSize` (= `maxBufferLength`) first, so the public API does not reach it,
but the HAL contract ("oversized allocation → `OutOfMemory`") is only true without the
debug layer, and any internal caller that sizes a buffer itself is unguarded.

## Rules

R1. Every Metal HAL `newBufferWithLength:options:` call site whose length is not a small
constant checks `length > device.maxBufferLength()` first and returns
`HalError::OutOfMemory { backend, resource }` (the call site's existing resource name)
without calling Metal. `create_buffer` checks the allocated size (after its 1-byte
minimum), and the `u64` → `usize` conversion failing is the same error.

R2. Share the check in one helper (e.g. `fn checked_buffer_length(device, size, resource)
-> Result<usize, HalError>`) in the Metal module, used by `create_buffer` and the other
call sites (`encode.rs`, `query_set.rs`); constant-size sites (1, 16 bytes) need not use it.

## Tests

- Inline unit test for the helper's pure decision (size vs an explicit max, including
  `u64::MAX`, max, max + 1, 0) without a device.
- The existing ignored real-Metal test passes under `MTL_DEBUG_LAYER=1` (Claude runs it).

## Known limits

- A lazy clear of a valid but large non-renderable texture sizes one staging buffer for the
  whole clear range (`bytes_per_image × image_count`, `encode_texture_clear_blit`). Past
  `maxBufferLength` it now returns `OutOfMemory` (before: a debug-layer abort) instead of
  being split into smaller copies. Splitting is not done here.
- yawgpu does not round buffer allocations up as Dawn does; the guard checks the exact length
  passed to Metal, so any future rounding must happen before the guard.

## Verification

- `cargo test -p yawgpu-hal --features metal --lib` green (new boundary test).
- Per-test `MTL_DEBUG_LAYER=1` sweep of the Metal HAL ignored tests: 77/77, including
  `metal_device_oversized_allocations_return_out_of_memory` (buffer and texture halves),
  which aborted before.
