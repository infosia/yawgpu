# Block 178 — bindgen: header macros without the clang macro fallback

Status: **COMPLETE (2026-12-09)**. Phase Review: 0 CRITICAL, 0 MAJOR; MINORs recorded under
Known limits.
Source: subscript-render defect report (iOS mobile phase, step 1):
`cargo build -p yawgpu --release --features metal --target aarch64-apple-ios` fails with
5 errors because `native::WGPUFeatureName_ImplicitDeviceSynchronization`,
`native::WGPUFeatureName_ChromiumExperimentalSubgroupMatrix` and
`native::WGPUSType_AdapterPropertiesSubgroupMatrixConfigs` are missing from the generated
bindings.
Tier: build only (all targets). No API or behaviour change.

## Problem

`yawgpu/build.rs` enables bindgen's `clang_macro_fallback()` so that macros bindgen
cannot evaluate itself get their values from libclang. bindgen 0.72 implements the fallback
by writing two scratch files at fixed names: `./.macro_eval.c` and
`./-precompile.h.pch`. `.` is the build script's working directory, which is the
`yawgpu/` package directory in the source tree, not `OUT_DIR`. If writing or parsing them
fails, bindgen drops every fallback macro without a diagnostic. This happens when:

- two build-script runs overlap, for example builds for two targets started at the same
  time, because they share the two paths in one source directory;
- the package directory cannot be written, for example a vendored or read-only source.

Seven constants depend on the fallback:

- the 5 cast macros in `yawgpu.h`, `#define NAME ((WGPUType)0x...u)`, whose loss breaks the
  build;
- `WGPU_TRUE` and `WGPU_FALSE` from `webgpu.h`, `(UINT32_C(n))`, which are unused in Rust,
  so their loss goes unnoticed.

To reproduce: put a directory at `yawgpu/-precompile.h.pch`, then run the iOS build. It
fails with exactly the 5 reported errors. Without the fallback, the bindings differ from the
good output only by these 7 constants.

## Rules

R1. `yawgpu/build.rs` does not call `clang_macro_fallback()`. Generating the bindings
writes no file outside `OUT_DIR`.

R2. The build script reads the text of `ffi/webgpu-headers/webgpu.h` and
`ffi/webgpu-headers/yawgpu.h`. It takes the values of these two macro shapes from the
text and gives them to bindgen with `blocklist_item(NAME)` and `raw_line`:

- `#define NAME ((TYPE)0xHEXu)` becomes `pub const NAME: TYPE = 0xHEX;`
- `#define NAME (UINT32_C(DEC))` becomes `pub const NAME: u32 = DEC;`

Whitespace between the tokens may vary, as in the current headers, which align some values
with extra spaces. The names, types and values must equal what the current good build
generates. Today these are the 5 cast macros and `WGPU_TRUE` and `WGPU_FALSE`.

R3. No silent loss. Two kinds of `#define WGPU...` line make the build script fail with a
message that names the header and the line:

- a line whose body starts with `((`, or contains `UINT32_C(`, but does not match the
  shapes in R2;
- a line that would create a duplicate name.

The build script may panic, because it is not library code.

R4. Remove the `ExtensionMacroTypes` parse callback, because R2 makes it unused. The
existing blocklist and `raw_line`s for `WGPU_WHOLE_MAP_SIZE`, `WGPU_WHOLE_SIZE`,
`WGPU_LIMIT_U64_UNDEFINED` and `WGPU_STRLEN` stay unchanged.

R5. The other constants in the generated `bindings.rs` stay as they are.

R6 (Windows follow-up, 2026-12-10). `#define NAME (UINT32_MAX)` becomes
`pub const NAME: u32 = u32::MAX;`, and a `#define WGPU...` line that contains `UINT32_MAX`
in any other shape fails the build under R3. R5 originally assumed bindgen evaluates
`(UINT32_MAX)` itself. That holds with glibc and the Apple SDK, but MSVC's `<stdint.h>`
defines `UINT32_MAX` as `0xffffffffui32`. bindgen cannot parse that suffix, and only the
removed clang fallback had supplied the value. So on Windows MSVC the six `*_UNDEFINED`
constants below were silently absent, and `yawgpu` failed to compile with 7 E0425
errors in `conv/{descriptors,enums,limits}.rs`:
- `WGPU_ARRAY_LAYER_COUNT_UNDEFINED`
- `WGPU_COPY_STRIDE_UNDEFINED`
- `WGPU_DEPTH_SLICE_UNDEFINED`
- `WGPU_LIMIT_U32_UNDEFINED`
- `WGPU_MIP_LEVEL_COUNT_UNDEFINED`
- `WGPU_QUERY_SET_INDEX_UNDEFINED`

The `UINT64_MAX` / `SIZE_MAX` macros were already pinned by the R4 `raw_line`s.

## Tests

The build script has no unit-test harness, and `yawgpu/src/conv/feature.rs` and
`yawgpu/src/ffi/mod.rs` already use the constants. The checks are:

- The iOS build in the Source line passes, with `--features metal` and with
  `--features metal,tiled`.
- `bindings.rs` for the host contains the 7 constants with unchanged values.
- The existing yawgpu tests pass.

## Known limits

- The guard covers only the two R2 shapes. A `#define WGPU...` in another shape that
  bindgen cannot evaluate is still absent from `native` without a diagnostic, as before
  (today only `WGPU_DEPTH_CLEAR_VALUE_UNDEFINED (NAN)`; Rust uses `f32::NAN`). A Rust use
  of a missing constant fails to compile, so only unused constants can be lost.
- The scan ignores preprocessor conditionals: a cast macro in an untaken `#if` branch would
  be emitted, and one defined in both `#if` and `#else` would fail as a duplicate.
- A function-like macro whose body has the cast shape would fail the build although it is
  valid; neither header has one.
- `YAWGPU_STYPE_*` and `YaWGPUFeatureName_MultiSubpass` are outside the `WGPU.*` allowlist;
  their Rust values stay hand-copied in `yawgpu/src/lib.rs`, unchanged by this block.

## Verification

R6 on Windows 11 (MSVC host, 2026-12-10):
- The host `bindings.rs` contains the six `*_UNDEFINED` constants as `u32::MAX`, plus
  `WGPU_TRUE`/`WGPU_FALSE` and the 5 cast constants.
- `cargo build --workspace --all-targets` passes, both default and with
  `--features yawgpu/vulkan,yawgpu/gles`.
- `cargo build --release -p yawgpu --features vulkan` passes.
- `cargo test --workspace` passes: 1543 tests.
- clippy `-D warnings` is clean in both configurations, and so is `cargo fmt --check`.
- No scratch file is written under `yawgpu/`.

Original verification (macOS host):

- `cargo build -p yawgpu --release --target aarch64-apple-ios` with `--features metal` and
  `--features metal,tiled`: exit 0. `libyawgpu.dylib` exports `wgpuCreateInstance` (and
  `yawgpuDeviceCreateSubpassPassLayout` with `tiled`), `otool -D` gives
  `@rpath/libyawgpu.dylib`, load command `LC_VERSION_MIN_IPHONEOS` 10.0.
- `cargo build -p yawgpu --release --target aarch64-linux-android --features vulkan,tiled`:
  exit 0; the 7 constants are in its `bindings.rs`.
- Host `bindings.rs` differs from the fallback output only in the 7 constants' position and
  in hex instead of decimal literals of equal value.
- No `.macro_eval.c` or `*precompile.h.pch` is written under `yawgpu/`.
- `cargo test -p yawgpu --features metal,tiled` (498 passed), clippy `-D warnings` for
  `yawgpu --features metal,tiled` and the workspace, `cargo fmt --check`, `tools/hygiene.sh`.
