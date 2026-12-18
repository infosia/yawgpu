# Block 182 — MSL: rename all identifiers, as Dawn

Status: **COMPLETE (2026-12-18)**. Phase Review: 0 CRITICAL; the 1 MAJOR (a `tiled`-gated core
test that asserted a stripped MSL name) and MINORs m1 (e2e coverage of real collisions) and m2 (an
independent negative check in the workaround test) were fixed; m3 (test helper matches the first
member with a given offset and type) was accepted.
Source: consumer report (subscript-render), at `e542064` or before. A WGSL local `let level = ...`
passed to `textureSampleLevel` fails Metal compilation:
`called object type 'float' is not a function or function pointer` at
`colorMap.sample(sampler, uv, level(level))`.
Tier: Metal (Tier 1). Tint shim only.

## Cause

The Tint MSL printer renames a WGSL identifier only when it is an MSL keyword (`IsKeyword`), is not
a valid identifier, or `Options::strip_all_names` is set. The Metal sample-option functions that
Tint emits (`level`, `bias`, `gradient2d`, `gradient3d`, `gradientcube`) are not in the keyword
list. A WGSL identifier with one of these names is printed unchanged and hides the Metal function.

Dawn sets `strip_all_names = !DisableSymbolRenaming` on the Metal, Vulkan, and GL backends
(`ShaderModuleMTL.mm`, `ShaderModuleVk.cpp`, `ShaderModuleGL.cpp`). That toggle is off by default,
so Dawn renames every identifier and never prints a user name. yawgpu's shim does not set the
option on any writer.

## Decision

The MSL writer sets `strip_all_names = true`, as Dawn does by default. This removes every collision
between a WGSL name and an MSL name, not only the five above.

The SPIR-V and GLSL writers are unchanged:
- SPIR-V names are debug information only. They cannot collide.
- The GLSL printer's keyword list already holds the GLSL builtin function names (`texture`,
  `textureLod`, `mix`, ...). The GLES HAL also finds uniforms by their GLSL names (combined
  samplers, immediates, frag-depth and first-instance uniforms), so stripping there needs its own
  work. It is not in this block.

yawgpu has no counterpart of Dawn's `DisableSymbolRenaming` toggle. No such switch is added.

## Rules

R1. `tint_shim.cpp` sets `options.strip_all_names = true` on `tint::msl::writer::Options` for every
MSL generation. The entry point name stays `remapped_entry_point_name` (`tint_<entry>`), which the
Metal HAL uses to find the function.

R2. Nothing that yawgpu reads from the MSL output depends on a user or internal identifier name.
Each output field (`entry_point`, immediate slot and offsets, buffer-size bindings, workgroup
allocations, `has_invariant_attribute`) keeps its current value for the same input.

## Tests

- **yawgpu-tint unit.** For each name `level`, `bias`, `gradient2d`, `gradient3d`, `gradientcube`,
  `min_lod_clamp`, `compare`: a fragment (or compute) WGSL that uses the name as a local value and
  as the argument of the sample builtin that emits the Metal option. The generated MSL contains no
  occurrence of the WGSL name as an identifier, except where it is the Metal option call itself
  (`level(`, `bias(`, `gradient2d(` ...). The report's shader is one of the cases.
- Existing shim tests that assert a user or internal identifier in the MSL text are updated to
  what is still guaranteed; none may be weakened otherwise. Each change is listed in the report.
- **Real Metal (Claude).** `yawgpu/tests/e2e_metal_msl_identifiers.rs`:
  - The reported shader and a `textureSampleBias` form with a local `bias` compile into render
    pipelines.
  - Compute pipelines compile in which a local shares its name with the Metal call its sample
    builtin emits: `gradient3d` (3D `textureSampleGrad`), `gradientcube` (cube
    `textureSampleGrad`), `compare` and `sample_compare` (`textureSampleCompareLevel`), and
    `min_lod_clamp` with `level` (`textureSampleBaseClampToEdge`).
  - A compute dispatch reads mip 1 through `level`, `gradient2d`, and the other names used as the
    `textureSampleLevel` argument (readback).
  - No pipeline creation reports a device error.

## Verification

- `cargo test -p yawgpu-tint` and `cargo test -p yawgpu-tint --features tiled`
- `cargo test -p yawgpu-core --features tiled,shader-passthrough --lib` (tests that read the MSL of
  input attachments)
- `cargo test -p yawgpu-hal --features metal --lib`, and the ignored Metal HAL tests (Claude)
- `cargo test --workspace` (Claude)
- every `e2e_metal_*` test (Claude)
