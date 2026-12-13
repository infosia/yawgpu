# Block 181 — Vulkan: opt-in validation log file (`YAWGPU_VULKAN_VALIDATION_LOG`)

Status: **COMPLETE (2026-12-13)**. Phase Review: 0 CRITICAL, 0 MAJOR; 7 MINOR, 6 fixed and 1
kept with rationale (see "Phase Review").
Source: external request from subscript-render (2026-12-13, yawgpu `e542064`), recorded in
`specs/tracking/external-reports.md`. Windows 11, NVIDIA RTX 5060 Ti, driver 621.24,
Vulkan SDK 1.3.296.0.
Tier: 1 (Vulkan). HAL-only (`yawgpu-hal/src/vulkan/`). No core or C ABI change.

## Problem

yawgpu enables no Vulkan layer and no `VK_EXT_debug_utils` messenger: `VulkanInstance::new`
creates the instance with no layer names. A consumer can enable
`VK_LAYER_KHRONOS_validation` only through the loader's environment
(`VK_INSTANCE_LAYERS`). The layer's messages then have two problems:

- On Windows they reach no output a test can read.
- The layer's own log file (`VK_KHRONOS_VALIDATION_LOG_FILENAME`) does not work for
  multi-process runs. The layer opens it with truncation, so each process erases the
  previous one's messages. It also prints `Validation Layer Info - Logging validation error
  to <file>` on standard output, which breaks any harness that compares a child process's
  stdout with a golden.

The requester's Metal runs use `MTL_DEBUG_LAYER=1`, so today the two Tier 1 backends do not
have an equivalent check.

## Rules

R1. **Opt-in by environment.** `VulkanInstance::new` reads `YAWGPU_VULKAN_VALIDATION_LOG`
once per call. If it is unset or empty, behaviour is unchanged: the same extensions, no
layer, no messenger, and no file. The decision and everything below live behind one
crate-private constructor that takes `Option<&Path>`, so tests can choose the log path
without mutating the process environment. `new()` maps the variable to it.

R2. **Layer and extension.** If a path is given:
- `vkEnumerateInstanceLayerProperties` must list `VK_LAYER_KHRONOS_validation`.
- `VK_EXT_debug_utils` must be listed by the implementation or by that layer
  (`vkEnumerateInstanceExtensionProperties(pLayerName = layer)`).
- The instance is created with the layer enabled and `VK_EXT_debug_utils` added to the
  existing extension list.
- If either is missing, `new` writes exactly one line to stderr,
  `yawgpu: VK_LAYER_KHRONOS_validation is not available`, and returns
  `HalError::BackendUnavailable`. It does not create the log file. Through the C ABI the
  Vulkan backend is selected strictly (`YAWGPU_INSTANCE_BACKEND_VULKAN`), so
  `wgpuCreateInstance` then returns NULL. The FFI layer adds its own
  `yawgpu-vulkan: ... HalInstance::new failed` stderr line after the R2 line.
- If no Vulkan loader is present at all (`shared_entry()` fails), `new` returns
  `BackendUnavailable` without the R2 line, as without the variable: R2 is about the layer,
  not the loader.

R3. **Messenger.**
- Severities are `WARNING | ERROR`. Types are `GENERAL | VALIDATION | PERFORMANCE`.
- The same `VkDebugUtilsMessengerCreateInfoEXT` is chained into `VkInstanceCreateInfo.pNext`,
  so messages from `vkCreateInstance` / `vkDestroyInstance` are captured too.
- One `VkDebugUtilsMessengerEXT` is then created for the instance.
- The messenger is destroyed before `vkDestroyInstance`. The callback's user data (the
  file and its lock) is freed only after `vkDestroyInstance` returns.

R4. **Log file.** The file is opened in append mode, and created if it does not exist,
after the R2 availability checks pass and before `vkCreateInstance`. It is never
truncated. So the file exists after every run in which the layer loaded, even with no
message. Failure to open it is `HalError::BackendUnavailable`, with the stderr line
`yawgpu: cannot open YAWGPU_VULKAN_VALIDATION_LOG <path>: <error>`.

R5. **Line format.** Each message is one line, written with a single `write_all` of the
complete line:

```
<SEVERITY> <pMessageIdName>: <pMessage>
```

- `<SEVERITY>` is `ERROR` or `WARNING`. If a message carries more than one severity bit,
  the highest wins.
- A null `pMessageIdName` is written as `-`.
- Every `\r` and `\n` in the message becomes a space.
- Non-UTF-8 bytes are replaced lossily.
- One process-wide lock serializes writes across threads and instances. Append mode keeps
  the lines of different processes apart.

R6. **Silent callback.** The callback writes nothing to stdout or stderr. It returns
`VK_FALSE`. It must not unwind across the FFI boundary: write errors are ignored, and no
`unwrap`, `expect` or indexing panic is allowed on its path.

R7. Settings the layer reads from the environment (for example
`VK_KHRONOS_VALIDATION_ENABLES`) still apply. yawgpu passes no `VkLayerSettingsCreateInfoEXT`.

## Tests

- **Inline unit tests (no GPU):**
  - the R1 env-value decision (unset, empty, a path);
  - the R2 availability decision as a pure function over the layer and extension name
    lists (layer missing; extension missing everywhere; extension only from the layer;
    both present);
  - R5 formatting as a pure function: both severities, a multi-bit severity, a null id,
    CR/LF replacement, and non-UTF-8 input;
  - the extension list with validation on contains `VK_EXT_debug_utils` exactly once, and
    with it off is unchanged.
- **HAL real-GPU test (`#[ignore]`, needs the Vulkan SDK layer):** through the
  crate-private constructor with a temporary path, record a draw with no bound pipeline
  through `ash` on the HAL device, submit or end the command buffer, then destroy
  everything. The log has a line that starts with `ERROR ` and contains `VUID-`.
- **e2e (Claude writes and runs them):** `yawgpu/tests/e2e_vulkan_validation_log.rs`,
  child-process based, covering request acceptance criteria 2–5. Criterion 1 is checked by
  hand with `VK_LOADER_DEBUG=layer`.

## Phase Review

Fresh-reviewer findings on S1 (2026-12-13): 0 CRITICAL, 0 MAJOR, 7 MINOR.

| ID | Finding | Disposition |
|---|---|---|
| m1 | The criterion 2 child workload has no draw | Kept: render paths are covered by running all `e2e_vulkan_*` with the variable set and an empty shared log (Verification); noted in the test |
| m2 | e2e rejected message ids that contain a space (`Loader Message`) | Fixed: only a non-empty id is required |
| m3 | Children inherited `VK_LOADER_DEBUG` / `VK_LOADER_LAYERS_ALLOW` | Fixed: removed from the child environment |
| m4 | e2e temp logs were never deleted | Fixed: per-test `TempLog` guard |
| m5 | R2 said Vulkan is "absent" from `wgpuCreateInstance`; via the C ABI it returns NULL | Fixed: R2 wording |
| m6 | `user_data` derived from `&*Box`, then the `Box` is moved (Stacked Borrows) | Fixed: state owned through `Box::into_raw`, freed after `vkDestroyInstance` |
| m7 | No external-reports entry; README lacked the variable; no-loader case unspecified | Fixed: ledger entry, README, R2 |

## Verification

Results (Windows 11, RTX 5060 Ti, driver 621.24, Vulkan SDK 1.3.296.0):

| Check | Result |
|---|---|
| HAL ignored `vulkan_validation_log_records_vuid_for_invalid_draw` (criterion 6) | pass: `ERROR VUID-vkCmdDraw-...` line |
| `e2e_vulkan_validation_log` (criteria 2–5) | pass |
| All `e2e_vulkan_*` (`vulkan,tiled,shader-passthrough`), variable unset | 192/192 |
| All `e2e_vulkan_*`, variable set to one shared log | 192/192; the log exists and is empty; no layer line in test output |
| `VK_LOADER_DEBUG=layer` (criterion 1) | no `VK_LAYER_KHRONOS_validation` without the variable; present with it |
| `cargo test --workspace`; clippy `-D warnings` (default, `yawgpu/vulkan`); `cargo fmt --check` (criterion 7) | clean |

Required checks:

- Windows 11 + NVIDIA + Vulkan SDK: the HAL ignored test and `e2e_vulkan_validation_log`
  pass.
- `e2e_vulkan_*` still pass with the variable unset, and with it set (empty log expected).
- `cargo test --workspace`; clippy `-D warnings`, both default and `--features
  yawgpu/vulkan`; `cargo fmt --check`.
