# Block 177 — GLES: a device works from any thread and outlives its creating thread

Status: **COMPLETE on Windows WGL (2026-12-08)**; Linux EGL runtime verification owed.
Phase Review: 0 CRITICAL; 2 MAJOR fixed; MINORs fixed or recorded under Known limits.
Source: D10 in `specs/tracking/backlog.md` — `e2e_gles_process_exit` crashes with
`0xC0000005` on every Windows WGL run. Root-caused on Windows 11 + NVIDIA (ES 3.2 via WGL)
on 2026-12-08; the cause is not F-153 (see "Diagnosis").
Tier: 2 (GLES). HAL-only (`yawgpu-hal/src/gles/`). No core change.
Oracle: Dawn `src/dawn/native/opengl/ContextEGL.cpp` `ContextEGL::ScopedMakeCurrent`
(`Initialize` saves the thread's current context and draw/read surfaces, `End` restores
them when `mBindContextOnlyDuringUse`; `PhysicalDeviceGL.cpp` enables that mode under the
`GLAllowContextOnMultiThreads` toggle). yawgpu handles are free-threaded, so yawgpu always
uses that mode.

## Diagnosis

`e2e_gles_process_exit` creates the device on a libtest worker thread and releases it from
an `atexit` handler on the main thread, after the worker has exited. Tracing the WGL
teardown in that handler (temporary instrumentation, since reverted) showed:

| Step | Result |
|---|---|
| `GlesQueue::wait_idle` | returns `Err("wglMakeCurrent failed")`, no crash |
| `WglDeviceState::drop`: `IsWindow(helper hwnd)` | `0`: the window is gone |
| `wglMakeCurrent(hdc, hglrc)` | `0`, `GetLastError() = 2004` (`ERROR_INVALID_PIXEL_FORMAT`) |
| `glDeleteSampler` with no current context | access violation, `0xC0000005` |

The cause is two Windows/GL rules that the HAL does not account for:

1. **A window dies with the thread that created it.** `WglDeviceState::create` creates its
   hidden helper window (and the DC the context is bound to) on the calling thread. When that
   thread exits, Windows destroys the window, and the device can no longer make its context
   current anywhere. This is not specific to process exit: any device created on a thread
   that later exits is dead from then on.
2. **A GL context can be current to only one thread.** `with_current_context` (WGL and EGL)
   makes the context current and leaves it current. Any other thread's `wglMakeCurrent` /
   `eglMakeCurrent` then fails while the first thread lives. Confirmed by
   `e2e_gles_cross_thread` (below): both cases fail with `wglMakeCurrent failed` before this
   block.

`WglDeviceState::drop` ignores the `wglMakeCurrent` result and issues `glDelete*` anyway,
which turns rule 1 into a crash. Skipping the deletes when the make-current fails was shown
to stop the crash; that alone is R3 below, and R1–R2 remove the cause.

F-153's exit guard (`exit_guard.rs`) is not involved: on Windows the GL driver DLLs are
detached in `ExitProcess`, after CRT `atexit` handlers and C++ static destructors run, so
there is no "driver unloaded before the static destructor" window to guard. The guard stays
EGL-only.

## Rules

R1. **WGL helper windows are owned by one long-lived thread.** Every WGL helper window (the
device's and the adapter-probe's, both created through `WglDeviceState::create`) is created
and destroyed on a single process-wide thread that is started lazily on first use and never
exits. That thread pumps messages (`GetMessageW` loop), so the windows it owns also answer
broadcast messages.
- The window class is registered once, by that thread, with `CS_OWNDC`, so the DC returned
  by `GetDC` is private to the window and valid until the window is destroyed. The owner
  thread performs `CreateWindowExW` + `GetDC` and returns `(HWND, HDC)` to the requester; the
  requester blocks until it has the result. `SetPixelFormat`, context creation and every
  `wglMakeCurrent` stay on the calling thread (they are legal on another thread's window).
- Destroying a helper window (`ReleaseDC` + `DestroyWindow`) is **posted** to the owner
  thread and never waited on, so a release that runs after the process has started
  terminating threads cannot deadlock. A post that fails is ignored: the process is
  exiting and the window goes with it.
- The per-instance class registration in `WglInstanceState` (`class_name`, the
  `UnregisterClassW` in its `Drop`, `NEXT_CLASS_ID`) is removed; `WglInstanceState` keeps
  the `opengl32` and `hinstance` handles.
- Failure to start the owner thread or to create a window there is
  `HalError::DeviceCreationFailed` (as `create_helper_window` returns today). No panic.
- **Message hygiene (Phase Review M1/m1).** Requests reach the owner only through its
  message-only control window (`HWND_MESSAGE` parent, which receives no broadcasts), and the
  control window's procedure acts on `CREATE_HELPER` / `DESTROY_HELPER` only when `hwnd` is
  that control window. Helper windows use a **separate** class whose procedure is
  `DefWindowProcW` except that it ignores `WM_CLOSE` (returns 0), so neither a broadcast
  `WM_APP + n` nor a graceful-shutdown `WM_CLOSE` (e.g. `taskkill` without `/f`) can reach
  the unsafe request path or destroy a live device's window.
- **Module pinning (Phase Review M2).** The owner thread runs code and window procedures in
  this module for the rest of the process, so starting it pins the module
  (`GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
  <owner procedure>)`). After the first WGL device, `FreeLibrary` on a dynamically loaded
  yawgpu no longer unmaps it. Pin failure is `DeviceCreationFailed`.
- Both classes are registered with the module handle captured when the owner starts; helper
  creation uses that same handle (no per-request module).
- User surfaces (`create_window_surface`, a consumer-owned `HWND`) are not affected.

R2. **The context is current only while it is in use** (both WGL and EGL). Every
make-current site that does device work — `with_current_context` on both paths and the
surface present/configure paths in `surface.rs` — saves the calling thread's current
context and drawables first, makes the device context current, does its work, and then
restores the saved state (normally "no context"), all under `current_lock`. The result:
between operations the context is current on no thread, so any thread can take it next.
- WGL: save `wglGetCurrentContext` / `wglGetCurrentDC`; restore with
  `wglMakeCurrent(saved_dc, saved_context)` (`(NULL, NULL)` when none was current).
- EGL: save `eglGetCurrentContext` and `eglGetCurrentSurface(EGL_DRAW / EGL_READ)` (and the
  current display); restore them, or `make_current(display, None, None, None)` when none.
- When the saved state already equals the device's state, skip both the make-current and
  the restore (Dawn's `mPrevState != mContext->mState` check).
- A failed restore is ignored (its make-current has no error the caller can act on); a
  failed initial make-current is the existing `HalError`.
- `WglDeviceState::restore_current` and similar "re-bind the device context after present"
  helpers become "restore the saved state". A consumer's own GL context that was current on
  the calling thread is therefore left current after a yawgpu call, as in Dawn.
- The F-153 exit-guard checks in the EGL path stay as they are and run before any
  make-current.

R3. **Teardown never issues GL without a current context** (WGL). `WglDeviceState::drop`
makes the context current through the same save/restore as R2; when that make-current
fails it skips every `glDelete*` call (the objects go with the context), still calls
`wglDeleteContext`, and still posts the window destruction of R1. The EGL `Drop` already
gates on the exit latch; apply the same "skip GL deletes when make-current fails" rule there.

R4. **No behaviour change on a single thread.** Existing GLES e2e results (WGL 38/39 before
this block, the 39th being `e2e_gles_process_exit`) must not regress.

## Slices

S1 — R1–R4 in one slice (small, all in `yawgpu-hal/src/gles/{wgl,device,surface}.rs`, plus
a new private module for the owner thread if that reads better, e.g. `wgl_window_thread.rs`).

## Tests

- **Inline unit tests** (`#[cfg(test)]`, `cfg(windows)` + `gles` where they need Win32):
  - the owner thread creates a window whose `IsWindow` stays true after the requesting
    thread has exited, and a posted destroy makes `IsWindow` false (poll with a bounded
    wait, no sleep-only assertion);
  - two windows requested from two threads are distinct and both valid;
  - the R2 save/restore decision as a pure function (saved state equal to device state →
    no make-current and no restore; otherwise make-current then restore to the saved state),
    exercised without a GL driver.
- **Real-GPU e2e (Claude writes and runs them)** — `yawgpu/tests/e2e_gles_cross_thread.rs`
  (already written, red before this block on WGL):
  - `gles_device_outlives_its_creating_thread`
  - `gles_device_used_from_another_thread_while_creator_is_alive`
  and `e2e_gles_process_exit` turns green.

## Verification

Results (Windows 11, NVIDIA "OpenGL ES 3.2 NVIDIA 621.24" via WGL, Phase Review fixes
included):

| Gate | Result |
|---|---|
| `tools/hygiene.sh` | exit 0 |
| `cargo test --workspace` | 1543 passed, 0 failed |
| `cargo test -p yawgpu-hal --features gles --lib` | 304 passed (6 new) |
| clippy `-D warnings`, default and `yawgpu/vulkan,yawgpu/gles`; `cargo fmt --check` | clean |
| `e2e_gles_*` with `YAWGPU_GLES_BACKEND=wgl` | 40/40 (before: 37/38, `e2e_gles_process_exit` crashing; the 2 cross-thread tests are new) |
| `e2e_vulkan_*` (`vulkan,tiled,shader-passthrough`, Khronos validation layer) | 187/187, no VUID |

Required gates:

- Windows WGL (`YAWGPU_GLES_BACKEND=wgl`): all `e2e_gles_*` green, including the two new
  cross-thread tests and `e2e_gles_process_exit` (was 38/39).
- `cargo test --workspace` + clippy (`-D warnings`, default and `--features
  yawgpu/vulkan,yawgpu/gles`) green.
- Linux EGL (native GLES host): the same e2e set. **Owed** — not reachable from the Windows
  machine; R2 changes the EGL path too.

## Known limits

- R2 adds a save and a restore make-current around every GL operation. Dawn pays the same
  cost in this mode; batching several operations under one bind is not done here.
- The WGL owner thread is never joined; it is reclaimed by `ExitProcess`. Because the module
  is pinned once the owner starts, a dynamically loaded yawgpu stays mapped after the first
  WGL device even if the host calls `FreeLibrary`.
- A failure to start the owner thread is cached for the life of the process: every later
  WGL device creation fails with `DeviceCreationFailed`, without a retry (Phase Review m2).
- Creating the first WGL device under the loader lock (from `DllMain`) deadlocks, because
  it starts a thread and waits for it. So does creating a device after `ExitProcess` has
  terminated the owner thread (e.g. from a DLL static destructor): the request is posted
  but never answered. Both are unsupported (Phase Review m4).
- The EGL path checks the F-153 exit latch twice on `with_current_context` (once there, once
  in the shared binding helper), and now also on the surface present/configure paths. This
  is redundant but harmless; left as is (Phase Review m7).

## Phase Review

Fresh-reviewer findings on S1 (2026-12-08): 0 CRITICAL, 2 MAJOR, 7 MINOR.

| ID | Finding | Disposition |
|---|---|---|
| M1 | Helper windows share the control window's procedure; a broadcast `WM_APP+1/+2` reaches `Box::from_raw` / `DestroyWindow` | Fixed: separate helper class; requests only on the control window (R1 "Message hygiene") |
| M2 | Never-exiting owner thread runs module code after `FreeLibrary` | Fixed: module pinned when the owner starts (R1 "Module pinning") |
| m1 | `WM_CLOSE` destroys helper windows | Fixed with M1 (helper procedure ignores `WM_CLOSE`) |
| m2 | Owner start failure cached for the process | Documented (Known limits) |
| m3 | Per-request `module` redundant | Fixed: registration-time module used |
| m4 | Possible hang under the loader lock or after `ExitProcess` | Documented (Known limits) |
| m5 | `GlesDevice::from_egl` issues GL relying on the caller's binding scope | Fixed: comment states the requirement |
| m6 | Stale SAFETY comments | Fixed |
| m7 | Duplicate F-153 latch check | Kept (Known limits) |
