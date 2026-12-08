//! Hidden helper windows whose lifetime is independent of device callers.

use std::sync::{mpsc, OnceLock};
use windows_sys::Win32::Foundation::{HMODULE, HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{GetDC, ReleaseDC, HDC};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_PIN,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, PostMessageW,
    RegisterClassExW, TranslateMessage, CS_OWNDC, HWND_MESSAGE, MSG, WM_APP, WM_CLOSE, WNDCLASSEXW,
    WS_OVERLAPPEDWINDOW,
};

use super::BACKEND;
use crate::HalError;

/// The owner thread's message-only control window, retained until process exit.
static OWNER: OnceLock<Result<usize, HalError>> = OnceLock::new();
/// Procedure state published before any creation request can be posted.
static OWNER_WINDOWS: OnceLock<OwnerWindows> = OnceLock::new();
/// Blocking creation requests carry a response channel in LPARAM.
const CREATE_HELPER: u32 = WM_APP + 1;
/// Destruction posts carry HWND in WPARAM and HDC in LPARAM, with no response.
const DESTROY_HELPER: u32 = WM_APP + 2;

/// Immutable handles captured by the owner thread during initialization.
struct OwnerWindows {
    /// Only this message-only window accepts internal requests.
    control: usize,
    /// The first caller's module, used for both classes and every helper.
    module: usize,
}

/// A creation request transferred exclusively to the owner window procedure.
struct CreateRequest {
    /// Window and DC are transferred as opaque integers across threads.
    reply: mpsc::Sender<Result<(usize, usize), HalError>>,
}

/// Names a process-lifetime class without colliding with another DLL copy.
fn class_name(kind: &str) -> Vec<u16> {
    format!(
        "yawgpu_wgl_{kind}_{:x}\0",
        owner_window_proc as *const () as usize
    )
    .encode_utf16()
    .collect()
}

/// Reports initialization and helper creation failures consistently.
fn creation_failed() -> HalError {
    HalError::DeviceCreationFailed { backend: BACKEND }
}

/// Lazily starts the detached owner, then waits only for the creation response.
///
/// Only the first call's module is used, for class registration and all helpers.
/// The owner separately pins the module containing its code before registration.
pub(super) fn create_helper_window(module: HMODULE) -> Result<(HWND, HDC), HalError> {
    let module = module as usize;
    let owner = OWNER
        .get_or_init(|| {
            let (ready, receive) = mpsc::channel();
            std::thread::Builder::new()
                .name("yawgpu-wgl-windows".into())
                .spawn(move || run_owner(module, ready))
                .map_err(|_| creation_failed())?;
            receive.recv().map_err(|_| creation_failed())?
        })
        .as_ref()
        .map_err(Clone::clone)?;
    let (reply, receive) = mpsc::channel();
    let request = Box::into_raw(Box::new(CreateRequest { reply }));
    // SAFETY: A successful post transfers the allocation to our owner procedure.
    if unsafe { PostMessageW(*owner as HWND, CREATE_HELPER, 0, request as LPARAM) } == 0 {
        // SAFETY: The failed post did not transfer ownership.
        drop(unsafe { Box::from_raw(request) });
        return Err(creation_failed());
    }
    let (hwnd, hdc) = receive.recv().map_err(|_| creation_failed())??;
    Ok((hwnd as HWND, hdc as HDC))
}

/// Posts destruction without starting, locking, joining, or waiting for the owner.
pub(super) fn destroy_helper_window(hwnd: HWND, hdc: HDC) {
    if let Some(Ok(owner)) = OWNER.get() {
        // SAFETY: Handles are opaque message values; only the owner destroys them.
        // Failure during process shutdown is intentionally ignored.
        unsafe {
            PostMessageW(
                *owner as HWND,
                DESTROY_HELPER,
                hwnd as WPARAM,
                hdc as LPARAM,
            );
        }
    }
}

/// Pins the code module, registers both classes, and pumps owner-thread messages.
fn run_owner(module: usize, ready: mpsc::Sender<Result<usize, HalError>>) {
    let mut pinned_module = std::ptr::null_mut();
    // SAFETY: FROM_ADDRESS interprets the pointer as an address in this module,
    // not a string. The procedure is live and pinned_module is a writable output.
    if unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            owner_window_proc as *const () as *const u16,
            &mut pinned_module,
        )
    } == 0
    {
        let _ = ready.send(Err(creation_failed()));
        return;
    }
    let helper_name = class_name("helper");
    let control_name = class_name("control");
    // SAFETY: Zero is valid for all optional WNDCLASSEXW fields.
    let mut class: WNDCLASSEXW = unsafe { std::mem::zeroed() };
    class.cbSize = std::mem::size_of::<WNDCLASSEXW>() as u32;
    class.style = CS_OWNDC;
    class.lpfnWndProc = Some(helper_window_proc);
    class.hInstance = module as HMODULE;
    class.lpszClassName = helper_name.as_ptr();
    // SAFETY: Class pointers remain valid throughout registration.
    if unsafe { RegisterClassExW(&class) } == 0 {
        let _ = ready.send(Err(creation_failed()));
        return;
    }
    class.style = 0;
    class.lpfnWndProc = Some(owner_window_proc);
    class.lpszClassName = control_name.as_ptr();
    // SAFETY: The control class has its own procedure and a live class name.
    if unsafe { RegisterClassExW(&class) } == 0 {
        let _ = ready.send(Err(creation_failed()));
        return;
    }
    // SAFETY: The class was registered on this thread and parameters are valid.
    let control = unsafe {
        CreateWindowExW(
            0,
            control_name.as_ptr(),
            control_name.as_ptr(),
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            std::ptr::null_mut(),
            module as HMODULE,
            std::ptr::null(),
        )
    };
    if control.is_null() {
        let _ = ready.send(Err(creation_failed()));
        return;
    }
    if OWNER_WINDOWS
        .set(OwnerWindows {
            control: control as usize,
            module,
        })
        .is_err()
    {
        // SAFETY: Initialization failed before publication; this thread owns control.
        unsafe { DestroyWindow(control) };
        let _ = ready.send(Err(creation_failed()));
        return;
    }
    let _ = ready.send(Ok(control as usize));
    // SAFETY: MSG is an output buffer and all-zero is a valid initial value.
    let mut message: MSG = unsafe { std::mem::zeroed() };
    // SAFETY: No window filter: pump both control and helper windows on this thread.
    while unsafe { GetMessageW(&mut message, std::ptr::null_mut(), 0, 0) } > 0 {
        // SAFETY: GetMessageW populated this message for dispatch on its owner.
        unsafe {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// Performs all helper window creation and destruction on the owner thread.
unsafe extern "system" fn owner_window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let Some(owner) = OWNER_WINDOWS
        .get()
        .filter(|owner| owner.control == hwnd as usize)
    else {
        // SAFETY: Uninitialized or unrelated windows use the default procedure.
        return unsafe { DefWindowProcW(hwnd, message, wparam, lparam) };
    };
    match message {
        CREATE_HELPER => {
            // SAFETY: The HWND check restricts requests to our private message-only
            // control window, which receives no broadcasts. Helpers use a separate
            // procedure. Only create_helper_window posts CREATE_HELPER to this
            // control HWND, transferring a boxed request exactly once.
            let request = unsafe { Box::from_raw(lparam as *mut CreateRequest) };
            let name = class_name("helper");
            // SAFETY: Class is registered and this thread owns all new helpers.
            let helper = unsafe {
                CreateWindowExW(
                    0,
                    name.as_ptr(),
                    name.as_ptr(),
                    WS_OVERLAPPEDWINDOW,
                    0,
                    0,
                    1,
                    1,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    owner.module as HMODULE,
                    std::ptr::null(),
                )
            };
            let result = if helper.is_null() {
                Err(creation_failed())
            } else {
                // SAFETY: The newly created CS_OWNDC window has a private lifetime DC.
                let dc = unsafe { GetDC(helper) };
                if dc.is_null() {
                    // SAFETY: Creation failed; this thread owns the window.
                    unsafe {
                        DestroyWindow(helper);
                    }
                    Err(creation_failed())
                } else {
                    Ok((helper as usize, dc as usize))
                }
            };
            if let Err(mpsc::SendError(Ok((window, dc)))) = request.reply.send(result) {
                // SAFETY: The requester disappeared; the owner reclaims its window.
                unsafe {
                    ReleaseDC(window as HWND, dc as HDC);
                    DestroyWindow(window as HWND);
                }
            }
            0
        }
        DESTROY_HELPER => {
            // SAFETY: The device has released its context; this is the window's owner.
            unsafe {
                ReleaseDC(wparam as HWND, lparam as HDC);
                DestroyWindow(wparam as HWND);
            }
            0
        }
        // SAFETY: All ordinary window messages use the Win32 default procedure.
        _ => unsafe { DefWindowProcW(hwnd, message, wparam, lparam) },
    }
}

/// Keeps helpers alive on WM_CLOSE and gives all other messages Win32 defaults.
unsafe extern "system" fn helper_window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_CLOSE {
        return 0;
    }
    // SAFETY: Helpers never interpret internal request payloads; all remaining
    // messages, including request-numbered broadcasts, use the default procedure.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Win32-only window lifetime tests; no GL driver is used.
#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{IsWindow, SendMessageW, WM_CLOSE};

    /// Requests a helper from a short-lived worker and returns transferable handles.
    fn request_from_worker() -> (usize, usize) {
        std::thread::spawn(|| {
            // SAFETY: A null name requests the current executable's module handle.
            let module = unsafe { GetModuleHandleW(std::ptr::null()) };
            let (hwnd, hdc) = create_helper_window(module).unwrap();
            (hwnd as usize, hdc as usize)
        })
        .join()
        .unwrap()
    }

    /// Polls posted destruction with a deadline rather than a sleep-only assertion.
    fn destroy_and_wait((hwnd, hdc): (usize, usize)) {
        destroy_helper_window(hwnd as HWND, hdc as HDC);
        let deadline = Instant::now() + Duration::from_secs(5);
        // SAFETY: IsWindow accepts arbitrary window handle values.
        while unsafe { IsWindow(hwnd as HWND) } != 0 {
            assert!(
                Instant::now() < deadline,
                "owner did not destroy the helper"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A helper survives its requester's exit and responds to posted destruction.
    #[test]
    fn helper_outlives_requesting_thread() {
        let window = request_from_worker();
        // SAFETY: The returned handle belongs to a live owner-thread window.
        assert_ne!(unsafe { IsWindow(window.0 as HWND) }, 0);
        destroy_and_wait(window);
    }

    /// A close request cannot destroy a helper while its device still owns it.
    #[test]
    fn helper_ignores_close_message() {
        let window = request_from_worker();
        // SAFETY: The live helper accepts WM_CLOSE without any pointer arguments.
        unsafe { SendMessageW(window.0 as HWND, WM_CLOSE, 0, 0) };
        // SAFETY: IsWindow accepts the handle even if WM_CLOSE destroyed it.
        assert_ne!(unsafe { IsWindow(window.0 as HWND) }, 0);
        destroy_and_wait(window);
    }

    /// Request-numbered messages on helpers never enter the control request path.
    #[test]
    fn helper_ignores_owner_request_messages() {
        let window = request_from_worker();
        for message in [CREATE_HELPER, DESTROY_HELPER] {
            // SAFETY: These messages have no meaning for the helper procedure,
            // which must not interpret the bogus handle or null request pointer.
            unsafe { SendMessageW(window.0 as HWND, message, usize::MAX, 0) };
            // SAFETY: IsWindow accepts arbitrary window handle values.
            assert_ne!(unsafe { IsWindow(window.0 as HWND) }, 0);
        }
        destroy_and_wait(window);
    }

    /// Independent requesters receive distinct live windows and private DCs.
    #[test]
    fn two_requesting_threads_receive_distinct_windows() {
        let first = std::thread::spawn(request_from_worker);
        let second = std::thread::spawn(request_from_worker);
        let first = first.join().unwrap();
        let second = second.join().unwrap();
        assert_ne!(first.0, second.0);
        assert_ne!(first.1, second.1);
        for window in [first, second] {
            // SAFETY: IsWindow accepts the handle returned by the owner.
            assert_ne!(unsafe { IsWindow(window.0 as HWND) }, 0);
        }
        destroy_and_wait(first);
        destroy_and_wait(second);
    }
}
