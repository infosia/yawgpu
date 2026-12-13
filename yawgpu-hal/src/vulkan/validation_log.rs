use std::ffi::{c_void, CStr, OsString};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;

use ash::vk;

use super::{HalError, BACKEND};

/// Layer explicitly enabled when a validation log path is supplied.
pub(super) const LAYER_NAME: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Serializes complete lines across all callback states in this process.
static WRITE_LOCK: Mutex<()> = Mutex::new(());

/// Maps an environment value to a path without reading or modifying the environment.
pub(super) fn path_from_env(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

/// Requires the layer and debug utils from either advertised extension source.
fn available(layers: &[&CStr], extensions: &[&CStr], layer_extensions: &[&CStr]) -> bool {
    layers.contains(&LAYER_NAME)
        && (extensions.contains(&ash::ext::debug_utils::NAME)
            || layer_extensions.contains(&ash::ext::debug_utils::NAME))
}

/// Emits the specified availability diagnostic without panicking on a closed stderr.
pub(super) fn unavailable() -> HalError {
    let _ = writeln!(
        std::io::stderr(),
        "yawgpu: VK_LAYER_KHRONOS_validation is not available"
    );
    HalError::BackendUnavailable { backend: BACKEND }
}

/// Holds the append-only file accessed through shared references by callbacks.
pub(super) struct CallbackState {
    /// File shared by callbacks, with writes serialized by `WRITE_LOCK`.
    file: File,
}

/// Owns a raw allocation whose callback pointer remains valid across owner moves.
/// Must outlive every callback, including those made during instance destruction.
pub(super) struct CallbackStateOwner(NonNull<CallbackState>);

// SAFETY: The allocation contains only a File accessed through shared references,
// with writes serialized by the process-wide WRITE_LOCK. Moving the owner neither
// moves nor retags the allocation; exclusive ownership controls its final drop.
unsafe impl Send for CallbackStateOwner {}

// SAFETY: Shared access exposes only a callback pointer to the File, which callbacks
// use through shared references under the process-wide WRITE_LOCK.
unsafe impl Sync for CallbackStateOwner {}

impl CallbackStateOwner {
    /// Transfers a state into raw ownership before any callback pointer is derived.
    fn new(state: CallbackState) -> Self {
        let pointer = Box::into_raw(Box::new(state));
        // SAFETY: Box::into_raw returns a non-null pointer, and this owner alone
        // reconstructs the Box in Drop after all callbacks have finished.
        Self(unsafe { NonNull::new_unchecked(pointer) })
    }

    /// Builds the identical callback configuration for instance creation and its messenger.
    pub(super) fn create_info(&self) -> vk::DebugUtilsMessengerCreateInfoEXT<'_> {
        vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(callback))
            .user_data(self.0.as_ptr().cast())
    }
}

impl Drop for CallbackStateOwner {
    /// Reclaims the allocation and closes its file after the last possible callback.
    fn drop(&mut self) {
        // SAFETY: This is the unique owner of the pointer from Box::into_raw.
        // Instance teardown (or failed construction) finishes all callbacks before
        // dropping this owner, so no references to the state remain.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) };
    }
}

impl CallbackState {
    /// Checks availability before any platform-extension failure or file creation.
    pub(super) fn check_availability(
        entry: &ash::Entry,
        extensions: &[&CStr],
    ) -> Result<(), HalError> {
        // SAFETY: The entry is loaded and this enumeration has no pointer arguments.
        let layers =
            unsafe { entry.enumerate_instance_layer_properties() }.map_err(|_| unavailable())?;
        let layer_names = layers
            .iter()
            .filter_map(|layer| layer.layer_name_as_c_str().ok())
            .collect::<Vec<_>>();
        if !layer_names.contains(&LAYER_NAME) {
            return Err(unavailable());
        }
        // SAFETY: The layer was enumerated above and its name is a static C string.
        let layer_extensions =
            unsafe { entry.enumerate_instance_extension_properties(Some(LAYER_NAME)) }
                .map_err(|_| unavailable())?;
        let layer_extension_names = layer_extensions
            .iter()
            .filter_map(|extension| extension.extension_name_as_c_str().ok())
            .collect::<Vec<_>>();
        if !available(&layer_names, extensions, &layer_extension_names) {
            return Err(unavailable());
        }
        Ok(())
    }

    /// Creates or appends to the log without truncating existing contents.
    pub(super) fn open(path: &Path) -> Result<CallbackStateOwner, HalError> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|error| {
                let _ = writeln!(
                    std::io::stderr(),
                    "yawgpu: cannot open YAWGPU_VULKAN_VALIDATION_LOG {}: {error}",
                    path.display()
                );
                HalError::BackendUnavailable { backend: BACKEND }
            })?;
        Ok(CallbackStateOwner::new(Self { file }))
    }
}

/// Formats one lossy UTF-8 line, with errors taking precedence over warnings.
fn format_line(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    id: Option<&[u8]>,
    message: &[u8],
) -> String {
    let severity = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "ERROR"
    } else {
        "WARNING"
    };
    let id = String::from_utf8_lossy(id.unwrap_or(b"-")).replace(['\r', '\n'], " ");
    let message = String::from_utf8_lossy(message).replace(['\r', '\n'], " ");
    format!("{severity} {id}: {message}\n")
}

/// Writes silently and always allows Vulkan to continue.
///
/// # Safety
/// Non-null data and string pointers must satisfy Vulkan's callback contract;
/// User data must be derived from the raw allocation held by a live
/// `CallbackStateOwner` for this entire call.
unsafe extern "system" fn callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    // All fallible operations below handle their errors, including poisoned locks.
    // There is no indexing, unwrap, expect, or user-provided Rust code on this path.
    // Allocation failure aborts rather than unwinding; catch_unwind is a backstop.
    let _ = std::panic::catch_unwind(|| {
        if data.is_null() || user_data.is_null() {
            return;
        }
        // SAFETY: Vulkan supplies live callback data. The state pointer comes from
        // Box::into_raw, and moving its owner does not retag the allocation. The
        // owner stays alive until after vkDestroyInstance (or failed creation).
        // Both data and state are only accessed through shared references.
        let (data, state) = unsafe { (&*data, &*user_data.cast::<CallbackState>()) };
        let id = if data.p_message_id_name.is_null() {
            None
        } else {
            // SAFETY: Non-null callback strings are NUL-terminated by Vulkan.
            Some(unsafe { CStr::from_ptr(data.p_message_id_name) }.to_bytes())
        };
        let message = if data.p_message.is_null() {
            &[][..]
        } else {
            // SAFETY: Non-null callback strings are NUL-terminated by Vulkan.
            unsafe { CStr::from_ptr(data.p_message) }.to_bytes()
        };
        let line = format_line(severity, id, message);
        let _guard = match WRITE_LOCK.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let _ = (&state.file).write_all(line.as_bytes());
    });
    vk::FALSE
}

/// Pure and file-backed tests, plus one explicitly ignored real-GPU test.
#[cfg(test)]
mod tests {
    use super::*;

    /// Temporary log directory removed when a test finishes, including on assertion failure.
    struct TestLog {
        /// Unique temporary directory owned by this test.
        directory: PathBuf,
        /// Log file within the owned directory.
        path: PathBuf,
    }

    impl TestLog {
        /// Creates an isolated temporary directory without changing environment variables.
        fn new() -> Self {
            /// Distinguishes parallel tests even if the system clock has coarse resolution.
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let timestamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let directory = std::env::temp_dir().join(format!(
                "yawgpu-validation-{}-{timestamp}-{id}",
                std::process::id()
            ));
            std::fs::create_dir(&directory).unwrap();
            Self {
                path: directory.join("validation.log"),
                directory,
            }
        }
    }

    impl Drop for TestLog {
        /// Removes only the test's log file and now-empty directory.
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
            let _ = std::fs::remove_dir(&self.directory);
        }
    }

    /// Unset and empty values preserve the default instance path.
    #[test]
    fn env_value_selects_only_nonempty_paths() {
        assert_eq!(path_from_env(None), None);
        assert_eq!(path_from_env(Some("".into())), None);
        assert_eq!(
            path_from_env(Some("validation.log".into())),
            Some("validation.log".into())
        );
    }

    /// Debug utils may come from the implementation or the validation layer.
    #[test]
    fn availability_requires_layer_and_either_extension_source() {
        let debug = [ash::ext::debug_utils::NAME];
        assert!(!available(&[], &debug, &debug));
        assert!(!available(&[LAYER_NAME], &[], &[]));
        assert!(available(&[LAYER_NAME], &[], &debug));
        assert!(available(&[LAYER_NAME], &debug, &[]));
        assert!(available(&[LAYER_NAME], &debug, &debug));
    }

    /// Formatting selects the highest severity and emits exactly one lossy line.
    #[test]
    fn lines_format_severity_id_and_lossy_single_line_text() {
        let warning = vk::DebugUtilsMessageSeverityFlagsEXT::WARNING;
        let error = vk::DebugUtilsMessageSeverityFlagsEXT::ERROR;
        assert_eq!(
            format_line(warning, Some(b"id"), b"message"),
            "WARNING id: message\n"
        );
        assert_eq!(
            format_line(error, Some(b"VUID-test"), b"message"),
            "ERROR VUID-test: message\n"
        );
        assert_eq!(
            format_line(warning | error, None, b"a\r\nb\nc\rd"),
            "ERROR -: a  b c d\n"
        );
        assert_eq!(
            format_line(error, Some(b"i\xff"), b"m\xff"),
            "ERROR i\u{fffd}: m\u{fffd}\n"
        );
        assert_eq!(
            format_line(warning, Some(b"i\r\nd"), b""),
            "WARNING i  d: \n"
        );
    }

    /// Validation adds debug utils once and leaves disabled extensions untouched.
    #[test]
    fn extensions_preserve_default_and_add_debug_utils_once() {
        let available = [
            vk::KHR_SURFACE_NAME,
            vk::KHR_WIN32_SURFACE_NAME,
            ash::ext::debug_utils::NAME,
        ];
        for enabled in [false, true] {
            let (names, flags) =
                super::super::instance_extension_config(&available, enabled).unwrap();
            let names = names
                .iter()
                .map(|&name| {
                    // SAFETY: The configuration returns only static, NUL-terminated extension names.
                    unsafe { CStr::from_ptr(name) }
                })
                .collect::<Vec<_>>();
            let mut expected = vec![vk::KHR_SURFACE_NAME, vk::KHR_WIN32_SURFACE_NAME];
            if enabled {
                expected.push(ash::ext::debug_utils::NAME);
            }
            assert_eq!(names, expected);
            assert_eq!(flags, vk::InstanceCreateFlags::empty());
        }
    }

    /// Opening creates an empty file; subsequent opens and callbacks only append.
    #[test]
    fn callback_appends_and_preserves_existing_contents() {
        let log = TestLog::new();
        drop(CallbackState::open(&log.path).unwrap());
        assert_eq!(std::fs::read(&log.path).unwrap(), b"");
        std::fs::write(&log.path, b"existing\n").unwrap();
        for _ in 0..2 {
            let state = CallbackState::open(&log.path).unwrap();
            let info = state.create_info();
            assert_eq!(
                info.message_severity,
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
            );
            assert_eq!(
                info.message_type,
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
            );
            let data = vk::DebugUtilsMessengerCallbackDataEXT::default()
                .message_id_name(c"VUID-test")
                .message(c"a\r\nb");
            // SAFETY: Callback data, strings, and raw-owned state are live for this call.
            assert_eq!(
                unsafe {
                    callback(
                        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                        info.message_type,
                        &data,
                        info.p_user_data,
                    )
                },
                vk::FALSE
            );
        }
        assert_eq!(
            std::fs::read_to_string(&log.path).unwrap(),
            "existing\nERROR VUID-test: a  b\nERROR VUID-test: a  b\n"
        );
    }

    /// Moving the owner preserves callback access, and dropping it closes the file.
    #[test]
    fn callback_owner_survives_moves_and_closes_file() {
        let log = TestLog::new();
        let owner = CallbackStateOwner::new(CallbackState {
            file: OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log.path)
                .unwrap(),
        });
        let user_data = owner.create_info().p_user_data;
        let owner = std::sync::Arc::new(owner);
        let data = vk::DebugUtilsMessengerCallbackDataEXT::default().message(c"after move");
        // SAFETY: The raw allocation is still owned by owner, and callback data and
        // its static string remain live throughout this call after the owner moved.
        assert_eq!(
            unsafe {
                callback(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                    &data,
                    user_data,
                )
            },
            vk::FALSE
        );
        assert_eq!(
            std::fs::read_to_string(&log.path).unwrap(),
            "WARNING -: after move\n"
        );
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            assert!(OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&log.path)
                .is_err());
        }
        drop(owner);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // An exclusive open fails if the owner's append handle was leaked.
            drop(
                OpenOptions::new()
                    .read(true)
                    .share_mode(0)
                    .open(&log.path)
                    .unwrap(),
            );
        }
        std::fs::remove_file(&log.path).unwrap();
    }

    /// Null optional data and write failures do not abort Vulkan or unwind.
    #[test]
    fn callback_ignores_missing_data_and_write_errors() {
        let log = TestLog::new();
        std::fs::write(&log.path, b"unchanged").unwrap();
        let state = CallbackStateOwner::new(CallbackState {
            file: File::open(&log.path).unwrap(),
        });
        let info = state.create_info();
        let data = vk::DebugUtilsMessengerCallbackDataEXT::default();
        for (data, user_data) in [
            (&data as *const _, info.p_user_data),
            (std::ptr::null(), info.p_user_data),
            (&data as *const _, std::ptr::null_mut()),
        ] {
            // SAFETY: Non-null pointers reference live values; null pointers are explicitly handled.
            assert_eq!(
                unsafe { callback(info.message_severity, info.message_type, data, user_data) },
                vk::FALSE
            );
        }
        assert_eq!(std::fs::read(&log.path).unwrap(), b"unchanged");
    }

    /// Concurrent callbacks sharing different open file handles preserve every complete line.
    #[test]
    fn callback_serializes_threads_and_instances() {
        let log = TestLog::new();
        let first = CallbackState::open(&log.path).unwrap();
        let second = CallbackState::open(&log.path).unwrap();
        std::thread::scope(|scope| {
            for state in [&first, &second, &first, &second] {
                scope.spawn(move || {
                    let info = state.create_info();
                    let data = vk::DebugUtilsMessengerCallbackDataEXT::default()
                        .message_id_name(c"id")
                        .message(c"concurrent message");
                    for _ in 0..100 {
                        // SAFETY: Scoped threads keep the raw-owned state, callback data,
                        // and static C strings alive; the callback serializes file writes.
                        assert_eq!(
                            unsafe {
                                callback(
                                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                                    info.message_type,
                                    &data,
                                    info.p_user_data,
                                )
                            },
                            vk::FALSE
                        );
                    }
                });
            }
        });
        let contents = std::fs::read_to_string(&log.path).unwrap();
        assert_eq!(contents.lines().count(), 400);
        assert!(contents
            .lines()
            .all(|line| line == "WARNING id: concurrent message"));
    }

    /// The real layer records a missing-pipeline draw before all Vulkan objects are destroyed.
    #[test]
    #[ignore = "requires a Vulkan GPU and VK_LAYER_KHRONOS_validation"]
    fn vulkan_validation_log_records_vuid_for_invalid_draw() {
        let log = TestLog::new();
        {
            let instance = super::super::VulkanInstance::new_with_validation_log(Some(&log.path))
                .expect("validation instance");
            let adapter = instance
                .enumerate_adapters()
                .into_iter()
                .next()
                .expect("Vulkan adapter");
            let device = adapter.create_device().expect("Vulkan device");
            let raw = &device.inner.device;
            // SAFETY: All handles below belong to this live device, are used on this
            // thread only, and are destroyed after queue completion. The one intentional
            // validity violation is cmd_draw without a graphics pipeline (VUID-vkCmdDraw-None-08606).
            // End that buffer to capture the error, then reset it before submitting a
            // valid empty buffer: invalid drawing must never execute on the GPU.
            unsafe {
                let pool = raw
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(device.inner.queue_family_index),
                        None,
                    )
                    .unwrap();
                let buffer = raw
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                let subpasses = [vk::SubpassDescription::default()
                    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)];
                let render_pass = raw
                    .create_render_pass(
                        &vk::RenderPassCreateInfo::default().subpasses(&subpasses),
                        None,
                    )
                    .unwrap();
                let framebuffer = raw
                    .create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(render_pass)
                            .width(1)
                            .height(1)
                            .layers(1),
                        None,
                    )
                    .unwrap();
                raw.begin_command_buffer(buffer, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                let area = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: 1,
                        height: 1,
                    },
                };
                raw.cmd_begin_render_pass(
                    buffer,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(render_pass)
                        .framebuffer(framebuffer)
                        .render_area(area),
                    vk::SubpassContents::INLINE,
                );
                raw.cmd_draw(buffer, 3, 1, 0, 0);
                raw.cmd_end_render_pass(buffer);
                raw.end_command_buffer(buffer).unwrap();
                raw.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                    .unwrap();
                raw.begin_command_buffer(buffer, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                raw.end_command_buffer(buffer).unwrap();
                let buffers = [buffer];
                let submits = [vk::SubmitInfo::default().command_buffers(&buffers)];
                let queue = device.queue.inner.queue;
                raw.queue_submit(queue, &submits, vk::Fence::null())
                    .unwrap();
                raw.queue_wait_idle(queue).unwrap();
                raw.destroy_command_pool(pool, None);
                raw.destroy_framebuffer(framebuffer, None);
                raw.destroy_render_pass(render_pass, None);
            }
        }
        let contents = std::fs::read_to_string(&log.path).unwrap();
        assert!(
            contents
                .lines()
                .any(|line| line.starts_with("ERROR ") && line.contains("VUID-vkCmdDraw-")),
            "missing validation error: {contents}"
        );
    }
}
