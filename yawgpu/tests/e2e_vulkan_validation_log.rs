#![cfg(feature = "vulkan")]
//! Block 181: `YAWGPU_VULKAN_VALIDATION_LOG` appends the Khronos validation
//! layer's warnings and errors to a file, silently, without truncating it.
//!
//! The variable is read by `VulkanInstance::new`, so each case runs its
//! workload in a child process (this same test binary, selected by
//! `CHILD_ENV`) with a controlled environment, and the parent checks the log
//! file and the child's stdout/stderr. These are the request's acceptance
//! criteria 2–5; criterion 1 (no layer in the loader call chain without the
//! variable) is checked by hand with `VK_LOADER_DEBUG=layer`.
//!
//! The tests need the Vulkan SDK's `VK_LAYER_KHRONOS_validation`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use yawgpu_hal::vulkan::VulkanInstance;
use yawgpu_hal::{HalBufferUsage, HalInstance};
use yawgpu_test::{real_backend_skip_reason, RealBackend};

/// Selects the child half and its mode: `workload` or `expect-unavailable`.
const CHILD_ENV: &str = "YAWGPU_E2E_VULKAN_VALIDATION_LOG_CHILD";
const LOG_ENV: &str = "YAWGPU_VULKAN_VALIDATION_LOG";
const CHILD_TEST: &str = "vulkan_validation_log_child";
const UNAVAILABLE_LINE: &str = "yawgpu: VK_LAYER_KHRONOS_validation is not available";
const BEST_PRACTICES: &str = "VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT";

/// Environment the parent may have set that would change what the layer
/// loads or prints; every child starts without them.
const INHERITED_LAYER_ENV: &[&str] = &[
    "VK_INSTANCE_LAYERS",
    "VK_LOADER_DEBUG",
    "VK_LOADER_LAYERS_ENABLE",
    "VK_LOADER_LAYERS_DISABLE",
    "VK_LOADER_LAYERS_ALLOW",
    "VK_KHRONOS_VALIDATION_ENABLES",
    "VK_KHRONOS_VALIDATION_DEBUG_ACTION",
    "VK_KHRONOS_VALIDATION_LOG_FILENAME",
    LOG_ENV,
];

/// The child half. `workload`: an instance, a device, a buffer upload and
/// read-back, and an empty submit — the device-level work a fixture does.
/// `expect-unavailable`: instance creation must fail.
#[test]
#[ignore = "child process of the validation-log tests"]
fn vulkan_validation_log_child() {
    let Ok(mode) = std::env::var(CHILD_ENV) else {
        return;
    };
    match mode.as_str() {
        "workload" => {
            let instance = HalInstance::Vulkan(VulkanInstance::new().expect("Vulkan instance"));
            let adapter = instance
                .enumerate_adapters()
                .into_iter()
                .next()
                .expect("adapter");
            let device = adapter.create_device().expect("device");
            let queue = device.queue();
            let data: Vec<u8> = (0..=255u8).collect();
            let buffer = device
                .create_buffer(
                    data.len() as u64,
                    HalBufferUsage {
                        copy_src: true,
                        copy_dst: true,
                        ..HalBufferUsage::default()
                    },
                )
                .expect("buffer");
            buffer.write(0, &data).expect("buffer write");
            assert_eq!(buffer.read(0, data.len() as u64).expect("read"), data);
            queue.submit_empty().expect("submit");
            queue.wait_idle().expect("wait idle");
            drop(buffer);
            drop(queue);
            drop(device);
            drop(adapter);
            drop(instance);
        }
        "expect-unavailable" => {
            assert!(
                VulkanInstance::new().is_err(),
                "instance creation must fail without the validation layer"
            );
        }
        other => panic!("unknown child mode {other:?}"),
    }
}

/// Runs the child in `mode` with the log at `log` plus `extra` env.
fn run_child(mode: &str, log: &Path, extra: &[(&str, &str)]) -> Output {
    let mut command = Command::new(std::env::current_exe().expect("test binary path"));
    for name in INHERITED_LAYER_ENV {
        command.env_remove(name);
    }
    command.env(CHILD_ENV, mode).env(LOG_ENV, log).args([
        "--exact",
        "--ignored",
        "--test-threads=1",
        CHILD_TEST,
    ]);
    for (name, value) in extra {
        command.env(name, value);
    }
    command.output().expect("spawn child test process")
}

/// Asserts the child passed, and that neither stream carries a line from the
/// validation layer or from yawgpu's validation-log path.
fn assert_child_clean(output: &Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "child failed: {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status
    );
    for (name, text) in [("stdout", &stdout), ("stderr", &stderr)] {
        for needle in ["Validation", "VUID-", "BestPractices", "yawgpu: "] {
            assert!(
                !text.contains(needle),
                "child {name} has a validation/yawgpu line ({needle:?}):\n{text}"
            );
        }
    }
}

/// Every line must be `<ERROR|WARNING> <id>: <message>`. The id may contain
/// spaces (the loader's own messages use `Loader Message`), so only its
/// presence is checked.
fn log_lines(log: &Path) -> Vec<String> {
    let text = fs::read_to_string(log).expect("read validation log");
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();
    for line in &lines {
        let rest = line
            .strip_prefix("ERROR ")
            .or_else(|| line.strip_prefix("WARNING "))
            .unwrap_or_else(|| panic!("line without a severity: {line:?}"));
        let (id, _message) = rest
            .split_once(": ")
            .unwrap_or_else(|| panic!("line without `<id>: `: {line:?}"));
        assert!(!id.is_empty(), "empty message id in {line:?}");
    }
    lines
}

/// A not-yet-existing log path in a directory owned by one test; the file and
/// the directory are removed when the guard drops, also after a failed
/// assertion.
struct TempLog {
    dir: PathBuf,
    path: PathBuf,
}

impl std::ops::Deref for TempLog {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempLog {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(&self.dir);
    }
}

fn fresh_log(name: &str) -> TempLog {
    let dir = std::env::temp_dir().join(format!(
        "yawgpu-e2e-validation-log-{}-{name}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join("validation.log");
    let _ = fs::remove_file(&path);
    TempLog { dir, path }
}

fn skip() -> bool {
    real_backend_skip_reason(RealBackend::Vulkan).is_some()
}

/// Criterion 2: a valid program exits 0, the log exists and is empty, and
/// neither output stream has a layer or yawgpu line.
///
/// The workload has no draw. Render-path coverage (pipelines, render passes,
/// descriptor sets) comes from running every `e2e_vulkan_*` target with
/// `YAWGPU_VULKAN_VALIDATION_LOG` set and requiring the shared log to stay
/// empty (see Block 181 "Verification").
#[test]
#[ignore = "real-backend test; needs the Vulkan SDK validation layer"]
fn vulkan_validation_log_valid_program_leaves_empty_file() {
    if skip() {
        return;
    }
    let log = fresh_log("valid");
    let output = run_child("workload", &log, &[]);
    assert_child_clean(&output);
    assert!(log.exists(), "log file must exist once the layer loaded");
    let lines = log_lines(&log);
    assert!(
        lines.is_empty(),
        "valid program logged:\n{}",
        lines.join("\n")
    );
}

/// Criterion 3: with Best Practices the log gets well-formed lines, and the
/// layer still prints nothing.
#[test]
#[ignore = "real-backend test; needs the Vulkan SDK validation layer"]
fn vulkan_validation_log_best_practices_lines_go_to_file_only() {
    if skip() {
        return;
    }
    let log = fresh_log("best-practices");
    let output = run_child(
        "workload",
        &log,
        &[("VK_KHRONOS_VALIDATION_ENABLES", BEST_PRACTICES)],
    );
    assert_child_clean(&output);
    assert!(
        !log_lines(&log).is_empty(),
        "Best Practices run logged nothing"
    );
}

/// Criterion 4: a second process appends; the first process's lines survive.
#[test]
#[ignore = "real-backend test; needs the Vulkan SDK validation layer"]
fn vulkan_validation_log_second_process_appends() {
    if skip() {
        return;
    }
    let log = fresh_log("append");
    let extra = [("VK_KHRONOS_VALIDATION_ENABLES", BEST_PRACTICES)];

    assert_child_clean(&run_child("workload", &log, &extra));
    let first = log_lines(&log);
    assert!(!first.is_empty(), "first process logged nothing");

    // Measure the second process alone, in its own file, then run it again
    // against the shared file: the shared count must be the sum.
    let alone = fresh_log("append-second-alone");
    assert_child_clean(&run_child("workload", &alone, &extra));
    let second_alone = log_lines(&alone).len();

    assert_child_clean(&run_child("workload", &log, &extra));
    let both = log_lines(&log);
    assert_eq!(
        both.len(),
        first.len() + second_alone,
        "line count after two processes is not the sum"
    );
    assert_eq!(
        &both[..first.len()],
        &first[..],
        "the second process changed the first process's lines"
    );
}

/// Criterion 5: with the layer disabled in the loader, instance creation
/// fails, stderr has the one yawgpu line, and no log file is created.
#[test]
#[ignore = "real-backend test; needs the Vulkan SDK validation layer"]
fn vulkan_validation_log_missing_layer_fails_without_creating_file() {
    if skip() {
        return;
    }
    let log = fresh_log("missing-layer");
    let output = run_child(
        "expect-unavailable",
        &log,
        &[("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")],
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "child failed: {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status
    );
    assert_eq!(
        stderr
            .lines()
            .filter(|line| *line == UNAVAILABLE_LINE)
            .count(),
        1,
        "stderr must carry the unavailable line exactly once:\n{stderr}"
    );
    assert!(
        !log.exists(),
        "no log file may be created without the layer"
    );
}
