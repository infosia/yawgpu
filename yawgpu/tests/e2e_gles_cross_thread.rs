#![cfg(feature = "gles")]
//! A GLES device must keep working when it is used from, or outlives, a thread
//! other than the one that created it.
//!
//! WebGPU objects are free-threaded: a consumer may create a device on a worker
//! thread and use or release it anywhere. Two platform rules make that hard
//! for a GL backend, and each test below pins one of them:
//!
//! - A GL context can be current to only one thread at a time
//!   (`wglMakeCurrent` / `eglMakeCurrent` fail while it is current elsewhere),
//!   so a context left current on the creating thread blocks every other one.
//! - On Windows, a window is destroyed when the thread that created it exits.
//!   The WGL path renders through a hidden helper window, so a device whose
//!   creating thread has exited loses its drawable.
//!
//! Both tests run on any GLES backend (EGL or WGL); the WGL-specific window
//! rule is the one D10 in `specs/tracking/backlog.md` tracked.

use std::sync::mpsc;
use std::thread;

use yawgpu_hal::gles::GlesInstance;
use yawgpu_hal::{HalBufferUsage, HalDevice, HalInstance, HalQueue};
use yawgpu_test::{real_backend_available, RealBackend};

/// Creates a GLES instance, device and queue on the calling thread.
fn create_device() -> (HalInstance, HalDevice, HalQueue) {
    let instance = HalInstance::Gles(GlesInstance::new().expect("GLES instance"));
    let adapter = instance
        .enumerate_adapters()
        .into_iter()
        .next()
        .expect("adapter");
    let device = adapter.create_device().expect("device");
    let queue = device.queue();
    (instance, device, queue)
}

/// Does real GL work on the calling thread: a buffer upload and read-back,
/// then an empty submit and a queue drain. Every step must succeed.
fn exercise(device: &HalDevice, queue: &HalQueue, seed: u8) {
    let data: Vec<u8> = (0..64u8).map(|i| i.wrapping_add(seed)).collect();
    let buffer = device
        .create_buffer(
            data.len() as u64,
            HalBufferUsage {
                copy_src: true,
                copy_dst: true,
                ..HalBufferUsage::default()
            },
        )
        .expect("create buffer");
    buffer.write(0, &data).expect("buffer write");
    assert_eq!(
        buffer.read(0, data.len() as u64).expect("buffer read"),
        data,
        "buffer contents"
    );
    drop(buffer);
    queue.submit_empty().expect("empty submit");
    queue.wait_idle().expect("wait idle");
}

fn require_gles() {
    assert!(
        real_backend_available(RealBackend::Gles),
        "GLES backend not available; on Windows set YAWGPU_GLES_BACKEND=wgl \
         (see specs/blocks/67-gles-backend.md). Without a real GLES adapter \
         this test cannot verify the GLES execution path."
    );
}

#[test]
#[ignore = "real-backend smoke tests are manually run with backend features"]
fn gles_device_outlives_its_creating_thread() {
    require_gles();

    // The creating thread does real work, then exits. On WGL its helper
    // window would be destroyed with it.
    let (instance, device, queue) = thread::spawn(|| {
        let (instance, device, queue) = create_device();
        exercise(&device, &queue, 1);
        (instance, device, queue)
    })
    .join()
    .expect("creator thread");

    // Use and release the device on this thread only after its creator is
    // gone.
    exercise(&device, &queue, 2);
    drop(queue);
    drop(device);
    drop(instance);
}

#[test]
#[ignore = "real-backend smoke tests are manually run with backend features"]
fn gles_device_used_from_another_thread_while_creator_is_alive() {
    require_gles();

    let (to_main, from_creator) = mpsc::channel();
    let (to_creator, from_main) = mpsc::channel::<(HalInstance, HalDevice, HalQueue)>();

    // The creator does real work, hands the device over, and stays alive
    // until it gets the device back, so the hand-off below happens while the
    // creating thread still exists.
    let creator = thread::spawn(move || {
        let (instance, device, queue) = create_device();
        exercise(&device, &queue, 1);
        to_main
            .send((instance, device, queue))
            .expect("send device to main");
        let (instance, device, queue) = from_main.recv().expect("device back from main");
        // Ping-pong: the creator must be able to use it again afterwards.
        exercise(&device, &queue, 3);
        drop(queue);
        drop(device);
        drop(instance);
    });

    let (instance, device, queue) = from_creator.recv().expect("device from creator");
    exercise(&device, &queue, 2);
    to_creator
        .send((instance, device, queue))
        .expect("send device back to creator");
    creator.join().expect("creator thread");
}
