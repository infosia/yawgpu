//! Real-Metal e2e for TBDR multi-subpass deferred rendering (Slice 2.7a).
//!
//! Two color attachments, two subpasses. Subpass 0 writes attachment 0 (the
//! "g-buffer") = (0.5, 0.0, 0.0, 1.0). Subpass 1 reads attachment 0 as an
//! `input_attachment` (Metal `[[color(0)]]` programmable-blend tile read) and
//! writes attachment 1 (the final target) = loaded + (0.0, 0.25, 0.0, 0.0). The
//! fragment writes its subpass's GLOBAL color slot via `@location(N)`. Reading the
//! input requires real GPU execution + readback, so the value (128, 64, 0, 255) at
//! the final attachment proves the input_attachment color-slot map + Metal
//! programmable blending work end to end.
//!
//! Gated on `metal` + `tiled`; run with Metal API validation on:
//! `MTL_DEBUG_LAYER=1 cargo test -p yawgpu --features metal,tiled --test e2e_metal_tiled -- --ignored`
//! Without it, `metal_tiled_depth_used_only_by_first_subpass` cannot fail: Metal
//! API validation is what aborts when a subpass pipeline does not declare every
//! attachment format the pass binds (Block 174).

#![cfg(all(feature = "metal", feature = "tiled"))]

use std::os::raw::c_void;

use yawgpu::{
    native, YaWGPUAttachmentLayout, YaWGPUInstanceBackendSelect, YaWGPUSubpassColorAttachment,
    YaWGPUSubpassDependency, YaWGPUSubpassDependencyType_ColorToInput,
    YaWGPUSubpassDepthStencilAttachment, YaWGPUSubpassInputAttachment, YaWGPUSubpassLayout,
    YaWGPUSubpassPassLayout, YaWGPUSubpassPassLayoutDescriptor, YaWGPUSubpassRenderPassDescriptor,
    YaWGPUSubpassRenderPipelineDescriptor, YAWGPU_INSTANCE_BACKEND_METAL,
    YAWGPU_STYPE_INSTANCE_BACKEND_SELECT,
};
use yawgpu_test::{real_backend_skip_reason, wait, RealBackend};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;
const BYTES_PER_PIXEL: usize = 4;
const BYTES_PER_ROW: u32 = 256;
const ROW_BYTES: usize = WIDTH as usize * BYTES_PER_PIXEL;
const READBACK_SIZE: usize = BYTES_PER_ROW as usize * HEIGHT as usize;
const DEPTH_FORMAT: native::WGPUTextureFormat = native::WGPUTextureFormat_Depth32Float;

// Fullscreen triangle covering the 16x16 target (clip-space, no vertex buffer).
const WRITE_SHADER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -3.0), vec2(-1.0, 1.0), vec2(3.0, 1.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
  return vec4<f32>(0.5, 0.0, 0.0, 1.0);
}
"#;

const LOAD_SHADER: &str = r#"
enable chromium_internal_input_attachments;

@group(0) @binding(0) @input_attachment_index(0) var gbuffer: input_attachment<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -3.0), vec2(-1.0, 1.0), vec2(3.0, 1.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}

@fragment
fn fs() -> @location(1) vec4<f32> {
  return inputAttachmentLoad(gbuffer) + vec4<f32>(0.0, 0.25, 0.0, 0.0);
}
"#;

#[test]
#[ignore = "requires a real Metal device"]
fn metal_tiled_deferred_reads_input_attachment() {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        eprintln!("skipping: no real Metal device");
        return;
    }

    unsafe {
        let instance = create_metal_instance();
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter);
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = std::sync::Arc::clone(&errors);
        yawgpu::testing_set_uncaptured_error_callback(
            device,
            Some(move |error| captured.lock().expect("lock").push(format!("{error:?}"))),
        );
        let queue = yawgpu::wgpuDeviceGetQueue(device);

        let readback = run_deferred(device, queue, native::WGPUTextureUsage_RenderAttachment);
        let pixels = read_unpacked_texture_buffer(instance, readback);

        // Final attachment = g-buffer (0.5, 0, 0) + (0, 0.25, 0) = (0.5, 0.25, 0, 1).
        // Reading the g-buffer back as an input attachment proves the color-slot map
        // + Metal programmable-blend tile read work end to end.
        // 0.5 → rgba8unorm = 0.5 * 255 = 127.5 is the exact unorm tie midpoint, so R
        // is device-defined as 127 (truncate) or 128 (round); accept either with a
        // ±1 per-channel tolerance.
        let expected = [128u8, 64, 0, 255];
        assert!(
            approx_contains_pixel(&pixels, expected, 1),
            "expected {:?} (±1) from the input-attachment read; distinct = {:?}",
            expected,
            distinct_pixels(&pixels)
        );
        assert!(
            errors.lock().expect("lock").is_empty(),
            "device errors: {:?}",
            errors.lock().expect("lock")
        );

        yawgpu::wgpuBufferRelease(readback);
        yawgpu::wgpuQueueRelease(queue);
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

/// Block 115 F7: subpass 1 draws with `setIndexBuffer` + `drawIndexed`; the
/// index buffer must reach the HAL and produce the same result as a plain draw.
#[test]
#[ignore = "requires a real Metal device"]
fn metal_tiled_deferred_indexed_draw_reads_input_attachment() {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        return;
    }
    unsafe {
        let instance = create_metal_instance();
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter);
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = std::sync::Arc::clone(&errors);
        yawgpu::testing_set_uncaptured_error_callback(
            device,
            Some(move |error| captured.lock().expect("lock").push(format!("{error:?}"))),
        );
        let queue = yawgpu::wgpuDeviceGetQueue(device);
        let readback = run_deferred_with(
            device,
            queue,
            native::WGPUTextureUsage_RenderAttachment,
            true,
            false,
        );
        let pixels = read_unpacked_texture_buffer(instance, readback);
        assert!(
            errors.lock().expect("lock").is_empty(),
            "device errors: {:?}",
            errors.lock().expect("lock")
        );
        let expected = [128u8, 64, 0, 255];
        assert!(
            approx_contains_pixel(&pixels, expected, 1),
            "expected {:?} (±1) from the indexed subpass draw; distinct = {:?}",
            expected,
            distinct_pixels(&pixels)
        );
        yawgpu::wgpuBufferRelease(readback);
        yawgpu::wgpuQueueRelease(queue);
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

/// Slice 3a: the g-buffer subpass intermediate is a **transient** (memoryless)
/// attachment. On Metal it is allocated `MTLStorageMode::Memoryless` (on-tile, no
/// DRAM backing) — the TBDR bandwidth payoff — yet subpass 1 must still read it as
/// an input attachment and produce the identical result, proving memoryless tile
/// storage round-trips through the color-slot map exactly like a normal attachment.
#[test]
#[ignore = "requires a real Metal device"]
fn metal_tiled_deferred_reads_transient_input_attachment() {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        eprintln!("skipping: no real Metal device");
        return;
    }

    unsafe {
        let instance = create_metal_instance();
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter);
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = std::sync::Arc::clone(&errors);
        yawgpu::testing_set_uncaptured_error_callback(
            device,
            Some(move |error| captured.lock().expect("lock").push(format!("{error:?}"))),
        );
        let queue = yawgpu::wgpuDeviceGetQueue(device);

        let readback = run_deferred(
            device,
            queue,
            native::WGPUTextureUsage_RenderAttachment
                | native::WGPUTextureUsage_TransientAttachment,
        );
        let pixels = read_unpacked_texture_buffer(instance, readback);

        assert!(
            errors.lock().expect("lock").is_empty(),
            "device errors: {:?}",
            errors.lock().expect("lock")
        );
        let expected = [128u8, 64, 0, 255];
        assert!(
            approx_contains_pixel(&pixels, expected, 1),
            "expected {:?} (±1) from the transient input-attachment read; distinct = {:?}",
            expected,
            distinct_pixels(&pixels)
        );

        yawgpu::wgpuBufferRelease(readback);
        yawgpu::wgpuQueueRelease(queue);
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

/// Block 174: the layout has a depth attachment that only subpass 0 uses. Subpass
/// 0 draws at z = 0.5 with `depthCompare = Less` and depth writes; subpass 1's
/// pipeline has no depth-stencil state and draws at z = 0.9. On Metal the pass
/// binds the depth attachment for both subpasses, so the subpass-1 pipeline must
/// declare its format (API validation, `MTL_DEBUG_LAYER=1`) and must not depth
/// test, which would reject every subpass-1 fragment (0.9 is not less than 0.5).
#[test]
#[ignore = "requires a real Metal device"]
fn metal_tiled_depth_used_only_by_first_subpass() {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        eprintln!("skipping: no real Metal device");
        return;
    }

    unsafe {
        let instance = create_metal_instance();
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter);
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = std::sync::Arc::clone(&errors);
        yawgpu::testing_set_uncaptured_error_callback(
            device,
            Some(move |error| captured.lock().expect("lock").push(format!("{error:?}"))),
        );
        let queue = yawgpu::wgpuDeviceGetQueue(device);

        let readback = run_deferred_with(
            device,
            queue,
            native::WGPUTextureUsage_RenderAttachment,
            false,
            true,
        );
        let pixels = read_unpacked_texture_buffer(instance, readback);

        assert!(
            errors.lock().expect("lock").is_empty(),
            "device errors: {:?}",
            errors.lock().expect("lock")
        );
        let expected = [128u8, 64, 0, 255];
        assert!(
            approx_contains_pixel(&pixels, expected, 1),
            "expected {:?} (±1): subpass 1 must draw past subpass 0's depth; distinct = {:?}",
            expected,
            distinct_pixels(&pixels)
        );

        yawgpu::wgpuBufferRelease(readback);
        yawgpu::wgpuQueueRelease(queue);
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

/// Block 175: Metal binds every subpass's attachments in one render pass, which
/// needs one sample count. A layout with a 4x subpass followed by a 1x subpass is
/// rejected with a device error instead of reaching Metal.
#[test]
#[ignore = "requires a real Metal device"]
fn metal_tiled_rejects_mixed_sample_count_layout() {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        eprintln!("skipping: no real Metal device");
        return;
    }

    unsafe {
        let instance = create_metal_instance();
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter);
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = std::sync::Arc::clone(&errors);
        yawgpu::testing_set_uncaptured_error_callback(
            device,
            Some(move |error| captured.lock().expect("lock").push(format!("{error:?}"))),
        );

        let colors = [
            YaWGPUAttachmentLayout {
                format: native::WGPUTextureFormat_RGBA8Unorm,
                sampleCount: 4,
            },
            YaWGPUAttachmentLayout {
                format: native::WGPUTextureFormat_RGBA8Unorm,
                sampleCount: 1,
            },
        ];
        let subpass0_colors = [0u32];
        let subpass1_colors = [1u32];
        let subpasses = [
            YaWGPUSubpassLayout {
                colorAttachmentIndices: subpass0_colors.as_ptr(),
                colorAttachmentIndexCount: subpass0_colors.len(),
                usesDepthStencil: 0,
                inputAttachments: std::ptr::null(),
                inputAttachmentCount: 0,
            },
            YaWGPUSubpassLayout {
                colorAttachmentIndices: subpass1_colors.as_ptr(),
                colorAttachmentIndexCount: subpass1_colors.len(),
                usesDepthStencil: 0,
                inputAttachments: std::ptr::null(),
                inputAttachmentCount: 0,
            },
        ];
        let descriptor = YaWGPUSubpassPassLayoutDescriptor {
            nextInChain: std::ptr::null(),
            label: empty_string_view(),
            colorAttachments: colors.as_ptr(),
            colorAttachmentCount: colors.len(),
            depthStencilAttachment: std::ptr::null(),
            subpasses: subpasses.as_ptr(),
            subpassCount: subpasses.len(),
            dependencies: std::ptr::null(),
            dependencyCount: 0,
        };
        let layout = yawgpu::yawgpuDeviceCreateSubpassPassLayout(device, &descriptor);

        let errors = errors.lock().expect("lock").clone();
        assert!(
            errors.iter().any(|error| error.contains(
                "subpass pass layout attachments must share one sample count on this backend"
            )),
            "expected the Block 175 layout error; got {errors:?}"
        );

        if !layout.is_null() {
            yawgpu::yawgpuSubpassPassLayoutRelease(layout);
        }
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

unsafe fn create_metal_instance() -> native::WGPUInstance {
    let mut backend = YaWGPUInstanceBackendSelect {
        chain: native::WGPUChainedStruct {
            next: std::ptr::null_mut(),
            sType: YAWGPU_STYPE_INSTANCE_BACKEND_SELECT,
        },
        backend: YAWGPU_INSTANCE_BACKEND_METAL,
    };
    let descriptor = native::WGPUInstanceDescriptor {
        nextInChain: (&mut backend.chain) as *mut native::WGPUChainedStruct,
        requiredFeatureCount: 0,
        requiredFeatures: std::ptr::null(),
        requiredLimits: std::ptr::null(),
    };
    let instance = yawgpu::wgpuCreateInstance(&descriptor);
    assert!(!instance.is_null());
    instance
}

unsafe fn request_adapter(instance: native::WGPUInstance) -> native::WGPUAdapter {
    let mut adapter: native::WGPUAdapter = std::ptr::null();
    let callback_info = native::WGPURequestAdapterCallbackInfo {
        nextInChain: std::ptr::null_mut(),
        mode: native::WGPUCallbackMode_AllowProcessEvents,
        callback: Some(request_adapter_callback),
        userdata1: (&mut adapter as *mut native::WGPUAdapter).cast(),
        userdata2: std::ptr::null_mut(),
    };
    let future = yawgpu::wgpuInstanceRequestAdapter(instance, std::ptr::null(), callback_info);
    wait(instance, future);
    assert!(!adapter.is_null());
    adapter
}

unsafe fn request_device(
    instance: native::WGPUInstance,
    adapter: native::WGPUAdapter,
) -> native::WGPUDevice {
    let mut device: native::WGPUDevice = std::ptr::null();
    let callback_info = native::WGPURequestDeviceCallbackInfo {
        nextInChain: std::ptr::null_mut(),
        mode: native::WGPUCallbackMode_AllowProcessEvents,
        callback: Some(request_device_callback),
        userdata1: (&mut device as *mut native::WGPUDevice).cast(),
        userdata2: std::ptr::null_mut(),
    };
    let future = yawgpu::wgpuAdapterRequestDevice(adapter, std::ptr::null(), callback_info);
    wait(instance, future);
    assert!(!device.is_null());
    device
}

unsafe extern "C" fn request_adapter_callback(
    status: native::WGPURequestAdapterStatus,
    adapter: native::WGPUAdapter,
    _message: native::WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    assert_eq!(status, native::WGPURequestAdapterStatus_Success);
    *(userdata1 as *mut native::WGPUAdapter) = adapter;
}

unsafe extern "C" fn request_device_callback(
    status: native::WGPURequestDeviceStatus,
    device: native::WGPUDevice,
    _message: native::WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    assert_eq!(status, native::WGPURequestDeviceStatus_Success);
    *(userdata1 as *mut native::WGPUDevice) = device;
}

unsafe fn run_deferred(
    device: native::WGPUDevice,
    queue: native::WGPUQueue,
    gbuffer_usage: native::WGPUTextureUsage,
) -> native::WGPUBuffer {
    run_deferred_with(device, queue, gbuffer_usage, false, false)
}

/// `indexed`: subpass 1 draws through `setIndexBuffer` + `drawIndexed`
/// (Block 115 F7) instead of a plain draw.
/// `depth`: the layout gains a Depth32Float attachment used only by subpass 0,
/// which draws at z = 0.5 with `Less` + depth writes; subpass 1 draws at z = 0.9
/// with no depth-stencil state (Block 174).
unsafe fn run_deferred_with(
    device: native::WGPUDevice,
    queue: native::WGPUQueue,
    gbuffer_usage: native::WGPUTextureUsage,
    indexed: bool,
    depth: bool,
) -> native::WGPUBuffer {
    let layout = create_two_subpass_input_layout(device, depth);
    let (write_shader, load_shader) = if depth {
        (
            WRITE_SHADER.replace("vec4<f32>(p[i], 0.0, 1.0)", "vec4<f32>(p[i], 0.5, 1.0)"),
            LOAD_SHADER.replace("vec4<f32>(p[i], 0.0, 1.0)", "vec4<f32>(p[i], 0.9, 1.0)"),
        )
    } else {
        (WRITE_SHADER.to_owned(), LOAD_SHADER.to_owned())
    };
    let depth_state = native::WGPUDepthStencilState {
        nextInChain: std::ptr::null_mut(),
        format: DEPTH_FORMAT,
        depthWriteEnabled: native::WGPUOptionalBool_True,
        depthCompare: native::WGPUCompareFunction_Less,
        stencilFront: stencil_face(),
        stencilBack: stencil_face(),
        stencilReadMask: 0xFFFF_FFFF,
        stencilWriteMask: 0xFFFF_FFFF,
        depthBias: 0,
        depthBiasSlopeScale: 0.0,
        depthBiasClamp: 0.0,
    };
    let pipeline0 = create_subpass_pipeline(
        device,
        layout,
        0,
        &write_shader,
        0,
        None,
        if depth {
            &depth_state
        } else {
            std::ptr::null()
        },
    );
    let pipeline1 =
        create_subpass_pipeline(device, layout, 1, &load_shader, 1, None, std::ptr::null());
    let depth_tex = depth.then(|| {
        create_texture_with_format(
            device,
            native::WGPUTextureUsage_RenderAttachment,
            DEPTH_FORMAT,
        )
    });
    let depth_view =
        depth_tex.map(|texture| yawgpu::wgpuTextureCreateView(texture, std::ptr::null()));
    let depth_attachment = depth_view.map(|view| YaWGPUSubpassDepthStencilAttachment {
        view,
        depthLoadOp: native::WGPULoadOp_Clear,
        depthStoreOp: native::WGPUStoreOp_Discard,
        depthClearValue: 1.0,
        stencilLoadOp: native::WGPULoadOp_Undefined,
        stencilStoreOp: native::WGPUStoreOp_Undefined,
        stencilClearValue: 0,
    });

    let gbuffer = create_texture(device, gbuffer_usage);
    let final_tex = create_texture(
        device,
        native::WGPUTextureUsage_RenderAttachment | native::WGPUTextureUsage_CopySrc,
    );
    let gbuffer_view = yawgpu::wgpuTextureCreateView(gbuffer, std::ptr::null());
    let final_view = yawgpu::wgpuTextureCreateView(final_tex, std::ptr::null());

    // A transient (memoryless) attachment has no memory to store into, so its
    // storeOp must be Discard — the g-buffer is consumed in-pass by subpass 1.
    let mut gbuffer_attachment = subpass_color_attachment(gbuffer_view);
    if gbuffer_usage & native::WGPUTextureUsage_TransientAttachment != 0 {
        gbuffer_attachment.storeOp = native::WGPUStoreOp_Discard;
    }
    let attachments = [gbuffer_attachment, subpass_color_attachment(final_view)];
    let pass_descriptor = YaWGPUSubpassRenderPassDescriptor {
        nextInChain: std::ptr::null(),
        label: empty_string_view(),
        passLayout: layout,
        extent: texture_extent(),
        colorAttachments: attachments.as_ptr(),
        colorAttachmentCount: attachments.len(),
        depthStencilAttachment: depth_attachment
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
    };

    let readback = create_buffer(
        device,
        READBACK_SIZE,
        native::WGPUBufferUsage_CopyDst | native::WGPUBufferUsage_MapRead,
    );

    let encoder = yawgpu::wgpuDeviceCreateCommandEncoder(device, std::ptr::null());
    let pass = yawgpu::yawgpuCommandEncoderBeginSubpassRenderPass(encoder, &pass_descriptor);
    assert!(!pass.is_null());
    yawgpu::yawgpuSubpassRenderPassEncoderSetPipeline(pass, pipeline0);
    yawgpu::yawgpuSubpassRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    yawgpu::yawgpuSubpassRenderPassEncoderNextSubpass(pass);
    yawgpu::yawgpuSubpassRenderPassEncoderSetPipeline(pass, pipeline1);
    // The input attachment (group 0 / binding 0) is bound implicitly by the pass's
    // color attachment 0 — no bind group is needed (draw validation skips
    // input-attachment-only groups).
    let index_buffer = if indexed {
        let indices: [u16; 4] = [0, 1, 2, 0];
        let buffer = create_buffer(
            device,
            8,
            native::WGPUBufferUsage_Index | native::WGPUBufferUsage_CopyDst,
        );
        yawgpu::wgpuQueueWriteBuffer(queue, buffer, 0, indices.as_ptr().cast(), 8);
        yawgpu::yawgpuSubpassRenderPassEncoderSetIndexBuffer(
            pass,
            buffer,
            native::WGPUIndexFormat_Uint16,
            0,
            8,
        );
        yawgpu::yawgpuSubpassRenderPassEncoderDrawIndexed(pass, 3, 1, 0, 0, 0);
        Some(buffer)
    } else {
        yawgpu::yawgpuSubpassRenderPassEncoderDraw(pass, 3, 1, 0, 0);
        None
    };
    yawgpu::yawgpuSubpassRenderPassEncoderEnd(pass);
    yawgpu::yawgpuSubpassRenderPassEncoderRelease(pass);

    record_t2b(encoder, final_tex, readback);
    let command_buffer = yawgpu::wgpuCommandEncoderFinish(encoder, std::ptr::null());
    yawgpu::wgpuQueueSubmit(queue, 1, &command_buffer);

    yawgpu::wgpuCommandBufferRelease(command_buffer);
    yawgpu::wgpuCommandEncoderRelease(encoder);
    if let Some(buffer) = index_buffer {
        yawgpu::wgpuBufferRelease(buffer);
    }
    if let Some(view) = depth_view {
        yawgpu::wgpuTextureViewRelease(view);
    }
    if let Some(texture) = depth_tex {
        yawgpu::wgpuTextureRelease(texture);
    }
    yawgpu::wgpuTextureViewRelease(final_view);
    yawgpu::wgpuTextureViewRelease(gbuffer_view);
    yawgpu::wgpuTextureRelease(final_tex);
    yawgpu::wgpuTextureRelease(gbuffer);
    yawgpu::wgpuRenderPipelineRelease(pipeline1);
    yawgpu::wgpuRenderPipelineRelease(pipeline0);
    yawgpu::yawgpuSubpassPassLayoutRelease(layout);
    readback
}

/// `depth`: adds a Depth32Float attachment that only subpass 0 uses.
unsafe fn create_two_subpass_input_layout(
    device: native::WGPUDevice,
    depth: bool,
) -> YaWGPUSubpassPassLayout {
    let depth_layout = YaWGPUAttachmentLayout {
        format: DEPTH_FORMAT,
        sampleCount: 1,
    };
    let colors = [
        YaWGPUAttachmentLayout {
            format: native::WGPUTextureFormat_RGBA8Unorm,
            sampleCount: 1,
        },
        YaWGPUAttachmentLayout {
            format: native::WGPUTextureFormat_RGBA8Unorm,
            sampleCount: 1,
        },
    ];
    let subpass0_colors = [0u32];
    let subpass1_colors = [1u32];
    let input = YaWGPUSubpassInputAttachment {
        group: 0,
        binding: 0,
        sourceSubpass: 0,
        sourceAttachment: 0,
    };
    let subpasses = [
        YaWGPUSubpassLayout {
            colorAttachmentIndices: subpass0_colors.as_ptr(),
            colorAttachmentIndexCount: subpass0_colors.len(),
            usesDepthStencil: u32::from(depth),
            inputAttachments: std::ptr::null(),
            inputAttachmentCount: 0,
        },
        YaWGPUSubpassLayout {
            colorAttachmentIndices: subpass1_colors.as_ptr(),
            colorAttachmentIndexCount: subpass1_colors.len(),
            usesDepthStencil: 0,
            inputAttachments: &input,
            inputAttachmentCount: 1,
        },
    ];
    let dependency = YaWGPUSubpassDependency {
        srcSubpass: 0,
        dstSubpass: 1,
        dependencyType: YaWGPUSubpassDependencyType_ColorToInput,
        byRegion: 1,
    };
    let descriptor = YaWGPUSubpassPassLayoutDescriptor {
        nextInChain: std::ptr::null(),
        label: empty_string_view(),
        colorAttachments: colors.as_ptr(),
        colorAttachmentCount: colors.len(),
        depthStencilAttachment: if depth {
            &depth_layout
        } else {
            std::ptr::null()
        },
        subpasses: subpasses.as_ptr(),
        subpassCount: subpasses.len(),
        dependencies: &dependency,
        dependencyCount: 1,
    };
    let layout = yawgpu::yawgpuDeviceCreateSubpassPassLayout(device, &descriptor);
    assert!(!layout.is_null());
    layout
}

unsafe fn create_subpass_pipeline(
    device: native::WGPUDevice,
    layout: YaWGPUSubpassPassLayout,
    subpass_index: u32,
    shader_src: &str,
    write_slot: u32,
    read_slot: Option<u32>,
    depth_stencil: *const native::WGPUDepthStencilState,
) -> native::WGPURenderPipeline {
    let shader = create_wgsl_module(device, shader_src);
    // Targets are indexed by GLOBAL color slot. The written slot is active; an
    // input-attachment-read slot needs the format declared (so Metal knows the
    // `[[color(N)]]` input's pixel format) but writeMask None; any other slot is
    // disabled (format Undefined).
    let max_slot = read_slot.map_or(write_slot, |r| r.max(write_slot));
    let targets: Vec<native::WGPUColorTargetState> = (0..=max_slot)
        .map(|slot| {
            if slot == write_slot {
                native::WGPUColorTargetState {
                    nextInChain: std::ptr::null_mut(),
                    format: native::WGPUTextureFormat_RGBA8Unorm,
                    blend: std::ptr::null(),
                    writeMask: native::WGPUColorWriteMask_All,
                }
            } else if read_slot == Some(slot) {
                native::WGPUColorTargetState {
                    nextInChain: std::ptr::null_mut(),
                    format: native::WGPUTextureFormat_RGBA8Unorm,
                    blend: std::ptr::null(),
                    writeMask: native::WGPUColorWriteMask_None,
                }
            } else {
                native::WGPUColorTargetState {
                    nextInChain: std::ptr::null_mut(),
                    format: native::WGPUTextureFormat_Undefined,
                    blend: std::ptr::null(),
                    writeMask: native::WGPUColorWriteMask_None,
                }
            }
        })
        .collect();
    let fragment = native::WGPUFragmentState {
        nextInChain: std::ptr::null_mut(),
        module: shader,
        entryPoint: string_view("fs"),
        constantCount: 0,
        constants: std::ptr::null(),
        targetCount: targets.len(),
        targets: targets.as_ptr(),
    };
    let base = native::WGPURenderPipelineDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        layout: std::ptr::null(),
        vertex: native::WGPUVertexState {
            nextInChain: std::ptr::null_mut(),
            module: shader,
            entryPoint: string_view("vs"),
            constantCount: 0,
            constants: std::ptr::null(),
            bufferCount: 0,
            buffers: std::ptr::null(),
        },
        primitive: primitive_state(),
        depthStencil: depth_stencil,
        multisample: multisample_state(),
        fragment: &fragment,
    };
    let descriptor = YaWGPUSubpassRenderPipelineDescriptor {
        nextInChain: std::ptr::null(),
        base,
        passLayout: layout,
        subpassIndex: subpass_index,
    };
    let pipeline = yawgpu::yawgpuDeviceCreateSubpassRenderPipeline(device, &descriptor);
    yawgpu::wgpuShaderModuleRelease(shader);
    assert!(
        !pipeline.is_null(),
        "subpass pipeline {subpass_index} creation failed"
    );
    pipeline
}

unsafe fn record_t2b(
    encoder: native::WGPUCommandEncoder,
    texture: native::WGPUTexture,
    buffer: native::WGPUBuffer,
) {
    let source = texture_copy_info(texture);
    let destination = buffer_copy_info(buffer);
    yawgpu::wgpuCommandEncoderCopyTextureToBuffer(
        encoder,
        &source,
        &destination,
        &texture_extent(),
    );
}

fn subpass_color_attachment(view: native::WGPUTextureView) -> YaWGPUSubpassColorAttachment {
    YaWGPUSubpassColorAttachment {
        view,
        resolveTarget: std::ptr::null(),
        loadOp: native::WGPULoadOp_Clear,
        storeOp: native::WGPUStoreOp_Store,
        clearValue: native::WGPUColor {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        },
    }
}

fn stencil_face() -> native::WGPUStencilFaceState {
    native::WGPUStencilFaceState {
        compare: native::WGPUCompareFunction_Always,
        failOp: native::WGPUStencilOperation_Keep,
        depthFailOp: native::WGPUStencilOperation_Keep,
        passOp: native::WGPUStencilOperation_Keep,
    }
}

fn primitive_state() -> native::WGPUPrimitiveState {
    native::WGPUPrimitiveState {
        nextInChain: std::ptr::null_mut(),
        topology: native::WGPUPrimitiveTopology_TriangleList,
        stripIndexFormat: native::WGPUIndexFormat_Undefined,
        frontFace: native::WGPUFrontFace_Undefined,
        cullMode: native::WGPUCullMode_Undefined,
        unclippedDepth: 0,
    }
}

fn multisample_state() -> native::WGPUMultisampleState {
    native::WGPUMultisampleState {
        nextInChain: std::ptr::null_mut(),
        count: 1,
        mask: 0xFFFF_FFFF,
        alphaToCoverageEnabled: 0,
    }
}

unsafe fn create_texture(
    device: native::WGPUDevice,
    usage: native::WGPUTextureUsage,
) -> native::WGPUTexture {
    create_texture_with_format(device, usage, native::WGPUTextureFormat_RGBA8Unorm)
}

unsafe fn create_texture_with_format(
    device: native::WGPUDevice,
    usage: native::WGPUTextureUsage,
    format: native::WGPUTextureFormat,
) -> native::WGPUTexture {
    let descriptor = native::WGPUTextureDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        usage,
        dimension: native::WGPUTextureDimension_2D,
        size: texture_extent(),
        format,
        mipLevelCount: 1,
        sampleCount: 1,
        viewFormatCount: 0,
        viewFormats: std::ptr::null(),
    };
    let texture = yawgpu::wgpuDeviceCreateTexture(device, &descriptor);
    assert!(!texture.is_null());
    texture
}

unsafe fn create_buffer(
    device: native::WGPUDevice,
    size: usize,
    usage: native::WGPUBufferUsage,
) -> native::WGPUBuffer {
    let descriptor = native::WGPUBufferDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        usage,
        size: size as u64,
        mappedAtCreation: 0,
    };
    let buffer = yawgpu::wgpuDeviceCreateBuffer(device, &descriptor);
    assert!(!buffer.is_null());
    buffer
}

unsafe fn create_wgsl_module(device: native::WGPUDevice, source: &str) -> native::WGPUShaderModule {
    let mut wgsl = native::WGPUShaderSourceWGSL {
        chain: native::WGPUChainedStruct {
            next: std::ptr::null_mut(),
            sType: native::WGPUSType_ShaderSourceWGSL,
        },
        code: string_view(source),
    };
    let descriptor = native::WGPUShaderModuleDescriptor {
        nextInChain: (&mut wgsl.chain) as *mut _,
        label: empty_string_view(),
    };
    let module = yawgpu::wgpuDeviceCreateShaderModule(device, &descriptor);
    assert!(!module.is_null(), "shader module creation failed");
    module
}

unsafe fn read_unpacked_texture_buffer(
    instance: native::WGPUInstance,
    buffer: native::WGPUBuffer,
) -> Vec<u8> {
    let mapped = read_buffer(instance, buffer, 0, READBACK_SIZE);
    let mut pixels = vec![0; ROW_BYTES * HEIGHT as usize];
    for row in 0..HEIGHT as usize {
        let pixel_offset = row * ROW_BYTES;
        let padded_offset = row * BYTES_PER_ROW as usize;
        pixels[pixel_offset..pixel_offset + ROW_BYTES]
            .copy_from_slice(&mapped[padded_offset..padded_offset + ROW_BYTES]);
    }
    pixels
}

unsafe fn read_buffer(
    instance: native::WGPUInstance,
    buffer: native::WGPUBuffer,
    offset: u64,
    len: usize,
) -> Vec<u8> {
    let mut status = native::WGPUMapAsyncStatus_Error;
    let callback_info = native::WGPUBufferMapCallbackInfo {
        nextInChain: std::ptr::null_mut(),
        mode: native::WGPUCallbackMode_AllowProcessEvents,
        callback: Some(map_callback),
        userdata1: (&mut status as *mut native::WGPUMapAsyncStatus).cast(),
        userdata2: std::ptr::null_mut(),
    };
    let future = yawgpu::wgpuBufferMapAsync(
        buffer,
        native::WGPUMapMode_Read,
        usize::try_from(offset).expect("offset fits usize"),
        len,
        callback_info,
    );
    wait(instance, future);
    assert_eq!(status, native::WGPUMapAsyncStatus_Success);
    let ptr = yawgpu::wgpuBufferGetConstMappedRange(
        buffer,
        usize::try_from(offset).expect("offset fits usize"),
        len,
    );
    assert!(!ptr.is_null());
    let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), len).to_vec();
    yawgpu::wgpuBufferUnmap(buffer);
    bytes
}

extern "C" fn map_callback(
    status: native::WGPUMapAsyncStatus,
    _message: native::WGPUStringView,
    userdata1: *mut std::ffi::c_void,
    _userdata2: *mut std::ffi::c_void,
) {
    unsafe {
        *(userdata1.cast::<native::WGPUMapAsyncStatus>()) = status;
    }
}

fn buffer_copy_info(buffer: native::WGPUBuffer) -> native::WGPUTexelCopyBufferInfo {
    native::WGPUTexelCopyBufferInfo {
        layout: native::WGPUTexelCopyBufferLayout {
            offset: 0,
            bytesPerRow: BYTES_PER_ROW,
            rowsPerImage: HEIGHT,
        },
        buffer,
    }
}

fn texture_copy_info(texture: native::WGPUTexture) -> native::WGPUTexelCopyTextureInfo {
    native::WGPUTexelCopyTextureInfo {
        texture,
        mipLevel: 0,
        origin: native::WGPUOrigin3D { x: 0, y: 0, z: 0 },
        aspect: native::WGPUTextureAspect_All,
    }
}

fn texture_extent() -> native::WGPUExtent3D {
    native::WGPUExtent3D {
        width: WIDTH,
        height: HEIGHT,
        depthOrArrayLayers: 1,
    }
}

fn empty_string_view() -> native::WGPUStringView {
    native::WGPUStringView {
        data: std::ptr::null(),
        length: 0,
    }
}

fn string_view(value: &str) -> native::WGPUStringView {
    native::WGPUStringView {
        data: value.as_ptr().cast(),
        length: value.len(),
    }
}

/// Returns true when any pixel matches `expected` within `tol` per channel.
fn approx_contains_pixel(pixels: &[u8], expected: [u8; 4], tol: u8) -> bool {
    pixels.as_chunks::<BYTES_PER_PIXEL>().0.iter().any(|pixel| {
        pixel
            .iter()
            .zip(expected.iter())
            .all(|(&actual, &want)| actual.abs_diff(want) <= tol)
    })
}

fn distinct_pixels(pixels: &[u8]) -> Vec<[u8; 4]> {
    let mut seen: Vec<[u8; 4]> = Vec::new();
    for &rgba in pixels.as_chunks::<BYTES_PER_PIXEL>().0 {
        if !seen.contains(&rgba) {
            seen.push(rgba);
        }
    }
    seen
}
