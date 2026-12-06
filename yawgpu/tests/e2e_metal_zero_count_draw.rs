//! Real-GPU Metal regression for Block 172: a draw with a vertex, index or
//! instance count of 0 is a valid WebGPU draw that draws nothing. Metal API
//! validation (`MTL_DEBUG_LAYER=1`) aborts the process on
//! `drawIndexedPrimitives` with `indexCount(0)`, so the backend must encode no
//! native draw for it.
//!
//! Each probe records the empty draw, then a full-screen quad in the same pass.
//! The fragment shader counts its invocations in a storage atomic, so the
//! readback proves that the empty draw ran no fragment and the real draw after
//! it still ran (16 fragments on a 4x4 target, coloured green).
//!
//! Run under the debug layer to exercise the abort:
//! `MTL_DEBUG_LAYER=1 cargo test -p yawgpu --features metal --test e2e_metal_zero_count_draw -- --ignored`
#![cfg(feature = "metal")]

use std::os::raw::c_void;
use std::sync::{Arc, Mutex};

use yawgpu::native;
use yawgpu::{
    YaWGPUInstanceBackendSelect, YAWGPU_INSTANCE_BACKEND_METAL,
    YAWGPU_STYPE_INSTANCE_BACKEND_SELECT,
};
use yawgpu_test::wait;
use yawgpu_test::{real_backend_skip_reason, RealBackend};

const WIDTH: u32 = 4;
const HEIGHT: u32 = 4;
const BYTES_PER_ROW: u32 = 256;
const READBACK_SIZE: usize = BYTES_PER_ROW as usize * HEIGHT as usize;

const DRAW_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> fragments: atomic<u32>;
@vertex
fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0));
    return vec4<f32>(pos[idx % 6u], 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> {
    atomicAdd(&fragments, 1u);
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
"#;

/// `drawIndexed(0, 1, …)`: the case Metal API validation aborts on.
#[test]
#[ignore = "manual real-backend test"]
fn metal_draw_indexed_zero_index_count() {
    run_empty_draw(EmptyDraw::Indexed {
        index_count: 0,
        instance_count: 1,
    });
}

/// `drawIndexed(6, 0, …)`.
#[test]
#[ignore = "manual real-backend test"]
fn metal_draw_indexed_zero_instance_count() {
    run_empty_draw(EmptyDraw::Indexed {
        index_count: 6,
        instance_count: 0,
    });
}

/// `draw(0, 1, …)`.
#[test]
#[ignore = "manual real-backend test"]
fn metal_draw_zero_vertex_count() {
    run_empty_draw(EmptyDraw::Direct {
        vertex_count: 0,
        instance_count: 1,
    });
}

/// `draw(6, 0, …)`.
#[test]
#[ignore = "manual real-backend test"]
fn metal_draw_zero_instance_count() {
    run_empty_draw(EmptyDraw::Direct {
        vertex_count: 6,
        instance_count: 0,
    });
}

/// `drawIndirect` and `drawIndexedIndirect` whose GPU-side counts are 0.
#[test]
#[ignore = "manual real-backend test"]
fn metal_draw_indirect_zero_counts() {
    run_empty_draw(EmptyDraw::Indirect);
}

/// An occlusion query around only empty draws resolves to 0; a query around
/// the real draw resolves to a non-zero sample count.
#[test]
#[ignore = "manual real-backend test"]
fn metal_occlusion_query_around_empty_draws_is_zero() {
    run_empty_draw(EmptyDraw::Occlusion);
}

/// `drawIndexed(0, 1, …)` recorded in a render bundle.
#[test]
#[ignore = "manual real-backend test"]
fn metal_bundle_draw_indexed_zero_index_count() {
    run_empty_draw(EmptyDraw::BundleIndexed);
}

#[derive(Clone, Copy)]
enum EmptyDraw {
    Direct {
        vertex_count: u32,
        instance_count: u32,
    },
    Indexed {
        index_count: u32,
        instance_count: u32,
    },
    Indirect,
    BundleIndexed,
    Occlusion,
}

fn run_empty_draw(empty: EmptyDraw) {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        return;
    }

    unsafe {
        let instance = create_metal_instance();
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter);
        let errors = install_error_capture(device);
        let queue = yawgpu::wgpuDeviceGetQueue(device);

        let storage = create_buffer(
            device,
            4,
            native::WGPUBufferUsage_Storage
                | native::WGPUBufferUsage_CopySrc
                | native::WGPUBufferUsage_CopyDst,
        );
        let zero = [0u8; 4];
        yawgpu::wgpuQueueWriteBuffer(queue, storage, 0, zero.as_ptr().cast(), zero.len());
        let storage_readback = create_buffer(
            device,
            4,
            native::WGPUBufferUsage_CopyDst | native::WGPUBufferUsage_MapRead,
        );
        let color = create_color_texture(device);
        let color_readback = create_buffer(
            device,
            READBACK_SIZE as u64,
            native::WGPUBufferUsage_CopyDst | native::WGPUBufferUsage_MapRead,
        );

        let module = create_wgsl_module(device, DRAW_SHADER);
        let pipeline = create_draw_pipeline(device, module);
        let bind_group = create_storage_bind_group(device, pipeline, storage);
        let color_view = yawgpu::wgpuTextureCreateView(color, std::ptr::null());

        let indices: [u32; 6] = [0, 1, 2, 3, 4, 5];
        let index_size = std::mem::size_of_val(&indices);
        let index_buffer = create_buffer(
            device,
            index_size as u64,
            native::WGPUBufferUsage_Index | native::WGPUBufferUsage_CopyDst,
        );
        yawgpu::wgpuQueueWriteBuffer(queue, index_buffer, 0, indices.as_ptr().cast(), index_size);
        // [0..4): drawIndirect args with vertexCount 0.
        // [4..9): drawIndexedIndirect args with indexCount 0.
        let indirect_args: [u32; 9] = [0, 1, 0, 0, 0, 1, 0, 0, 0];
        let indirect_buffer = create_buffer(
            device,
            std::mem::size_of_val(&indirect_args) as u64,
            native::WGPUBufferUsage_Indirect | native::WGPUBufferUsage_CopyDst,
        );
        yawgpu::wgpuQueueWriteBuffer(
            queue,
            indirect_buffer,
            0,
            indirect_args.as_ptr().cast(),
            std::mem::size_of_val(&indirect_args),
        );

        let mut bundle: native::WGPURenderBundle = std::ptr::null();
        if let EmptyDraw::BundleIndexed = empty {
            let color_format = native::WGPUTextureFormat_RGBA8Unorm;
            let bundle_descriptor = native::WGPURenderBundleEncoderDescriptor {
                nextInChain: std::ptr::null_mut(),
                label: empty_string_view(),
                colorFormatCount: 1,
                colorFormats: &color_format,
                depthStencilFormat: native::WGPUTextureFormat_Undefined,
                sampleCount: 1,
                depthReadOnly: 0,
                stencilReadOnly: 0,
            };
            let bundle_encoder =
                yawgpu::wgpuDeviceCreateRenderBundleEncoder(device, &bundle_descriptor);
            yawgpu::wgpuRenderBundleEncoderSetPipeline(bundle_encoder, pipeline);
            yawgpu::wgpuRenderBundleEncoderSetBindGroup(
                bundle_encoder,
                0,
                bind_group,
                0,
                std::ptr::null(),
            );
            yawgpu::wgpuRenderBundleEncoderSetIndexBuffer(
                bundle_encoder,
                index_buffer,
                native::WGPUIndexFormat_Uint32,
                0,
                index_size as u64,
            );
            yawgpu::wgpuRenderBundleEncoderDrawIndexed(bundle_encoder, 0, 1, 0, 0, 0);
            bundle = yawgpu::wgpuRenderBundleEncoderFinish(bundle_encoder, std::ptr::null());
            assert!(!bundle.is_null());
            yawgpu::wgpuRenderBundleEncoderRelease(bundle_encoder);
        }

        let occlusion = matches!(empty, EmptyDraw::Occlusion);
        let mut query_set: native::WGPUQuerySet = std::ptr::null();
        let mut query_resolve: native::WGPUBuffer = std::ptr::null();
        let mut query_readback: native::WGPUBuffer = std::ptr::null();
        if occlusion {
            let query_descriptor = native::WGPUQuerySetDescriptor {
                nextInChain: std::ptr::null_mut(),
                label: empty_string_view(),
                type_: native::WGPUQueryType_Occlusion,
                count: 2,
            };
            query_set = yawgpu::wgpuDeviceCreateQuerySet(device, &query_descriptor);
            assert!(!query_set.is_null());
            query_resolve = create_buffer(
                device,
                16,
                native::WGPUBufferUsage_QueryResolve | native::WGPUBufferUsage_CopySrc,
            );
            query_readback = create_buffer(
                device,
                16,
                native::WGPUBufferUsage_CopyDst | native::WGPUBufferUsage_MapRead,
            );
        }

        let color_attachment = native::WGPURenderPassColorAttachment {
            nextInChain: std::ptr::null_mut(),
            view: color_view,
            depthSlice: native::WGPU_DEPTH_SLICE_UNDEFINED,
            resolveTarget: std::ptr::null(),
            loadOp: native::WGPULoadOp_Clear,
            storeOp: native::WGPUStoreOp_Store,
            clearValue: native::WGPUColor {
                r: 1.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            },
        };
        let attachments = [color_attachment];
        let pass_descriptor = native::WGPURenderPassDescriptor {
            nextInChain: std::ptr::null_mut(),
            label: empty_string_view(),
            colorAttachmentCount: attachments.len(),
            colorAttachments: attachments.as_ptr(),
            depthStencilAttachment: std::ptr::null(),
            occlusionQuerySet: query_set,
            timestampWrites: std::ptr::null(),
        };
        let encoder = yawgpu::wgpuDeviceCreateCommandEncoder(device, std::ptr::null());
        let pass = yawgpu::wgpuCommandEncoderBeginRenderPass(encoder, &pass_descriptor);
        if !bundle.is_null() {
            yawgpu::wgpuRenderPassEncoderExecuteBundles(pass, 1, &bundle);
        }
        yawgpu::wgpuRenderPassEncoderSetPipeline(pass, pipeline);
        yawgpu::wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_group, 0, std::ptr::null());
        yawgpu::wgpuRenderPassEncoderSetIndexBuffer(
            pass,
            index_buffer,
            native::WGPUIndexFormat_Uint32,
            0,
            index_size as u64,
        );
        match empty {
            EmptyDraw::Direct {
                vertex_count,
                instance_count,
            } => yawgpu::wgpuRenderPassEncoderDraw(pass, vertex_count, instance_count, 0, 0),
            EmptyDraw::Indexed {
                index_count,
                instance_count,
            } => {
                yawgpu::wgpuRenderPassEncoderDrawIndexed(pass, index_count, instance_count, 0, 0, 0)
            }
            EmptyDraw::Indirect => {
                yawgpu::wgpuRenderPassEncoderDrawIndirect(pass, indirect_buffer, 0);
                yawgpu::wgpuRenderPassEncoderDrawIndexedIndirect(pass, indirect_buffer, 16);
            }
            EmptyDraw::Occlusion => {
                yawgpu::wgpuRenderPassEncoderBeginOcclusionQuery(pass, 0);
                yawgpu::wgpuRenderPassEncoderDraw(pass, 0, 1, 0, 0);
                yawgpu::wgpuRenderPassEncoderDraw(pass, 6, 0, 0, 0);
                yawgpu::wgpuRenderPassEncoderDrawIndexed(pass, 0, 1, 0, 0, 0);
                yawgpu::wgpuRenderPassEncoderDrawIndexed(pass, 6, 0, 0, 0, 0);
                yawgpu::wgpuRenderPassEncoderEndOcclusionQuery(pass);
            }
            EmptyDraw::BundleIndexed => {}
        }
        // The real draw after the empty one.
        if occlusion {
            yawgpu::wgpuRenderPassEncoderBeginOcclusionQuery(pass, 1);
        }
        yawgpu::wgpuRenderPassEncoderDraw(pass, 6, 1, 0, 0);
        if occlusion {
            yawgpu::wgpuRenderPassEncoderEndOcclusionQuery(pass);
        }
        yawgpu::wgpuRenderPassEncoderEnd(pass);
        yawgpu::wgpuRenderPassEncoderRelease(pass);

        yawgpu::wgpuCommandEncoderCopyBufferToBuffer(encoder, storage, 0, storage_readback, 0, 4);
        if occlusion {
            yawgpu::wgpuCommandEncoderResolveQuerySet(encoder, query_set, 0, 2, query_resolve, 0);
            yawgpu::wgpuCommandEncoderCopyBufferToBuffer(
                encoder,
                query_resolve,
                0,
                query_readback,
                0,
                16,
            );
        }
        let color_src = native::WGPUTexelCopyTextureInfo {
            texture: color,
            mipLevel: 0,
            origin: native::WGPUOrigin3D { x: 0, y: 0, z: 0 },
            aspect: native::WGPUTextureAspect_All,
        };
        let color_dst = native::WGPUTexelCopyBufferInfo {
            layout: native::WGPUTexelCopyBufferLayout {
                offset: 0,
                bytesPerRow: BYTES_PER_ROW,
                rowsPerImage: HEIGHT,
            },
            buffer: color_readback,
        };
        yawgpu::wgpuCommandEncoderCopyTextureToBuffer(
            encoder,
            &color_src,
            &color_dst,
            &texture_extent(),
        );
        let command_buffer = yawgpu::wgpuCommandEncoderFinish(encoder, std::ptr::null());
        yawgpu::wgpuQueueSubmit(queue, 1, &command_buffer);
        yawgpu::wgpuCommandBufferRelease(command_buffer);
        yawgpu::wgpuCommandEncoderRelease(encoder);

        let storage_bytes = read_buffer(instance, storage_readback, 0, 4);
        let fragments = u32::from_le_bytes([
            storage_bytes[0],
            storage_bytes[1],
            storage_bytes[2],
            storage_bytes[3],
        ]);
        assert_eq!(
            fragments,
            WIDTH * HEIGHT,
            "only the real draw should run fragments"
        );

        let pixels = read_buffer(instance, color_readback, 0, READBACK_SIZE);
        for y in 0..HEIGHT as usize {
            for x in 0..WIDTH as usize {
                let at = y * BYTES_PER_ROW as usize + x * 4;
                assert_eq!(
                    &pixels[at..at + 4],
                    &[0, 255, 0, 255],
                    "pixel ({x}, {y}) is not green"
                );
            }
        }
        if occlusion {
            let bytes = read_buffer(instance, query_readback, 0, 16);
            let empty_samples = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
            let real_samples = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
            assert_eq!(empty_samples, 0, "query around empty draws passed samples");
            assert_ne!(
                real_samples, 0,
                "query around the real draw passed no samples"
            );
            yawgpu::wgpuBufferRelease(query_readback);
            yawgpu::wgpuBufferRelease(query_resolve);
            yawgpu::wgpuQuerySetRelease(query_set);
        }
        assert!(errors.lock().expect("error lock").is_empty());

        if !bundle.is_null() {
            yawgpu::wgpuRenderBundleRelease(bundle);
        }
        yawgpu::wgpuBufferRelease(indirect_buffer);
        yawgpu::wgpuBufferRelease(index_buffer);
        yawgpu::wgpuBindGroupRelease(bind_group);
        yawgpu::wgpuTextureViewRelease(color_view);
        yawgpu::wgpuRenderPipelineRelease(pipeline);
        yawgpu::wgpuShaderModuleRelease(module);
        yawgpu::wgpuBufferRelease(color_readback);
        yawgpu::wgpuTextureRelease(color);
        yawgpu::wgpuBufferRelease(storage_readback);
        yawgpu::wgpuBufferRelease(storage);
        yawgpu::wgpuQueueRelease(queue);
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

unsafe fn create_draw_pipeline(
    device: native::WGPUDevice,
    module: native::WGPUShaderModule,
) -> native::WGPURenderPipeline {
    let color_target = native::WGPUColorTargetState {
        nextInChain: std::ptr::null_mut(),
        format: native::WGPUTextureFormat_RGBA8Unorm,
        blend: std::ptr::null(),
        writeMask: native::WGPUColorWriteMask_All,
    };
    let fragment = native::WGPUFragmentState {
        nextInChain: std::ptr::null_mut(),
        module,
        entryPoint: string_view("fs"),
        constantCount: 0,
        constants: std::ptr::null(),
        targetCount: 1,
        targets: &color_target,
    };
    let descriptor = native::WGPURenderPipelineDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        layout: std::ptr::null(),
        vertex: native::WGPUVertexState {
            nextInChain: std::ptr::null_mut(),
            module,
            entryPoint: string_view("vs"),
            constantCount: 0,
            constants: std::ptr::null(),
            bufferCount: 0,
            buffers: std::ptr::null(),
        },
        primitive: native::WGPUPrimitiveState {
            nextInChain: std::ptr::null_mut(),
            topology: native::WGPUPrimitiveTopology_TriangleList,
            stripIndexFormat: native::WGPUIndexFormat_Undefined,
            frontFace: native::WGPUFrontFace_Undefined,
            cullMode: native::WGPUCullMode_Undefined,
            unclippedDepth: 0,
        },
        depthStencil: std::ptr::null(),
        multisample: native::WGPUMultisampleState {
            nextInChain: std::ptr::null_mut(),
            count: 1,
            mask: 0xFFFF_FFFF,
            alphaToCoverageEnabled: 0,
        },
        fragment: &fragment,
    };
    let pipeline = yawgpu::wgpuDeviceCreateRenderPipeline(device, &descriptor);
    assert!(!pipeline.is_null());
    pipeline
}

unsafe fn create_storage_bind_group(
    device: native::WGPUDevice,
    pipeline: native::WGPURenderPipeline,
    storage: native::WGPUBuffer,
) -> native::WGPUBindGroup {
    let layout = yawgpu::wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);
    let entry = native::WGPUBindGroupEntry {
        nextInChain: std::ptr::null_mut(),
        binding: 0,
        buffer: storage,
        offset: 0,
        size: 4,
        sampler: std::ptr::null(),
        textureView: std::ptr::null(),
    };
    let descriptor = native::WGPUBindGroupDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        layout,
        entryCount: 1,
        entries: &entry,
    };
    let bind_group = yawgpu::wgpuDeviceCreateBindGroup(device, &descriptor);
    assert!(!bind_group.is_null());
    yawgpu::wgpuBindGroupLayoutRelease(layout);
    bind_group
}

unsafe fn create_color_texture(device: native::WGPUDevice) -> native::WGPUTexture {
    let descriptor = native::WGPUTextureDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        usage: native::WGPUTextureUsage_RenderAttachment | native::WGPUTextureUsage_CopySrc,
        dimension: native::WGPUTextureDimension_2D,
        size: texture_extent(),
        format: native::WGPUTextureFormat_RGBA8Unorm,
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
    size: u64,
    usage: native::WGPUBufferUsage,
) -> native::WGPUBuffer {
    let descriptor = native::WGPUBufferDescriptor {
        nextInChain: std::ptr::null_mut(),
        label: empty_string_view(),
        usage,
        size,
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
    assert!(!module.is_null());
    module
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
        usize::try_from(offset).expect("test offset fits in usize"),
        len,
        callback_info,
    );
    wait(instance, future);
    assert_eq!(status, native::WGPUMapAsyncStatus_Success);

    let ptr = yawgpu::wgpuBufferGetConstMappedRange(
        buffer,
        usize::try_from(offset).expect("test offset fits in usize"),
        len,
    );
    assert!(!ptr.is_null());
    let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), len).to_vec();
    yawgpu::wgpuBufferUnmap(buffer);
    bytes
}

fn texture_extent() -> native::WGPUExtent3D {
    native::WGPUExtent3D {
        width: WIDTH,
        height: HEIGHT,
        depthOrArrayLayers: 1,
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

unsafe fn install_error_capture(
    device: native::WGPUDevice,
) -> Arc<Mutex<Vec<yawgpu_core::DeviceError>>> {
    let errors = Arc::new(Mutex::new(Vec::new()));
    let captured_errors = Arc::clone(&errors);
    yawgpu::testing_set_uncaptured_error_callback(
        device,
        Some(move |error| captured_errors.lock().expect("error lock").push(error)),
    );
    errors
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

unsafe extern "C" fn map_callback(
    status: native::WGPUMapAsyncStatus,
    _message: native::WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    *(userdata1 as *mut native::WGPUMapAsyncStatus) = status;
}

fn string_view(value: &str) -> native::WGPUStringView {
    native::WGPUStringView {
        data: value.as_ptr().cast(),
        length: value.len(),
    }
}

fn empty_string_view() -> native::WGPUStringView {
    native::WGPUStringView {
        data: std::ptr::null(),
        length: 0,
    }
}
