//! Real-Metal e2e for Block 182 (`specs/blocks/182-msl-strip-all-names.md`).
//! WGSL identifiers named like Metal sample-option functions (`level`, `bias`,
//! `gradient2d`, ...) must not hide those functions in the generated MSL: the
//! pipelines compile, and sampling reads the requested mip level.

#![cfg(all(feature = "metal", target_os = "macos"))]

#[allow(dead_code)]
#[path = "common/indirect_dispatch.rs"]
mod indirect_dispatch;

use std::sync::{Arc, Mutex};

use indirect_dispatch::{
    create_buffer, create_instance, create_wgsl_module, empty_string_view, install_error_capture,
    read_buffer, request_adapter, request_device, string_view,
};
use yawgpu::{native, YAWGPU_INSTANCE_BACKEND_METAL};
use yawgpu_test::{real_backend_skip_reason, RealBackend};

/// Mip 0 is 4×4, mip 1 is 2×2. Mip `m` holds red = `MIP_VALUES[m]`.
const SIZE: u32 = 4;
const MIP_VALUES: [u8; 2] = [10, 200];
const OUTPUTS: usize = 8;

/// Each local is named after a Metal sample option (or another name of that
/// class) and is passed to a sample builtin that emits `level(...)` or
/// `gradient2d(...)`. Every read targets mip 1: level 1.0, or a gradient of one
/// whole texture per pixel (clamped to mip 1).
const COMPUTE_SHADER: &str = r#"
@group(0) @binding(0) var colorMap: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<u32, 8>;

fn red(c: vec4f) -> u32 {
    return u32(round(c.r * 255.0));
}

@compute @workgroup_size(1)
fn main() {
    let uv = vec2f(0.5, 0.5);
    let level = 1.0;
    out[0] = red(textureSampleLevel(colorMap, samp, uv, level));
    let bias = 1.0;
    out[1] = red(textureSampleLevel(colorMap, samp, uv, bias));
    let gradient2d = vec2f(1.0, 1.0);
    out[2] = red(textureSampleGrad(colorMap, samp, uv, gradient2d, gradient2d));
    let gradient3d = 1.0;
    out[3] = red(textureSampleLevel(colorMap, samp, uv, gradient3d));
    let gradientcube = 1.0;
    out[4] = red(textureSampleLevel(colorMap, samp, uv, gradientcube));
    let min_lod_clamp = 1.0;
    out[5] = red(textureSampleLevel(colorMap, samp, uv, min_lod_clamp));
    let compare = 1.0;
    out[6] = red(textureSampleLevel(colorMap, samp, uv, compare));
    let sample = 1.0;
    out[7] = red(textureSampleLevel(colorMap, samp, uv, sample));
}
"#;

/// Compile-only compute entry points: each local shares its name with the Metal
/// call that its sample builtin emits (`gradient3d`, `gradientcube`,
/// `sample_compare`, `level` from `textureSampleBaseClampToEdge`).
const COMPILE_ONLY_SHADER: &str = r#"
@group(0) @binding(0) var volume: texture_3d<f32>;
@group(0) @binding(1) var cube: texture_cube<f32>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var flat: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var cmp: sampler_comparison;
@group(0) @binding(6) var<storage, read_write> out: array<f32, 4>;

@compute @workgroup_size(1)
fn cs_gradient3d() {
    let gradient3d = vec3f(0.25);
    out[0] = textureSampleGrad(volume, samp, gradient3d, gradient3d, gradient3d).r;
}

@compute @workgroup_size(1)
fn cs_gradientcube() {
    let gradientcube = vec3f(1.0, 0.0, 0.0);
    out[1] = textureSampleGrad(cube, samp, gradientcube, gradientcube, gradientcube).r;
}

@compute @workgroup_size(1)
fn cs_compare() {
    let compare = 0.5;
    let sample_compare = vec2f(0.5);
    out[2] = textureSampleCompareLevel(depth, cmp, sample_compare, compare);
}

@compute @workgroup_size(1)
fn cs_min_lod_clamp() {
    let min_lod_clamp = vec2f(0.5);
    let level = 0.0;
    out[3] = textureSampleBaseClampToEdge(flat, samp, min_lod_clamp).r + level;
}
"#;

/// The reported shader (`fs_level`) and the `bias` form, which only a fragment
/// stage can use.
const RENDER_SHADER: &str = r#"
@group(0) @binding(0) var colorMap: texture_2d<f32>;
@group(0) @binding(1) var barkSampler: sampler;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.0, 1.0);
}

@fragment
fn fs_level(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let uv = pos.xy / 4.0;
    let level = log2(max(1.0, uv.x * 1024.0));
    return textureSampleLevel(colorMap, barkSampler, uv, level);
}

@fragment
fn fs_bias(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let uv = pos.xy / 4.0;
    let bias = 0.5;
    return textureSample(colorMap, barkSampler, uv) + textureSampleBias(colorMap, barkSampler, uv, bias);
}
"#;

#[test]
#[ignore = "manual real-backend test"]
fn metal_sample_option_names_as_wgsl_identifiers_compile_and_sample() {
    if real_backend_skip_reason(RealBackend::Metal).is_some() {
        return;
    }
    unsafe {
        let instance = create_instance(YAWGPU_INSTANCE_BACKEND_METAL);
        let adapter = request_adapter(instance);
        let device = request_device(instance, adapter, &[]);
        let errors = install_error_capture(device);
        let queue = yawgpu::wgpuDeviceGetQueue(device);

        let texture = create_mip_texture(device, queue);
        let view = yawgpu::wgpuTextureCreateView(texture, std::ptr::null());
        assert!(!view.is_null());
        let sampler = yawgpu::wgpuDeviceCreateSampler(device, std::ptr::null());
        assert!(!sampler.is_null());

        // Render pipelines: compile only.
        let render_module = create_wgsl_module(device, RENDER_SHADER);
        for entry in ["fs_level", "fs_bias"] {
            let pipeline = create_render_pipeline(device, render_module, entry);
            assert!(!pipeline.is_null(), "{entry}");
            assert_no_errors(&errors, entry);
            yawgpu::wgpuRenderPipelineRelease(pipeline);
        }
        yawgpu::wgpuShaderModuleRelease(render_module);

        // Compute pipelines with the other option names: compile only.
        let compile_module = create_wgsl_module(device, COMPILE_ONLY_SHADER);
        for entry in [
            "cs_gradient3d",
            "cs_gradientcube",
            "cs_compare",
            "cs_min_lod_clamp",
        ] {
            let pipeline = yawgpu::wgpuDeviceCreateComputePipeline(
                device,
                &native::WGPUComputePipelineDescriptor {
                    nextInChain: std::ptr::null_mut(),
                    label: empty_string_view(),
                    layout: std::ptr::null(),
                    compute: native::WGPUComputeState {
                        nextInChain: std::ptr::null_mut(),
                        module: compile_module,
                        entryPoint: string_view(entry),
                        constantCount: 0,
                        constants: std::ptr::null(),
                    },
                },
            );
            assert!(!pipeline.is_null(), "{entry}");
            assert_no_errors(&errors, entry);
            yawgpu::wgpuComputePipelineRelease(pipeline);
        }
        yawgpu::wgpuShaderModuleRelease(compile_module);

        // Compute pipeline: compile and read back.
        let module = create_wgsl_module(device, COMPUTE_SHADER);
        let pipeline = yawgpu::wgpuDeviceCreateComputePipeline(
            device,
            &native::WGPUComputePipelineDescriptor {
                nextInChain: std::ptr::null_mut(),
                label: empty_string_view(),
                layout: std::ptr::null(),
                compute: native::WGPUComputeState {
                    nextInChain: std::ptr::null_mut(),
                    module,
                    entryPoint: string_view("main"),
                    constantCount: 0,
                    constants: std::ptr::null(),
                },
            },
        );
        assert!(!pipeline.is_null());
        assert_no_errors(&errors, "compute pipeline");
        let bgl = yawgpu::wgpuComputePipelineGetBindGroupLayout(pipeline, 0);

        let out_size = (OUTPUTS * 4) as u64;
        let output = create_buffer(
            device,
            out_size,
            native::WGPUBufferUsage_Storage | native::WGPUBufferUsage_CopySrc,
        );
        let readback = create_buffer(
            device,
            out_size,
            native::WGPUBufferUsage_CopyDst | native::WGPUBufferUsage_MapRead,
        );
        let mut entries: [native::WGPUBindGroupEntry; 3] = std::mem::zeroed();
        entries[0].binding = 0;
        entries[0].textureView = view;
        entries[1].binding = 1;
        entries[1].sampler = sampler;
        entries[2].binding = 2;
        entries[2].buffer = output;
        entries[2].size = out_size;
        let bind_group = yawgpu::wgpuDeviceCreateBindGroup(
            device,
            &native::WGPUBindGroupDescriptor {
                nextInChain: std::ptr::null_mut(),
                label: empty_string_view(),
                layout: bgl,
                entryCount: entries.len(),
                entries: entries.as_ptr(),
            },
        );
        assert!(!bind_group.is_null());

        let encoder = yawgpu::wgpuDeviceCreateCommandEncoder(device, std::ptr::null());
        let pass = yawgpu::wgpuCommandEncoderBeginComputePass(encoder, std::ptr::null());
        yawgpu::wgpuComputePassEncoderSetPipeline(pass, pipeline);
        yawgpu::wgpuComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, std::ptr::null());
        yawgpu::wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
        yawgpu::wgpuComputePassEncoderEnd(pass);
        yawgpu::wgpuComputePassEncoderRelease(pass);
        yawgpu::wgpuCommandEncoderCopyBufferToBuffer(encoder, output, 0, readback, 0, out_size);
        let command_buffer = yawgpu::wgpuCommandEncoderFinish(encoder, std::ptr::null());
        yawgpu::wgpuQueueSubmit(queue, 1, &command_buffer);
        yawgpu::wgpuCommandBufferRelease(command_buffer);
        yawgpu::wgpuCommandEncoderRelease(encoder);

        let bytes = read_buffer(instance, readback, OUTPUTS * 4);
        let actual: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(actual, vec![u32::from(MIP_VALUES[1]); OUTPUTS]);
        assert_no_errors(&errors, "dispatch");

        yawgpu::wgpuBindGroupRelease(bind_group);
        yawgpu::wgpuBufferRelease(readback);
        yawgpu::wgpuBufferRelease(output);
        yawgpu::wgpuBindGroupLayoutRelease(bgl);
        yawgpu::wgpuComputePipelineRelease(pipeline);
        yawgpu::wgpuShaderModuleRelease(module);
        yawgpu::wgpuSamplerRelease(sampler);
        yawgpu::wgpuTextureViewRelease(view);
        yawgpu::wgpuTextureRelease(texture);
        yawgpu::wgpuQueueRelease(queue);
        yawgpu::wgpuDeviceRelease(device);
        yawgpu::wgpuAdapterRelease(adapter);
        yawgpu::wgpuInstanceRelease(instance);
    }
}

unsafe fn create_mip_texture(
    device: native::WGPUDevice,
    queue: native::WGPUQueue,
) -> native::WGPUTexture {
    let texture = yawgpu::wgpuDeviceCreateTexture(
        device,
        &native::WGPUTextureDescriptor {
            nextInChain: std::ptr::null_mut(),
            label: empty_string_view(),
            usage: native::WGPUTextureUsage_TextureBinding | native::WGPUTextureUsage_CopyDst,
            dimension: native::WGPUTextureDimension_2D,
            size: native::WGPUExtent3D {
                width: SIZE,
                height: SIZE,
                depthOrArrayLayers: 1,
            },
            format: native::WGPUTextureFormat_RGBA8Unorm,
            mipLevelCount: 2,
            sampleCount: 1,
            viewFormatCount: 0,
            viewFormats: std::ptr::null(),
        },
    );
    assert!(!texture.is_null());
    for (mip, value) in MIP_VALUES.iter().enumerate() {
        let extent = SIZE >> mip;
        let data: Vec<u8> = (0..extent * extent)
            .flat_map(|_| [*value, 0, 0, 255])
            .collect();
        yawgpu::wgpuQueueWriteTexture(
            queue,
            &native::WGPUTexelCopyTextureInfo {
                texture,
                mipLevel: u32::try_from(mip).expect("mip fits u32"),
                origin: native::WGPUOrigin3D { x: 0, y: 0, z: 0 },
                aspect: native::WGPUTextureAspect_All,
            },
            data.as_ptr().cast(),
            data.len(),
            &native::WGPUTexelCopyBufferLayout {
                offset: 0,
                bytesPerRow: extent * 4,
                rowsPerImage: extent,
            },
            &native::WGPUExtent3D {
                width: extent,
                height: extent,
                depthOrArrayLayers: 1,
            },
        );
    }
    texture
}

unsafe fn create_render_pipeline(
    device: native::WGPUDevice,
    module: native::WGPUShaderModule,
    fragment_entry: &str,
) -> native::WGPURenderPipeline {
    let target = native::WGPUColorTargetState {
        nextInChain: std::ptr::null_mut(),
        format: native::WGPUTextureFormat_RGBA8Unorm,
        blend: std::ptr::null(),
        writeMask: native::WGPUColorWriteMask_All,
    };
    let fragment = native::WGPUFragmentState {
        nextInChain: std::ptr::null_mut(),
        module,
        entryPoint: string_view(fragment_entry),
        constantCount: 0,
        constants: std::ptr::null(),
        targetCount: 1,
        targets: &target,
    };
    let mut descriptor: native::WGPURenderPipelineDescriptor = std::mem::zeroed();
    descriptor.label = empty_string_view();
    descriptor.vertex.module = module;
    descriptor.vertex.entryPoint = string_view("vs");
    descriptor.primitive.topology = native::WGPUPrimitiveTopology_TriangleList;
    descriptor.multisample.count = 1;
    descriptor.multisample.mask = u32::MAX;
    descriptor.fragment = &fragment;
    yawgpu::wgpuDeviceCreateRenderPipeline(device, &descriptor)
}

fn assert_no_errors(errors: &Arc<Mutex<Vec<yawgpu_core::DeviceError>>>, context: &str) {
    let errors = errors.lock().expect("error lock");
    assert!(
        errors.is_empty(),
        "{context}: unexpected device errors: {errors:?}"
    );
}
