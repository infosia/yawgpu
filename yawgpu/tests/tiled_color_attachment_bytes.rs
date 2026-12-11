#![cfg(feature = "tiled")]

use std::ptr::{null, null_mut};

use yawgpu::{
    native, YaWGPUAttachmentLayout, YaWGPUSubpassLayout, YaWGPUSubpassPassLayoutDescriptor,
};
use yawgpu_test::ValidationTest;

const FORMATS: [native::WGPUTextureFormat; 5] = [
    native::WGPUTextureFormat_RGBA8Unorm,
    native::WGPUTextureFormat_RGBA16Float,
    native::WGPUTextureFormat_RGBA16Float,
    native::WGPUTextureFormat_RGBA16Float,
    native::WGPUTextureFormat_RGBA8Unorm,
];
const EMPTY_LABEL: native::WGPUStringView = native::WGPUStringView {
    data: null(),
    length: 0,
};

#[test]
fn subpass_pass_layout_and_render_pass_accept_at_default_color_byte_limit() {
    let test = ValidationTest::new();
    unsafe {
        let mut limits = std::mem::zeroed::<native::WGPULimits>();
        assert_eq!(
            yawgpu::wgpuAdapterGetLimits(test.adapter(), &mut limits),
            native::WGPUStatus_Success,
        );
        assert_eq!(limits.maxColorAttachmentBytesPerSample, 256);
        assert_eq!(
            yawgpu::wgpuDeviceGetLimits(test.device(), &mut limits),
            native::WGPUStatus_Success,
        );
        assert_eq!(limits.maxColorAttachmentBytesPerSample, 32);
    }

    // RGBA8Unorm and RGBA16Float each cost 8 bytes per sample here.
    let formats = &FORMATS[..4];
    test.expect_no_validation_error(|| unsafe {
        create_and_release_layout(test.device(), formats);
        encode_render_pass(test.device(), formats);
    });
}

#[test]
fn subpass_pass_layout_and_render_pass_reject_above_default_color_byte_limit() {
    let test = ValidationTest::new();
    test.assert_device_error_after(
        || unsafe { create_and_release_layout(test.device(), &FORMATS) },
        None,
    );
    assert_eq!(
        test.errors()[0].message,
        "subpass pass layout color attachment bytes per sample exceed the device limit",
    );

    test.assert_device_error_after(
        || unsafe { encode_render_pass(test.device(), &FORMATS) },
        None,
    );
    assert_eq!(
        test.errors()[0].message,
        "render pass color attachment bytes per sample exceed the device limit",
    );
}

#[test]
fn subpass_pass_layout_and_render_pass_accept_at_requested_color_byte_limit() {
    let mut required = yawgpu::conv::map_limits_to_native(yawgpu_core::Limits::DEFAULT);
    required.maxColorAttachmentBytesPerSample = 40;
    let test = ValidationTest::with_limits(required);

    test.expect_no_validation_error(|| unsafe {
        let mut limits = std::mem::zeroed::<native::WGPULimits>();
        assert_eq!(
            yawgpu::wgpuDeviceGetLimits(test.device(), &mut limits),
            native::WGPUStatus_Success,
        );
        assert_eq!(limits.maxColorAttachmentBytesPerSample, 40);

        create_and_release_layout(test.device(), &FORMATS);
        encode_render_pass(test.device(), &FORMATS);
    });
}

unsafe fn create_and_release_layout(
    device: native::WGPUDevice,
    formats: &[native::WGPUTextureFormat],
) {
    let attachments: Vec<_> = formats
        .iter()
        .map(|&format| YaWGPUAttachmentLayout {
            format,
            sampleCount: 1,
        })
        .collect();
    let color_indices: Vec<_> = (0..attachments.len() as u32).collect();
    let subpass = YaWGPUSubpassLayout {
        colorAttachmentIndices: color_indices.as_ptr(),
        colorAttachmentIndexCount: color_indices.len(),
        usesDepthStencil: 0,
        inputAttachments: null(),
        inputAttachmentCount: 0,
    };
    let descriptor = YaWGPUSubpassPassLayoutDescriptor {
        nextInChain: null(),
        label: EMPTY_LABEL,
        colorAttachments: attachments.as_ptr(),
        colorAttachmentCount: attachments.len(),
        depthStencilAttachment: null(),
        subpasses: &subpass,
        subpassCount: 1,
        dependencies: null(),
        dependencyCount: 0,
    };
    let layout = yawgpu::yawgpuDeviceCreateSubpassPassLayout(device, &descriptor);
    assert!(!layout.is_null());
    yawgpu::yawgpuSubpassPassLayoutRelease(layout);
}

unsafe fn encode_render_pass(device: native::WGPUDevice, formats: &[native::WGPUTextureFormat]) {
    let attachments: Vec<_> = formats
        .iter()
        .map(|&format| {
            let texture = yawgpu::wgpuDeviceCreateTexture(
                device,
                &native::WGPUTextureDescriptor {
                    nextInChain: null_mut(),
                    label: EMPTY_LABEL,
                    usage: native::WGPUTextureUsage_RenderAttachment,
                    dimension: native::WGPUTextureDimension_2D,
                    size: native::WGPUExtent3D {
                        width: 4,
                        height: 4,
                        depthOrArrayLayers: 1,
                    },
                    format,
                    mipLevelCount: 1,
                    sampleCount: 1,
                    viewFormatCount: 0,
                    viewFormats: null(),
                },
            );
            assert!(!texture.is_null());
            let view = yawgpu::wgpuTextureCreateView(texture, null());
            assert!(!view.is_null());
            yawgpu::wgpuTextureRelease(texture);
            native::WGPURenderPassColorAttachment {
                nextInChain: null_mut(),
                view,
                depthSlice: native::WGPU_DEPTH_SLICE_UNDEFINED,
                resolveTarget: null(),
                loadOp: native::WGPULoadOp_Clear,
                storeOp: native::WGPUStoreOp_Store,
                clearValue: native::WGPUColor {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 0.0,
                },
            }
        })
        .collect();
    let descriptor = native::WGPURenderPassDescriptor {
        nextInChain: null_mut(),
        label: EMPTY_LABEL,
        colorAttachmentCount: attachments.len(),
        colorAttachments: attachments.as_ptr(),
        depthStencilAttachment: null(),
        occlusionQuerySet: null(),
        timestampWrites: null(),
    };
    let encoder = yawgpu::wgpuDeviceCreateCommandEncoder(device, null());
    assert!(!encoder.is_null());
    let pass = yawgpu::wgpuCommandEncoderBeginRenderPass(encoder, &descriptor);
    assert!(!pass.is_null());
    yawgpu::wgpuRenderPassEncoderEnd(pass);
    let commands = yawgpu::wgpuCommandEncoderFinish(encoder, null());
    assert!(!commands.is_null());

    yawgpu::wgpuCommandBufferRelease(commands);
    yawgpu::wgpuRenderPassEncoderRelease(pass);
    yawgpu::wgpuCommandEncoderRelease(encoder);
    for attachment in attachments {
        yawgpu::wgpuTextureViewRelease(attachment.view);
    }
}
