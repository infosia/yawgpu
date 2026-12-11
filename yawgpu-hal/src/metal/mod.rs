use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::CGSize;
use objc2_foundation::{NSArray, NSRange, NSString};
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBlitCommandEncoder, MTLBlitOption,
    MTLBuffer as MTLBufferTrait, MTLClearColor, MTLColorWriteMask, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCommonCounterSetTimestamp,
    MTLCommonCounterTimestamp, MTLCompareFunction, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCopyAllDevices, MTLCounter, MTLCounterSamplingPoint, MTLCounterSet,
    MTLCreateSystemDefaultDevice, MTLCullMode, MTLDepthClipMode, MTLDepthStencilDescriptor,
    MTLDepthStencilState, MTLDevice, MTLDrawable, MTLFunction, MTLGPUFamily, MTLIndexType,
    MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType,
    MTLReadWriteTextureTier, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineColorAttachmentDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState, MTLScissorRect, MTLSize,
    MTLStencilDescriptor, MTLStencilOperation, MTLStorageMode, MTLStoreAction,
    MTLTexture as MTLTextureTrait, MTLTextureDescriptor, MTLTextureSwizzle,
    MTLTextureSwizzleChannels, MTLTextureType, MTLTextureUsage, MTLVertexDescriptor,
    MTLVertexFormat, MTLVertexStepFunction, MTLViewport, MTLVisibilityResultMode, MTLWinding,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

use crate::{
    HalAddressMode, HalBlendFactor, HalBlendOperation, HalBoundBuffer, HalBoundExternalTexture,
    HalBoundSampler, HalBoundTexture, HalBuffer, HalBufferClear, HalBufferTextureCopy,
    HalBufferUsage, HalColorTargetState, HalCompareFunction, HalComputeDispatch, HalComputePass,
    HalCopy, HalCullMode, HalDepthStencilState, HalDescriptorBinding, HalDraw, HalError,
    HalExtent3d, HalFilterMode, HalFrontFace, HalIndexFormat, HalLimits, HalMipmapFilterMode,
    HalMslBufferSizeBinding, HalMslImmediates, HalPresentMode, HalPrimitiveTopology, HalQueryKind,
    HalQuerySet, HalRenderLoadOp, HalRenderPassCommand, HalRenderPassCommandStream,
    HalRenderPipelineDescriptor, HalResolveQuerySet, HalSampler, HalSamplerDescriptor,
    HalShaderSource, HalStencilFaceState, HalStencilOperation, HalSurfaceConfiguration, HalTexture,
    HalTextureClear, HalTextureCopy, HalTextureDescriptor, HalTextureFormat, HalTextureUsage,
    HalVertexFormat, HalVertexStepMode, SubmissionIndex,
};
#[cfg(feature = "tiled")]
use crate::{HalSubpassAttachmentResource, HalSubpassRenderPassCommand};

const BACKEND: &str = "metal";
const MAX_VERTEX_BUFFERS: u32 = 8;
const RESERVED_BUFFER_LENGTH_SLOT: u32 = 1;

/// Checks the allocation size before Metal's API validation can abort.
fn checked_buffer_length(
    device: &ProtocolObject<dyn MTLDevice>,
    size: u64,
    resource: &'static str,
) -> Result<usize, HalError> {
    checked_buffer_length_for_limit(size, device.maxBufferLength() as u64, resource)
}

fn checked_buffer_length_for_limit(
    size: u64,
    max: u64,
    resource: &'static str,
) -> Result<usize, HalError> {
    let error = HalError::OutOfMemory {
        backend: BACKEND,
        resource,
    };
    if size > max {
        return Err(error);
    }
    usize::try_from(size).map_err(|_| error)
}

/// First macOS or iOS version supporting the MSL relaxed math pragma.
#[cfg(any(test, target_os = "macos", target_os = "ios"))]
const fn relaxed_math_min_os_version(is_macos: bool) -> (isize, isize, isize) {
    if is_macos {
        (15, 0, 0)
    } else {
        (18, 0, 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetalGpuFamily {
    Apple1,
    Apple2,
    Apple3,
    Apple4,
    Apple5,
    Apple6,
    Apple7,
    Apple8,
    Apple9,
    Mac1,
    Mac2,
}

const APPLE_GPU_FAMILIES: [(MTLGPUFamily, MetalGpuFamily); 9] = [
    (MTLGPUFamily::Apple9, MetalGpuFamily::Apple9),
    (MTLGPUFamily::Apple8, MetalGpuFamily::Apple8),
    (MTLGPUFamily::Apple7, MetalGpuFamily::Apple7),
    (MTLGPUFamily::Apple6, MetalGpuFamily::Apple6),
    (MTLGPUFamily::Apple5, MetalGpuFamily::Apple5),
    (MTLGPUFamily::Apple4, MetalGpuFamily::Apple4),
    (MTLGPUFamily::Apple3, MetalGpuFamily::Apple3),
    (MTLGPUFamily::Apple2, MetalGpuFamily::Apple2),
    (MTLGPUFamily::Apple1, MetalGpuFamily::Apple1),
];

fn select_gpu_family(is_macos: bool, supports: impl Fn(MTLGPUFamily) -> bool) -> MetalGpuFamily {
    if is_macos && supports(MTLGPUFamily::Mac2) {
        return MetalGpuFamily::Mac2;
    }
    APPLE_GPU_FAMILIES
        .iter()
        .find_map(|&(family, limits_family)| supports(family).then_some(limits_family))
        .unwrap_or(MetalGpuFamily::Mac1)
}

fn supports_apple_gpu_family(supports: impl Fn(MTLGPUFamily) -> bool) -> bool {
    APPLE_GPU_FAMILIES
        .iter()
        .any(|&(family, _)| supports(family))
}

#[derive(Debug, Clone, Copy)]
struct MetalDeviceLimits {
    max_vertex_attribs_per_descriptor: u32,
    max_buffer_argument_entries_per_func: u32,
    max_sampler_state_argument_entries_per_func: u32,
    max_threads_per_threadgroup: u32,
    max_total_threadgroup_memory: u32,
    max_fragment_inputs: u32,
    max_fragment_input_components: u32,
    max_1d_texture_size: u32,
    max_2d_texture_size: u32,
    max_3d_texture_size: u32,
    max_texture_array_layers: u32,
    min_buffer_offset_alignment: u32,
    max_color_render_targets: u32,
    max_total_render_target_size: u32,
}

impl MetalDeviceLimits {
    fn for_family(family: MetalGpuFamily) -> Self {
        let index = family as usize;
        Self {
            max_vertex_attribs_per_descriptor: [31; 11][index],
            max_buffer_argument_entries_per_func: [31; 11][index],
            max_sampler_state_argument_entries_per_func: [16; 11][index],
            max_threads_per_threadgroup: [
                512, 512, 512, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024,
            ][index],
            max_total_threadgroup_memory: [
                16_352, 16_352, 16_384, 32_768, 32_768, 32_768, 32_768, 32_768, 32_768, 32_768,
                32_768,
            ][index],
            max_fragment_inputs: [60, 60, 60, 124, 124, 124, 124, 124, 124, 32, 32][index],
            max_fragment_input_components: [60, 60, 60, 124, 124, 124, 124, 124, 124, 124, 124]
                [index],
            max_1d_texture_size: [
                8192, 8192, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384,
            ][index],
            max_2d_texture_size: [
                8192, 8192, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384,
            ][index],
            max_3d_texture_size: [2048; 11][index],
            max_texture_array_layers: [2048; 11][index],
            min_buffer_offset_alignment: [4, 4, 4, 4, 4, 4, 4, 4, 4, 256, 256][index],
            max_color_render_targets: [4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8][index],
            max_total_render_target_size: [16, 32, 32, 64, 64, 64, 64, 64, 64, 128, 128][index],
        }
    }
}

/// Stores metal instance data used by validation and backend submission.
pub struct MetalInstance;

impl std::fmt::Debug for MetalInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalInstance").finish()
    }
}

impl MetalInstance {
    /// Creates a new instance.
    pub fn new() -> Result<Self, HalError> {
        Ok(Self)
    }

    /// Returns adapters exposed by this instance.
    #[must_use]
    pub fn enumerate_adapters(&self) -> Vec<MetalAdapter> {
        autoreleasepool(|_| {
            let mut adapters = Vec::new();
            if let Some(device) = MTLCreateSystemDefaultDevice() {
                adapters.push(MetalAdapter::new(device));
            }

            let devices: Retained<NSArray<ProtocolObject<dyn MTLDevice>>> = MTLCopyAllDevices();
            for device in devices {
                let registry_id = device.registryID();
                if adapters
                    .iter()
                    .any(|adapter: &MetalAdapter| adapter.registry_id() == registry_id)
                {
                    continue;
                }
                adapters.push(MetalAdapter::new(device));
            }
            adapters
        })
    }
}

/// Stores metal adapter data used by validation and backend submission.
#[derive(Clone)]
pub struct MetalAdapter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    name: String,
    read_write_texture_tier: MTLReadWriteTextureTier,
    /// Block 99 R1: Dawn's `IsGPUCounterSupported(timestamp)` answer, cached at construction.
    timestamp_query_supported: bool,
    /// Calibrated on first use; enumeration never samples or sleeps.
    timestamp_period: std::sync::OnceLock<f32>,
    /// Block 99 R2: `supports32BitFloatFiltering`, cached at construction.
    float32_filterable: bool,
}

impl std::fmt::Debug for MetalAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalAdapter")
            .field("name", &self.name)
            .finish()
    }
}

impl MetalAdapter {
    /// Returns Dawn's PCI vendor identity; iOS does not expose PCI information.
    fn vendor_id(&self) -> u32 {
        #[cfg(not(target_os = "ios"))]
        {
            crate::adapter_info::metal_vendor_id(&self.name)
        }
        #[cfg(target_os = "ios")]
        {
            0
        }
    }

    pub(crate) fn info(&self) -> crate::HalAdapterInfo {
        #[cfg(target_os = "macos")]
        let unified = self.device.hasUnifiedMemory();
        #[cfg(not(target_os = "macos"))]
        let unified = true;
        let ios = cfg!(target_os = "ios");
        let system = if ios { "iOS" } else { "macOS" };
        let process = objc2_foundation::NSProcessInfo::processInfo();
        let description = format!(
            "Metal driver on {system} {}",
            process.operatingSystemVersionString()
        );
        // Metal3 is only queried on operating systems that introduced it.
        let metal3_available =
            process.isOperatingSystemAtLeastVersion(objc2_foundation::NSOperatingSystemVersion {
                majorVersion: if ios { 16 } else { 13 },
                minorVersion: 0,
                patchVersion: 0,
            });
        let mut info = crate::HalAdapterInfo::new(
            self.vendor_id(),
            0,
            crate::adapter_info::metal_adapter_type(ios, unified),
            description,
        );
        info.architecture_name = crate::adapter_info::metal_architecture(
            metal3_available,
            metal3_available && self.device.supportsFamily(MTLGPUFamily::Metal3),
            self.device.supportsFamily(MTLGPUFamily::Common3),
            self.device.supportsFamily(MTLGPUFamily::Common2),
            self.device.supportsFamily(MTLGPUFamily::Common1),
        )
        .to_owned();
        info
    }

    /// Creates a new instance.
    #[must_use]
    pub fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        let name = device.name().to_string();
        let read_write_texture_tier = device.readWriteTextureSupport();
        let timestamp_query_supported = metal_device_has_timestamp_counter_set(&device)
            && metal_device_supports_counter_sampling(&device);
        let float32_filterable = device.supports32BitFloatFiltering();
        Self {
            device,
            name,
            read_write_texture_tier,
            timestamp_query_supported,
            timestamp_period: std::sync::OnceLock::new(),
            float32_filterable,
        }
    }

    /// Returns the name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the backend-reported supported limits.
    #[must_use]
    pub(crate) fn limits(&self) -> HalLimits {
        let family = self.gpu_family();
        let mtl = MetalDeviceLimits::for_family(family);
        let mut limits = HalLimits::DEFAULT;

        // Ported from Dawn PhysicalDeviceMTL.mm InitializeSupportedLimitsImpl
        // lines 815-973, including the kMTLLimits table and buffer argument
        // split arithmetic.
        limits.max_texture_dimension_1d = mtl.max_1d_texture_size;
        limits.max_texture_dimension_2d = mtl.max_2d_texture_size;
        limits.max_texture_dimension_3d = mtl.max_3d_texture_size;
        limits.max_texture_array_layers = mtl.max_texture_array_layers;
        limits.max_color_attachments = mtl.max_color_render_targets;
        limits.max_color_attachment_bytes_per_sample = mtl.max_total_render_target_size;

        let max_buffers_per_stage =
            mtl.max_buffer_argument_entries_per_func - RESERVED_BUFFER_LENGTH_SLOT;
        let base_max_buffers_per_stage = limits.max_storage_buffers_per_shader_stage
            + limits.max_uniform_buffers_per_shader_stage
            + MAX_VERTEX_BUFFERS;
        if max_buffers_per_stage > base_max_buffers_per_stage {
            limits.max_storage_buffers_per_shader_stage +=
                max_buffers_per_stage - base_max_buffers_per_stage;
        }

        // yawgpu binds Metal textures via the direct MSL argument table, whose
        // per-stage namespace is 31 slots (see yawgpu-core MAX_TEXTURE_SLOT = 30),
        // not Dawn's argument-buffer budget of maxTextureArgumentEntriesPerFunc.
        // Metal additionally caps read_write (storage) textures at 8 per stage.
        const MAX_TEXTURE_SLOTS: u32 = 31;
        const MAX_READ_WRITE_TEXTURES: u32 = 8;
        limits.max_sampled_textures_per_shader_stage = MAX_TEXTURE_SLOTS;
        limits.max_storage_textures_per_shader_stage = MAX_READ_WRITE_TEXTURES;

        limits.max_samplers_per_shader_stage = mtl.max_sampler_state_argument_entries_per_func;
        limits.max_dynamic_uniform_buffers_per_pipeline_layout = 11;
        limits.max_dynamic_storage_buffers_per_pipeline_layout = 11;
        limits.max_vertex_attributes =
            limits.max_vertex_buffers * mtl.max_vertex_attribs_per_descriptor;
        limits.max_inter_stage_shader_variables = if self.is_apple_gpu() {
            mtl.max_fragment_inputs
                .min(mtl.max_fragment_input_components / 4)
        } else {
            mtl.max_fragment_inputs.saturating_sub(4)
        };
        limits.max_compute_workgroup_storage_size = mtl.max_total_threadgroup_memory;
        limits.max_compute_invocations_per_workgroup = mtl.max_threads_per_threadgroup;
        limits.max_compute_workgroup_size_x = mtl.max_threads_per_threadgroup;
        limits.max_compute_workgroup_size_y = mtl.max_threads_per_threadgroup;
        limits.max_compute_workgroup_size_z = mtl.max_threads_per_threadgroup;
        limits.min_uniform_buffer_offset_alignment = mtl.min_buffer_offset_alignment;
        limits.min_storage_buffer_offset_alignment = mtl.min_buffer_offset_alignment;

        let max_buffer_length = self.device.maxBufferLength() as u64;
        let max_binding_size = max_buffer_length.min(u64::from(u32::MAX));
        limits.max_buffer_size = max_buffer_length;
        limits.max_uniform_buffer_binding_size = max_binding_size;
        limits.max_storage_buffer_binding_size = max_binding_size;

        limits.max_storage_buffers_in_fragment_stage = limits.max_storage_buffers_per_shader_stage;
        limits.max_storage_textures_in_fragment_stage =
            limits.max_storage_textures_per_shader_stage;
        limits.max_storage_buffers_in_vertex_stage = limits.max_storage_buffers_per_shader_stage;
        limits.max_storage_textures_in_vertex_stage = limits.max_storage_textures_per_shader_stage;

        // Block 94 S2: Metal now executes SetImmediates (encode.rs
        // `encode_render_immediates` / `encode_compute_immediates`), so it
        // advertises Dawn's base-tier `maxImmediateSize` (`kMaxImmediateDataBytes`,
        // dawn/common/Constants.h) like Noop already does (S1). `HalLimits::DEFAULT`
        // and Vulkan stay 0 until S3.
        limits.max_immediate_size = 64;

        limits
    }

    fn gpu_family(&self) -> MetalGpuFamily {
        select_gpu_family(cfg!(target_os = "macos"), |family| {
            self.device.supportsFamily(family)
        })
    }

    fn is_apple_gpu(&self) -> bool {
        supports_apple_gpu_family(|family| self.device.supportsFamily(family))
    }

    /// Returns the IORegistry ID for this adapter's Metal device.
    #[must_use]
    pub fn registry_id(&self) -> u64 {
        self.device.registryID()
    }

    /// Returns true when BC texture compression is supported.
    #[must_use]
    pub fn supports_texture_compression_bc(&self) -> bool {
        self.device.supportsBCTextureCompression()
    }

    /// Returns true when 3D BC texture compression is supported.
    #[must_use]
    pub fn supports_texture_compression_bc_sliced_3d(&self) -> bool {
        self.device.supportsBCTextureCompression()
    }

    /// Returns true when ETC2/EAC texture compression is supported.
    #[must_use]
    pub fn supports_texture_compression_etc2(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple2)
    }

    /// Returns true when ASTC LDR texture compression is supported.
    #[must_use]
    pub fn supports_texture_compression_astc(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple3)
    }

    /// Returns true when 3D ASTC texture compression is supported.
    #[must_use]
    pub fn supports_texture_compression_astc_sliced_3d(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple3)
    }

    /// Returns true when texture view component swizzling is supported.
    #[must_use]
    pub fn supports_texture_component_swizzle(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Mac2)
            || self.device.supportsFamily(MTLGPUFamily::Apple2)
    }

    /// Returns true when WebGPU texture format tier 1 is supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_texture_formats_tier1(&self) -> bool {
        true
    }

    /// Returns true when Metal reports read-write texture tier 2, matching Dawn's rule.
    #[must_use]
    pub(super) fn supports_texture_formats_tier2(&self) -> bool {
        self.read_write_texture_tier == MTLReadWriteTextureTier::Tier2
    }

    /// Returns true when `Rg11b10Ufloat` is renderable. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_rg11b10ufloat_renderable(&self) -> bool {
        true
    }

    /// Returns true when BGRA8 unorm storage textures are supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_bgra8unorm_storage(&self) -> bool {
        true
    }

    /// Returns true when 32-bit float textures are filterable: the cached
    /// `supports32BitFloatFiltering` device answer (Block 99 R2, Dawn
    /// `PhysicalDeviceMTL.mm` `InitializeSupportedFeaturesImpl`).
    #[must_use]
    pub(super) fn supports_float32_filterable(&self) -> bool {
        self.float32_filterable
    }

    /// Calibrates nanoseconds per timestamp tick on first use and caches it.
    /// Unsupported adapters return the identity period without sampling.
    #[must_use]
    pub(crate) fn timestamp_period(&self) -> f32 {
        *self.timestamp_period.get_or_init(|| {
            if self.supports_timestamp_query() {
                calibrate_timestamp_period(&self.device)
            } else {
                1.0
            }
        })
    }

    /// Returns true when timestamp queries are supported: the device exposes
    /// the `timestamp` counter set with the `timestamp` counter and can sample
    /// counters at a stage or command boundary (Block 99 R1, Dawn
    /// `IsGPUCounterSupported`). Cached at construction.
    #[must_use]
    pub(super) fn supports_timestamp_query(&self) -> bool {
        self.timestamp_query_supported
    }

    /// Returns true when Depth32FloatStencil8 textures are supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_depth32float_stencil8(&self) -> bool {
        true
    }

    /// Returns true when WGSL `shader-f16` is supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_shader_float16(&self) -> bool {
        true
    }

    /// Returns true when compressed texture dimensions may be unaligned.
    #[must_use]
    pub(super) fn supports_texture_compression_unaligned(&self) -> bool {
        true
    }

    /// Returns true when WGSL `atomic_vec2u_min_max` is supported.
    #[must_use]
    pub(super) fn supports_atomic_vec2u_min_max(&self) -> bool {
        atomic_vec2u_min_max_supported(
            self.device.supportsFamily(MTLGPUFamily::Apple9),
            self.device.supportsFamily(MTLGPUFamily::Mac2),
            self.device.supportsFamily(MTLGPUFamily::Apple8),
        )
    }

    /// Returns true when WGSL `subgroups` is supported.
    #[must_use]
    pub(super) fn supports_subgroups(&self) -> bool {
        subgroups_supported(
            self.device.supportsFamily(MTLGPUFamily::Apple6),
            self.device.supportsFamily(MTLGPUFamily::Mac2),
        )
    }

    /// Returns true when depth clip control is supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_depth_clip_control(&self) -> bool {
        true
    }

    /// Returns true when float32 color target blending is supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_float32_blendable(&self) -> bool {
        true
    }

    /// Returns true when dual-source blending is supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_dual_source_blending(&self) -> bool {
        true
    }

    /// Returns true when WGSL clip distances are supported. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_clip_distances(&self) -> bool {
        true
    }

    /// Returns true when WGSL primitive index is supported.
    #[must_use]
    pub(super) fn supports_primitive_index(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Apple7)
    }

    /// Returns true when indirect draws support non-zero first instance values. Dawn enables this unconditionally on Metal, so the literal mirrors its rule.
    #[must_use]
    pub(super) fn supports_indirect_first_instance(&self) -> bool {
        true
    }

    /// Returns the subgroup size range regardless of subgroup feature support.
    #[must_use]
    pub(super) fn subgroup_size_range(&self) -> Option<(u32, u32)> {
        reported_subgroup_size_range_for_vendor(self.vendor_id())
    }

    /// Returns the 8×8×8 configurations on subgroup-capable Apple7 and later devices.
    #[must_use]
    pub(super) fn subgroup_matrix_configs(&self) -> Vec<crate::HalSubgroupMatrixConfig> {
        subgroup_matrix_configs_for_family(
            self.device.supportsFamily(MTLGPUFamily::Apple7),
            self.supports_subgroups(),
        )
    }

    /// Returns the explicit compute subgroup size capabilities.
    ///
    /// A fixed subgroup width satisfies an explicit size without an MSL option.
    #[must_use]
    pub(super) fn subgroup_size_control_caps(&self) -> Option<crate::HalSubgroupSizeControlCaps> {
        subgroup_size_control_caps_for_range(
            self.subgroup_size_range(),
            self.supports_subgroups(),
            MetalDeviceLimits::for_family(self.gpu_family()).max_threads_per_threadgroup,
        )
    }

    /// Creates a device (and its default queue) on this adapter.
    #[must_use = "device creation can fail"]
    pub fn create_device(&self) -> Result<MetalDevice, HalError> {
        let queue = self
            .device
            .newCommandQueue()
            .ok_or(HalError::DeviceCreationFailed { backend: BACKEND })?;
        let timestamp_resources = Arc::new(MetalTimestampResources {
            counter_sampling_at_stage_boundary: self
                .device
                .supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary),
            counter_sampling_at_command_boundary: self
                .device
                .supportsCounterSampling(MTLCounterSamplingPoint::AtDrawBoundary)
                && self
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary)
                && self
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtBlitBoundary),
            mock_blit: std::sync::OnceLock::new(),
            serialize_timestamps: self.device.supportsFamily(MTLGPUFamily::Apple8),
        });
        #[cfg(target_os = "macos")]
        let os_at_least_26_6_1 = objc2_foundation::NSProcessInfo::processInfo()
            .isOperatingSystemAtLeastVersion(objc2_foundation::NSOperatingSystemVersion {
                majorVersion: crate::shader_workarounds::METAL_U32_DIV_MOD_FIXED_VERSION.0,
                minorVersion: crate::shader_workarounds::METAL_U32_DIV_MOD_FIXED_VERSION.1,
                patchVersion: crate::shader_workarounds::METAL_U32_DIV_MOD_FIXED_VERSION.2,
            });
        #[cfg(not(target_os = "macos"))]
        let os_at_least_26_6_1 = false;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let supports_relaxed_math = {
            let version = relaxed_math_min_os_version(cfg!(target_os = "macos"));
            objc2_foundation::NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(
                objc2_foundation::NSOperatingSystemVersion {
                    majorVersion: version.0,
                    minorVersion: version.1,
                    patchVersion: version.2,
                },
            )
        };
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let supports_relaxed_math = false;
        let forced = std::env::var("YAWGPU_FORCE_SHADER_WORKAROUNDS").ok();
        let (is_intel, is_amd) = crate::shader_workarounds::metal_vendor_flags(&self.name);
        let shader_workarounds = crate::HalShaderWorkarounds::for_metal(
            cfg!(target_os = "macos"),
            self.is_apple_gpu(),
            is_intel,
            os_at_least_26_6_1,
            is_amd,
            self.device.supportsFamily(MTLGPUFamily::Apple9),
        )
        .with_forced(crate::HalShaderWorkarounds::parse_forced(forced.as_deref()));
        Ok(MetalDevice {
            shader_workarounds,
            supports_relaxed_math,
            timestamp_resources: timestamp_resources.clone(),
            counter_sample_pool: counter_sample_pool::CounterSamplePool::default(),
            device: self.device.clone(),
            allocations: AtomicU64::new(0),
            queue: MetalQueue {
                timestamp_resources,
                inner: queue,
                submission_lock: Arc::new(Mutex::new(())),
                submissions: Arc::new(Mutex::new(queue::MetalSubmissionTracker::new())),
            },
        })
    }
}

fn subgroups_supported(apple6: bool, mac2: bool) -> bool {
    apple6 || mac2
}

fn subgroup_matrix_configs_for_family(
    apple7: bool,
    subgroups: bool,
) -> Vec<crate::HalSubgroupMatrixConfig> {
    use crate::HalSubgroupMatrixComponentType::{F16, F32};
    use crate::HalSubgroupMatrixConfig;

    if !apple7 || !subgroups {
        return Vec::new();
    }
    vec![
        HalSubgroupMatrixConfig::new(F32, F32, 8, 8, 8),
        HalSubgroupMatrixConfig::new(F16, F16, 8, 8, 8),
    ]
}

fn atomic_vec2u_min_max_supported(apple9: bool, mac2: bool, apple8: bool) -> bool {
    apple9 || (mac2 && apple8)
}

/// Apple GPUs have a fixed SIMD width; other vendors expose the derivative-group
/// minimum and the 64-bit MSL ballot maximum, matching Dawn.
fn subgroup_size_range_for_vendor(vendor_id: u32) -> (u32, u32) {
    if vendor_id == 0x106b {
        (32, 32)
    } else {
        (4, 64)
    }
}

fn reported_subgroup_size_range_for_vendor(vendor_id: u32) -> Option<(u32, u32)> {
    Some(subgroup_size_range_for_vendor(vendor_id))
}

fn subgroup_size_control_caps_for_range(
    range: Option<(u32, u32)>,
    subgroups: bool,
    max_threads_per_threadgroup: u32,
) -> Option<crate::HalSubgroupSizeControlCaps> {
    let (min, max) = range.filter(|_| subgroups)?;
    if min == 0 || min != max {
        return None;
    }
    Some(crate::HalSubgroupSizeControlCaps::new(
        min,
        max,
        max_threads_per_threadgroup / min,
    ))
}

/// Returns true when `device.counterSets()` contains a set named
/// `MTLCommonCounterSetTimestamp` whose counters include
/// `MTLCommonCounterTimestamp` (Block 99 R1(a); Dawn `IsGPUCounterSupported`,
/// `PhysicalDeviceMTL.mm`). Names are compared case-insensitively like Dawn's
/// `caseInsensitiveCompare:`; the first set matching by name decides.
#[must_use]
pub(super) fn metal_device_has_timestamp_counter_set(
    device: &ProtocolObject<dyn MTLDevice>,
) -> bool {
    // SAFETY: Metal exports this immutable NSString constant.
    let counter_name = unsafe { MTLCommonCounterTimestamp.to_string().to_lowercase() };
    let Some(counter_set) = metal_timestamp_counter_set(device) else {
        return false;
    };
    counter_set
        .counters()
        .iter()
        .any(|counter| counter.name().to_string().to_lowercase() == counter_name)
}

#[must_use]
fn metal_timestamp_counter_set(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
    // SAFETY: Metal exports this immutable NSString constant.
    let name = unsafe { MTLCommonCounterSetTimestamp.to_string().to_lowercase() };
    device
        .counterSets()?
        .iter()
        .find(|set| set.name().to_string().to_lowercase() == name)
}

// Shared by the device and queue clones, including queues outliving their device.
struct MetalTimestampResources {
    counter_sampling_at_stage_boundary: bool,
    counter_sampling_at_command_boundary: bool,
    mock_blit: std::sync::OnceLock<MetalBuffer>,
    /// Dawn `MetalSerializeTimestampGenerationAndResolution` (crbug.com/372698905):
    /// on Apple8+ GPUs the counter resolve can race with timestamp samples
    /// taken by earlier compute / render passes, so before every timestamp
    /// resolve the queue signals and then waits on a per-submission shared event
    /// (`encodeSignalEvent:value:` + `encodeWaitForEvent:value:`), which
    /// forces the samples to land first. Measured 2026-09-22 on an M2: without
    /// it a stamp written after a compute or render pass resolves to 0.
    serialize_timestamps: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum TimestampSamplingMode {
    StageBoundary,
    CommandBoundary,
}

#[must_use]
fn timestamp_sampling_mode(stage: bool, command: bool) -> Option<TimestampSamplingMode> {
    if stage {
        Some(TimestampSamplingMode::StageBoundary)
    } else if command {
        Some(TimestampSamplingMode::CommandBoundary)
    } else {
        None
    }
}

#[must_use]
fn timestamp_period_from_samples(cpu0: u64, gpu0: u64, cpu1: u64, gpu1: u64) -> f32 {
    if gpu1 <= gpu0 || cpu1 <= cpu0 {
        return 1.0;
    }
    ((cpu1 - cpu0) as f64 / (gpu1 - gpu0) as f64) as f32
}

#[must_use]
fn calibrate_timestamp_period(device: &ProtocolObject<dyn MTLDevice>) -> f32 {
    let (mut cpu0, mut gpu0, mut cpu1, mut gpu1) = (0, 0, 0, 0);
    // SAFETY: All four out-pointers refer to initialized, live MTLTimestamp values.
    unsafe {
        device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu0), NonNull::from(&mut gpu0));
        std::thread::sleep(std::time::Duration::from_millis(2));
        device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu1), NonNull::from(&mut gpu1));
    }
    timestamp_period_from_samples(cpu0, gpu0, cpu1, gpu1)
}

/// Dawn's counter-sampling disjunction as a pure function of the four
/// `supportsCounterSampling:` answers (Block 99 R1(b)): sampling at the stage
/// boundary, **or** at every command boundary (draw, dispatch and blit).
#[must_use]
pub(super) fn counter_sampling_supported(
    stage: bool,
    draw: bool,
    dispatch: bool,
    blit: bool,
) -> bool {
    stage || (draw && dispatch && blit)
}

/// Returns true when the device can sample GPU counters at a stage boundary or
/// at every command boundary (Block 99 R1(b); Dawn
/// `SupportCounterSamplingAtStageBoundary || SupportCounterSamplingAtCommandBoundary`,
/// `UtilsMetal.mm`). Block 102 reuses this to pick stage- vs command-boundary
/// timestamp sampling.
#[must_use]
pub(super) fn metal_device_supports_counter_sampling(
    device: &ProtocolObject<dyn MTLDevice>,
) -> bool {
    counter_sampling_supported(
        device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary),
        device.supportsCounterSampling(MTLCounterSamplingPoint::AtDrawBoundary),
        device.supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary),
        device.supportsCounterSampling(MTLCounterSamplingPoint::AtBlitBoundary),
    )
}

mod buffer;
mod counter_sample_pool;
mod device;
mod encode;
mod format;
mod pipeline;
mod query_set;
mod queue;
mod surface;
use self::encode::*;
use self::format::*;
use self::pipeline::*;
use self::texture::*;
#[cfg(test)]
mod test_helpers;
mod texture;

pub use buffer::MetalBuffer;
pub use device::MetalDevice;
pub use pipeline::{MetalComputePipeline, MetalRenderPipeline};
pub use query_set::MetalQuerySet;
pub use queue::MetalQueue;
pub use surface::MetalSurface;
pub use texture::{MetalSampler, MetalTexture};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_gpu_family_matches_dawn_order() {
        use MTLGPUFamily as Family;

        let a15_families = [
            Family::Apple1,
            Family::Apple2,
            Family::Apple3,
            Family::Apple4,
            Family::Apple5,
            Family::Apple6,
            Family::Apple7,
            Family::Apple8,
        ];
        let apple_silicon_mac = |family| family == Family::Mac2 || a15_families.contains(&family);
        assert_eq!(
            select_gpu_family(true, apple_silicon_mac),
            MetalGpuFamily::Mac2
        );
        assert_eq!(
            select_gpu_family(true, |family| family == Family::Mac2),
            MetalGpuFamily::Mac2,
        );
        assert_eq!(
            select_gpu_family(false, |family| {
                assert_ne!(family, Family::Mac2);
                a15_families.contains(&family)
            }),
            MetalGpuFamily::Apple8,
        );
        assert_eq!(select_gpu_family(true, |_| false), MetalGpuFamily::Mac1);
        assert_eq!(select_gpu_family(false, |_| false), MetalGpuFamily::Mac1);
    }

    #[test]
    fn supports_apple_gpu_family_detects_each_apple_family() {
        use MTLGPUFamily as Family;

        for apple_family in [
            Family::Apple1,
            Family::Apple2,
            Family::Apple3,
            Family::Apple4,
            Family::Apple5,
            Family::Apple6,
            Family::Apple7,
            Family::Apple8,
            Family::Apple9,
        ] {
            assert!(supports_apple_gpu_family(|family| family == apple_family));
        }
        assert!(supports_apple_gpu_family(|family| {
            matches!(family, Family::Mac2 | Family::Apple8)
        }));
        assert!(!supports_apple_gpu_family(|family| family == Family::Mac2));
        assert!(!supports_apple_gpu_family(|_| false));
    }

    #[test]
    fn checked_buffer_length_enforces_the_device_limit() {
        let max = 1024;
        let resource = "test buffer";
        assert_eq!(
            checked_buffer_length_for_limit(0, max, resource).unwrap(),
            0
        );
        assert_eq!(
            checked_buffer_length_for_limit(max, max, resource).unwrap(),
            1024
        );
        for size in [max + 1, u64::MAX] {
            assert!(matches!(
                checked_buffer_length_for_limit(size, max, resource),
                Err(HalError::OutOfMemory {
                    backend: BACKEND,
                    resource: "test buffer",
                })
            ));
        }
    }

    #[test]
    fn subgroup_vendor_zero_has_variable_range_without_size_control() {
        let range = subgroup_size_range_for_vendor(0);
        assert_eq!(range, (4, 64));
        assert_eq!(
            subgroup_size_control_caps_for_range(Some(range), true, 1024),
            None
        );
    }

    #[test]
    fn subgroup_ranges_follow_adapter_vendor_detection() {
        for (name, expected) in [
            ("Apple M2", (32, 32)),
            ("Intel Apple Radeon", (32, 32)),
            ("AMD Apple", (4, 64)),
            ("Intel HD Graphics", (4, 64)),
            ("Radeon Pro", (4, 64)),
            ("Geforce", (4, 64)),
            ("unknown", (4, 64)),
        ] {
            assert_eq!(
                subgroup_size_range_for_vendor(crate::adapter_info::metal_vendor_id(name)),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn subgroup_matrix_configs_require_apple7_and_subgroups() {
        use crate::HalSubgroupMatrixComponentType::{F16, F32};
        use crate::HalSubgroupMatrixConfig;

        assert_eq!(
            subgroup_matrix_configs_for_family(true, true),
            [
                HalSubgroupMatrixConfig::new(F32, F32, 8, 8, 8),
                HalSubgroupMatrixConfig::new(F16, F16, 8, 8, 8),
            ]
        );
        assert!(subgroup_matrix_configs_for_family(false, true).is_empty());
        assert!(subgroup_matrix_configs_for_family(true, false).is_empty());
        assert!(subgroup_matrix_configs_for_family(false, false).is_empty());
    }

    #[test]
    #[ignore = "requires a real Metal GPU"]
    fn subgroup_matrix_configs_follow_device_apple7_support() {
        let Some(device) = test_helpers::metal_device_or_skip() else {
            return;
        };
        let adapter = MetalAdapter::new(device.device.clone());
        let configs = adapter.subgroup_matrix_configs();
        if device.device.supportsFamily(MTLGPUFamily::Apple7) {
            assert!(!configs.is_empty());
        } else {
            assert!(configs.is_empty());
        }
    }

    #[test]
    fn subgroup_size_control_requires_a_supported_fixed_range() {
        for range in [None, Some((4, 64)), Some((0, 0))] {
            assert_eq!(
                subgroup_size_control_caps_for_range(range, true, 1024),
                None
            );
        }
        for (size, threads, count) in [(32, 1024, 32), (32, 512, 16), (16, 1024, 64)] {
            assert_eq!(
                subgroup_size_control_caps_for_range(Some((size, size)), true, threads),
                Some(crate::HalSubgroupSizeControlCaps::new(size, size, count))
            );
        }
        // Every family that supports Apple subgroups has a 1024-thread limit.
        for family in [
            MetalGpuFamily::Apple6,
            MetalGpuFamily::Apple7,
            MetalGpuFamily::Apple8,
            MetalGpuFamily::Apple9,
        ] {
            let threads = MetalDeviceLimits::for_family(family).max_threads_per_threadgroup;
            let caps = subgroup_size_control_caps_for_range(Some((32, 32)), true, threads).unwrap();
            assert_eq!(caps.max_compute_workgroup_subgroups, 32);
            assert_eq!(caps.max_compute_workgroup_subgroups * 32, threads);
        }
    }

    #[test]
    #[ignore = "requires a real Metal GPU; Block 140 subgroup-size-control"]
    fn apple_gpu_advertises_fixed_subgroup_size_control() {
        let Some(device) = test_helpers::metal_device_or_skip() else {
            return;
        };
        let adapter = MetalAdapter::new(device.device.clone());
        let apple = adapter.vendor_id() == 0x106b;
        let range = adapter.subgroup_size_range();
        assert!(range.is_some());
        let caps = adapter.subgroup_size_control_caps();
        eprintln!("{}: range {range:?}, caps {caps:?}", adapter.name());
        if apple && adapter.supports_subgroups() {
            assert_eq!(range, Some((32, 32)));
            let caps = caps.expect("Apple GPUs advertise subgroup-size-control");
            assert_eq!((caps.min_size, caps.max_size), (32, 32));
            assert_eq!(caps.max_compute_workgroup_subgroups, 1024 / 32);
        } else if adapter.vendor_id() == 0 && adapter.supports_subgroups() {
            assert_eq!(range, Some((4, 64)));
            assert_eq!(caps, None);
        }
    }

    #[test]
    #[ignore = "requires a real Metal GPU; Block 135 adapter identity"]
    fn adapter_info_reports_apple_identity() {
        let Some(device) = test_helpers::metal_device_or_skip() else {
            return;
        };
        let adapter = MetalAdapter::new(device.device.clone());
        let apple = adapter.name().contains("Apple");
        let info = crate::HalAdapter::Metal(adapter).info();
        eprintln!("{info:?}");
        if cfg!(target_os = "ios") {
            assert_eq!(info.vendor_id, 0);
            assert_eq!(info.vendor_name, "");
        } else if apple {
            assert_eq!(info.vendor_id, 0x106b);
            assert_eq!(info.vendor_name, "apple");
            assert!(
                info.architecture_name == "metal-3"
                    || info.architecture_name.starts_with("common-")
            );
        }
        assert_eq!(info.device_id, 0);
        assert!(info.driver_description.starts_with("Metal driver on "));
    }

    #[test]
    #[ignore = "manual real-backend test"]
    fn forced_shader_workarounds_reach_metal_device() {
        let _lock = crate::shader_workarounds::FORCE_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::env::set_var("YAWGPU_FORCE_SHADER_WORKAROUNDS", "fix_u32_div_mod");
        let device = test_helpers::metal_device_or_skip();
        std::env::remove_var("YAWGPU_FORCE_SHADER_WORKAROUNDS");
        let Some(device) = device else { return };
        let device = crate::HalDevice::Metal(device);
        assert!(device.shader_workarounds().fix_u32_div_mod);
    }

    #[test]
    fn subgroup_gate_uses_apple6_or_mac2() {
        assert!(subgroups_supported(true, false));
        assert!(subgroups_supported(false, true));
        assert!(subgroups_supported(true, true));
        assert!(!subgroups_supported(false, false));
    }

    #[test]
    fn subgroup_range_is_reported_without_subgroup_support() {
        for (vendor, expected) in [
            (0x106b, Some((32, 32))),
            (0x8086, Some((4, 64))),
            (0x1002, Some((4, 64))),
            (0, Some((4, 64))),
        ] {
            let range = reported_subgroup_size_range_for_vendor(vendor);
            assert_eq!(range, expected);
            assert_eq!(
                subgroup_size_control_caps_for_range(range, false, 1024),
                None
            );
        }
    }

    #[test]
    fn atomic_vec2u_min_max_requires_apple9_or_mac2_and_apple8() {
        for (apple9, mac2, apple8, expected) in [
            (false, false, false, false),
            (false, false, true, false),
            (false, true, false, false),
            (false, true, true, true),
            (true, false, false, true),
            (true, false, true, true),
            (true, true, false, true),
            (true, true, true, true),
        ] {
            assert_eq!(
                atomic_vec2u_min_max_supported(apple9, mac2, apple8),
                expected,
                "apple9={apple9}, mac2={mac2}, apple8={apple8}"
            );
        }
    }

    #[test]
    fn metal_relaxed_math_min_os_version_matches_dawn() {
        assert_eq!(relaxed_math_min_os_version(true), (15, 0, 0));
        assert_eq!(relaxed_math_min_os_version(false), (18, 0, 0));
    }

    #[test]
    fn timestamp_sampling_mode_prefers_stage_boundary() {
        assert_eq!(
            timestamp_sampling_mode(true, true),
            Some(TimestampSamplingMode::StageBoundary)
        );
        assert_eq!(
            timestamp_sampling_mode(true, false),
            Some(TimestampSamplingMode::StageBoundary)
        );
        assert_eq!(
            timestamp_sampling_mode(false, true),
            Some(TimestampSamplingMode::CommandBoundary)
        );
        assert_eq!(timestamp_sampling_mode(false, false), None);
    }

    #[test]
    fn timestamp_period_from_samples_normal() {
        assert_eq!(timestamp_period_from_samples(100, 20, 300, 30), 20.0);
    }

    #[test]
    fn timestamp_period_from_samples_gpu_reset() {
        assert_eq!(timestamp_period_from_samples(100, 20, 300, 10), 1.0);
    }

    #[test]
    fn timestamp_period_from_samples_cpu_reset() {
        assert_eq!(timestamp_period_from_samples(100, 20, 50, 30), 1.0);
        assert_eq!(timestamp_period_from_samples(100, 20, 100, 30), 1.0);
    }

    #[test]
    fn timestamp_period_from_samples_equal_gpu() {
        assert_eq!(timestamp_period_from_samples(100, 20, 300, 20), 1.0);
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_timestamp_period_is_finite_and_positive() {
        let device = test_helpers::metal_device();
        let adapter = MetalAdapter::new(device.device.clone());
        assert!(adapter.timestamp_period.get().is_none());
        let period = adapter.timestamp_period();
        assert!(period.is_finite() && period > 0.0);
        assert_eq!(adapter.timestamp_period(), period);
        if !adapter.supports_timestamp_query() {
            assert_eq!(period, 1.0);
        }
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_instance_new_constructs() {
        MetalInstance::new().expect("create Metal instance");
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_instance_enumerate_adapters_returns_devices() {
        let adapters = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters();
        assert!(!adapters.is_empty());
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_enumerate_adapters_returns_dedup_set_with_registry_id() {
        let adapters = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters();
        assert!(!adapters.is_empty());

        let mut registry_ids = std::collections::BTreeSet::new();
        for adapter in &adapters {
            assert!(
                registry_ids.insert(adapter.registry_id()),
                "duplicate Metal registry ID"
            );
        }
        assert_ne!(adapters[0].registry_id(), 0);
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_new_captures_device_name() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        let rebuilt = MetalAdapter::new(adapter.device.clone());
        assert_eq!(rebuilt.name(), adapter.name());
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_name_returns_non_empty_name() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        assert!(!adapter.name().is_empty());
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_limits_reports_real_device_limits() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        let limits = adapter.limits();

        assert!(limits.max_texture_dimension_2d >= 8192);
        assert!(limits.max_compute_invocations_per_workgroup >= 256);
        // Block 94 S2: Metal now executes SetImmediates, so it advertises
        // Dawn's base-tier maxImmediateSize like Noop.
        assert_eq!(limits.max_immediate_size, 64);
        if cfg!(target_os = "macos") && adapter.name().starts_with("Apple M") {
            assert_eq!(limits.max_color_attachment_bytes_per_sample, 128);
            assert_eq!(limits.max_inter_stage_shader_variables, 31);
            assert_eq!(limits.min_uniform_buffer_offset_alignment, 256);
            assert_eq!(limits.min_storage_buffer_offset_alignment, 256);
        }
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_supports_texture_component_swizzle_matches_supported_families() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");

        assert_eq!(
            adapter.supports_texture_component_swizzle(),
            adapter.device.supportsFamily(MTLGPUFamily::Mac2)
                || adapter.device.supportsFamily(MTLGPUFamily::Apple2)
        );
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_texture_formats_tier2_matches_cached_device_query() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        let fresh_tier = adapter.device.readWriteTextureSupport();

        assert_eq!(adapter.read_write_texture_tier, fresh_tier);
        assert_eq!(
            adapter.supports_texture_formats_tier2(),
            fresh_tier == MTLReadWriteTextureTier::Tier2
        );
    }

    /// Block 99 R1(b): stage-boundary sampling alone is sufficient.
    #[test]
    fn counter_sampling_supported_stage_only_is_supported() {
        assert!(counter_sampling_supported(true, false, false, false));
    }

    /// Block 99 R1(b): draw, dispatch and blit together form a command boundary.
    #[test]
    fn counter_sampling_supported_draw_dispatch_blit_is_supported() {
        assert!(counter_sampling_supported(false, true, true, true));
    }

    /// Block 99 R1(b): a partial command boundary (no blit) is not enough.
    #[test]
    fn counter_sampling_supported_draw_dispatch_without_blit_is_unsupported() {
        assert!(!counter_sampling_supported(false, true, true, false));
    }

    /// Block 99 R1(b): no sampling point at all means no counter sampling.
    #[test]
    fn counter_sampling_supported_none_is_unsupported() {
        assert!(!counter_sampling_supported(false, false, false, false));
    }

    /// Block 99 R1: the cached `timestamp-query` answer equals a fresh
    /// recomputation from the device through the two `pub(super)` halves.
    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_timestamp_query_matches_fresh_device_query() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        let fresh = metal_device_has_timestamp_counter_set(&adapter.device)
            && metal_device_supports_counter_sampling(&adapter.device);

        assert_eq!(adapter.timestamp_query_supported, fresh);
        assert_eq!(adapter.supports_timestamp_query(), fresh);
        assert_eq!(
            metal_device_supports_counter_sampling(&adapter.device),
            counter_sampling_supported(
                adapter
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary),
                adapter
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtDrawBoundary),
                adapter
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary),
                adapter
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtBlitBoundary),
            )
        );
    }

    /// Block 99 R2: the cached `float32-filterable` answer equals
    /// `supports32BitFloatFiltering` on the device.
    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_float32_filterable_matches_supports_32bit_float_filtering() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        let fresh = adapter.device.supports32BitFloatFiltering();

        assert_eq!(adapter.float32_filterable, fresh);
        assert_eq!(adapter.supports_float32_filterable(), fresh);
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_supports_astc_compression_on_apple8_m2() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");

        assert!(adapter.device.supportsFamily(MTLGPUFamily::Apple8));
        assert!(adapter.supports_texture_compression_astc());
        assert!(adapter.supports_texture_compression_astc_sliced_3d());
        assert_eq!(
            adapter.supports_texture_compression_bc_sliced_3d(),
            adapter.supports_texture_compression_bc()
        );
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    #[cfg(feature = "metal")]
    fn metal_adapter_create_device_returns_zero_allocation_device() {
        let adapter = MetalInstance::new()
            .expect("create Metal instance")
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("at least one Metal adapter");
        let device = adapter.create_device().expect("create Metal device");
        assert_eq!(device.allocation_count(), 0);
        assert_eq!(
            device
                .timestamp_resources
                .counter_sampling_at_stage_boundary,
            adapter
                .device
                .supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)
        );
        assert_eq!(
            device
                .timestamp_resources
                .counter_sampling_at_command_boundary,
            adapter
                .device
                .supportsCounterSampling(MTLCounterSamplingPoint::AtDrawBoundary)
                && adapter
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary)
                && adapter
                    .device
                    .supportsCounterSampling(MTLCounterSamplingPoint::AtBlitBoundary)
        );
        assert!(Arc::ptr_eq(
            &device.timestamp_resources,
            &device.queue().timestamp_resources
        ));
        assert!(device.timestamp_resources.mock_blit.get().is_none());
    }
}
