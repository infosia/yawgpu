use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use yawgpu_hal::{
    HalBackend, HalBufferBindingKind, HalComputePipeline, HalDescriptorBinding,
    HalDescriptorBindingKind, HalDevice, HalMslBufferSizeBinding, HalShaderSource,
    HalStorageTextureAccess, HalSubgroupMatrixComponentType, HalSubgroupMatrixConfig,
    HalSubgroupSizeControlCaps,
};

use crate::bind_group_layout::*;
use crate::device::{AdapterSubgroupProperties, FeatureSet};
use crate::format::*;
use crate::frontend;
use crate::limits::*;
use crate::pass::ImmediateWrittenMask;
use crate::pipeline_layout::*;
use crate::shader::*;
use crate::texture_view::*;
#[cfg(feature = "shader-passthrough")]
use crate::ShaderStage;

/// Describes compute pipeline descriptor.
#[derive(Debug, Clone)]
pub struct ComputePipelineDescriptor {
    /// Layout.
    pub layout: ComputePipelineLayout,
    /// Shader module.
    pub shader_module: Arc<ShaderModule>,
    /// Entry point.
    pub entry_point: Option<String>,
    /// Constants.
    pub constants: Vec<PipelineConstant>,
    /// Error.
    pub error: Option<String>,
}

/// Enumerates compute pipeline layout values.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ComputePipelineLayout {
    /// Auto variant.
    Auto,
    /// Explicit variant.
    Explicit(Arc<PipelineLayout>),
}

/// Stores pipeline constant data used by validation and backend submission.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineConstant {
    /// Key.
    pub key: String,
    /// Value.
    pub value: f64,
}

/// Stores compute pipeline data used by validation and backend submission.
#[derive(Debug, Clone)]
pub struct ComputePipeline {
    pub(crate) inner: Arc<ComputePipelineInner>,
}

/// Holds shared state for the compute pipeline handle.
#[derive(Debug)]
pub(crate) struct ComputePipelineInner {
    pub(crate) _layout: ComputePipelineLayout,
    pub(crate) _shader_module: Arc<ShaderModule>,
    pub(crate) entry_name: String,
    pub(crate) _bindings: Vec<frontend::ReflectedResourceBinding>,
    pub(crate) metal_bindings: Vec<MetalBufferBinding>,
    pub(crate) hal: Option<HalComputePipeline>,
    pub(crate) bind_group_layouts: Vec<Arc<BindGroupLayout>>,
    pub(crate) immediate_required_mask: ImmediateWrittenMask,
    /// Shader-required sizes for buffer bindings the layout leaves unspecified.
    pub(crate) required_buffer_sizes: Vec<RequiredBufferSize>,
    /// Invocations per workgroup counted by the linear index, or `None` when
    /// the entry point uses no linear-index builtin.
    pub(crate) linear_index_invocations: Option<u64>,
    pub(crate) is_error: bool,
    /// Recorded descriptor validation or backend creation failure.
    pub(crate) diagnostic: Option<String>,
}

/// Stores a shader-required size that is checked when the pipeline dispatches or
/// draws, because the bind group layout entry has a `minBindingSize` of 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RequiredBufferSize {
    pub(crate) group: u32,
    pub(crate) binding: u32,
    pub(crate) size: u64,
}

/// Returns the bindings whose shader-required size is checked at dispatch or
/// draw, taking the maximum when several stages use one binding. Mirrors Dawn
/// `GetBindGroupMinBufferSizes` and `PipelineBase`: a nonzero layout
/// `minBindingSize` was already checked against the shader at pipeline creation
/// and is skipped.
pub(crate) fn required_buffer_sizes<'a>(
    bindings: impl IntoIterator<Item = &'a frontend::ReflectedResourceBinding>,
    bind_group_layouts: &[Arc<BindGroupLayout>],
) -> Vec<RequiredBufferSize> {
    let mut required = BTreeMap::<(u32, u32), u64>::new();
    for binding in bindings {
        let is_sized_buffer = matches!(
            binding.kind,
            frontend::ReflectedResourceBindingKind::Buffer(_)
        ) && binding.min_binding_size > 0;
        let layout_size_unspecified = usize::try_from(binding.group)
            .ok()
            .and_then(|group| bind_group_layouts.get(group))
            .and_then(|layout| {
                layout
                    .entries()
                    .iter()
                    .find(|entry| entry.binding == binding.binding)
            })
            .is_some_and(|entry| {
                matches!(
                    entry.kind,
                    Some(BindingLayoutKind::Buffer {
                        min_binding_size: 0,
                        ..
                    })
                )
            });
        if is_sized_buffer && layout_size_unspecified {
            let size = required
                .entry((binding.group, binding.binding))
                .or_default();
            *size = (*size).max(binding.min_binding_size);
        }
    }
    required
        .into_iter()
        .map(|((group, binding), size)| RequiredBufferSize {
            group,
            binding,
            size,
        })
        .collect()
}

/// Returns the invocations per workgroup the linear index counts, mirroring
/// Dawn's `wgInvocations`: the workgroup size only for
/// `global_invocation_index`, which numbers invocations; `workgroup_index`
/// numbers workgroups, so it counts 1. `None` means no linear-index builtin.
pub(crate) fn linear_index_invocations(
    linear_indexing: frontend::ReflectedLinearIndexing,
    workgroup_size: [u32; 3],
) -> Option<u64> {
    if linear_indexing.global_invocation_index {
        Some(
            workgroup_size
                .iter()
                .fold(1_u64, |total, &size| total.saturating_mul(u64::from(size))),
        )
    } else {
        linear_indexing.workgroup_index.then_some(1)
    }
}

/// Stores resolved compute workgroup data used by validation and backend submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedComputeWorkgroup {
    pub(crate) size: [u32; 3],
    pub(crate) storage_size: u64,
    /// Validated WGSL `@subgroup_size` (Block 108), passed to the HAL as the
    /// pipeline's required subgroup size. `None` when the entry point does not
    /// declare the attribute.
    pub(crate) subgroup_size: Option<u32>,
    /// Whether the entry point uses subgroup matrices and requires full subgroups.
    pub(crate) require_full_subgroups: bool,
}

/// Stores binding metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MetalBufferBinding {
    /// Layout-derived plane1 and params binding numbers for Vulkan.
    pub(crate) vulkan_external_bindings: Option<(u32, u32)>,
    pub(crate) group: u32,
    pub(crate) binding: u32,
    /// Per-kind Metal slot used for compute pipelines. For render pipelines,
    /// this mirrors the first visible stage; encoding uses per-stage slots.
    /// Buffer-space for `Buffer`; texture-space base for
    /// `Texture`/`StorageTexture`/`ExternalTexture`; sampler-space for `Sampler`.
    pub(crate) metal_index: u32,
    /// For `ExternalTexture` only: the buffer-space slot reserved for the
    /// external-texture params buffer.  `None` for all other binding kinds.
    pub(crate) ext_params_buffer_slot: Option<u32>,
    /// For render-pipeline `ExternalTexture` only: the vertex-stage
    /// buffer-space slot reserved for the external-texture params buffer.
    pub(crate) ext_params_vertex_buffer_slot: Option<u32>,
    /// For render-pipeline `ExternalTexture` only: the fragment-stage
    /// buffer-space slot reserved for the external-texture params buffer.
    pub(crate) ext_params_fragment_buffer_slot: Option<u32>,
    /// For render pipelines: per-kind slot in the vertex stage's index space.
    /// `None` when the binding is not visible to the vertex stage.
    pub(crate) vertex_metal_index: Option<u32>,
    /// For render pipelines: per-kind slot in the fragment stage's index space.
    /// `None` when the binding is not visible to the fragment stage.
    pub(crate) fragment_metal_index: Option<u32>,
    pub(crate) kind: MetalBindingKind,
}

/// Stores the shader resource kind for a resolved Metal binding slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetalBindingKind {
    /// Buffer binding.
    Buffer(BufferBindingType),
    /// Sampled texture binding.
    Texture,
    /// Storage texture binding.
    StorageTexture { access: StorageTextureAccess },
    /// Sampler binding.
    Sampler,
    /// External texture binding.
    ExternalTexture,
}

/// Computes Vulkan expansion bindings from the complete layout, independent of entry order.
pub(crate) fn vulkan_external_texture_expansion(
    entries: &[crate::bind_group_layout::BindGroupLayoutEntry],
) -> Result<BTreeMap<u32, (u32, u32)>, String> {
    let mut external = entries
        .iter()
        .filter(|entry| matches!(entry.kind, Some(BindingLayoutKind::ExternalTexture)))
        .map(|entry| entry.binding)
        .collect::<Vec<_>>();
    external.sort_unstable();
    let mut result = BTreeMap::new();
    let mut next = u64::from(entries.iter().map(|entry| entry.binding).max().unwrap_or(0)) + 1;
    for binding in external {
        let plane1 = u32::try_from(next)
            .map_err(|_| "external texture expansion binding overflow".to_owned())?;
        let params = u32::try_from(next + 1)
            .map_err(|_| "external texture expansion binding overflow".to_owned())?;
        result.insert(binding, (plane1, params));
        next += 2;
    }
    Ok(result)
}

/// Builds the group-aware Tint request using the layout-derived Vulkan numbers.
pub(crate) fn vulkan_external_texture_remaps(
    bindings: &[MetalBufferBinding],
) -> Result<Vec<yawgpu_tint::ExternalTextureRemap>, String> {
    bindings
        .iter()
        .filter(|binding| matches!(binding.kind, MetalBindingKind::ExternalTexture))
        .map(|binding| {
            let (plane1_slot, params_slot) = binding
                .vulkan_external_bindings
                .ok_or_else(|| "external texture expansion bindings are missing".to_owned())?;
            Ok(yawgpu_tint::ExternalTextureRemap {
                group: binding.group,
                binding: binding.binding,
                dst_group: binding.group,
                plane0_slot: binding.binding,
                plane1_slot,
                params_slot,
            })
        })
        .collect()
}

impl ComputePipeline {
    /// Creates a new instance.
    pub(crate) fn new(
        descriptor: ComputePipelineDescriptor,
        is_error: bool,
        resolved: Option<Result<ResolvedPipelineParts, String>>,
        hal_device: Option<&HalDevice>,
    ) -> (Self, Option<String>) {
        let (entry_name, bindings, workgroup, bind_group_layouts, immediate_required_mask) =
            resolved.and_then(Result::ok).unwrap_or_else(|| {
                (
                    descriptor.entry_point.clone().unwrap_or_default(),
                    Vec::new(),
                    None,
                    Vec::new(),
                    0,
                )
            });
        let metal_bindings = metal_buffer_binding_map(&bind_group_layouts, false);
        let required_buffer_sizes = required_buffer_sizes(&bindings, &bind_group_layouts);
        let linear_index_invocations = descriptor
            .shader_module
            .reflected()
            .zip(workgroup)
            .and_then(|(module, workgroup)| {
                linear_index_invocations(
                    module.compute_linear_indexing(&entry_name),
                    workgroup.size,
                )
            });
        // Effective user-immediate budget for HAL codegen. Same shared
        // resolver the validation path wraps
        // (`resolve_compute_pipeline_immediate_size`); the auto arm's
        // `maxImmediateSize` bound is not re-checked here because HAL
        // creation only runs for pipelines that already passed validation,
        // and any reflection failure resolves to 0 on that same
        // already-error path.
        let user_immediate_size = compute_pipeline_layout_immediate_size(
            &descriptor.layout,
            descriptor.shader_module.reflected(),
            &entry_name,
        )
        .unwrap_or(0);
        let (hal, backend_error) = if is_error {
            (None, None)
        } else {
            create_hal_compute_pipeline(
                hal_device,
                &descriptor.shader_module,
                &entry_name,
                &descriptor.constants,
                workgroup,
                &metal_bindings,
                user_immediate_size,
            )
        };
        let is_error = is_error || backend_error.is_some();
        (
            Self {
                inner: Arc::new(ComputePipelineInner {
                    _layout: descriptor.layout,
                    _shader_module: descriptor.shader_module,
                    entry_name,
                    _bindings: bindings,
                    metal_bindings,
                    hal,
                    bind_group_layouts,
                    immediate_required_mask,
                    required_buffer_sizes,
                    linear_index_invocations,
                    diagnostic: descriptor.error.or_else(|| backend_error.clone()),
                    is_error,
                }),
            },
            backend_error,
        )
    }

    /// Returns true when this object is error.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.inner.is_error
    }

    /// Returns the recorded pipeline creation error, if any.
    #[must_use]
    pub fn diagnostic(&self) -> Option<&str> {
        self.inner.diagnostic.as_deref()
    }

    /// Returns the entry name.
    #[must_use]
    pub fn entry_name(&self) -> &str {
        &self.inner.entry_name
    }

    /// Returns the bind group layouts.
    #[must_use]
    pub fn bind_group_layouts(&self) -> &[Arc<BindGroupLayout>] {
        &self.inner.bind_group_layouts
    }

    /// Returns the required user-immediate 4-byte words for dispatch validation.
    pub(crate) fn immediate_required_mask(&self) -> ImmediateWrittenMask {
        self.inner.immediate_required_mask
    }

    /// Returns the shader-required buffer sizes checked at dispatch.
    pub(crate) fn required_buffer_sizes(&self) -> &[RequiredBufferSize] {
        &self.inner.required_buffer_sizes
    }

    /// Returns the invocations per workgroup counted by the linear index.
    pub(crate) fn linear_index_invocations(&self) -> Option<u64> {
        self.inner.linear_index_invocations
    }

    /// Returns the HAL.
    pub(crate) fn hal(&self) -> Option<HalComputePipeline> {
        self.inner.hal.clone()
    }

    /// Returns the metal bindings.
    pub(crate) fn metal_bindings(&self) -> &[MetalBufferBinding] {
        &self.inner.metal_bindings
    }
}

/// Alias for resolved pipeline parts.
pub(crate) type ResolvedPipelineParts = (
    String,
    Vec<frontend::ReflectedResourceBinding>,
    Option<ResolvedComputeWorkgroup>,
    Vec<Arc<BindGroupLayout>>,
    ImmediateWrittenMask,
);

pub(crate) fn resolve_compute_pipeline_descriptor_for_source(
    descriptor: &ComputePipelineDescriptor,
    limits: Limits,
    features: &FeatureSet,
    subgroups: &AdapterSubgroupProperties,
    pipeline_id: u64,
) -> Result<ResolvedPipelineParts, String> {
    #[cfg(feature = "shader-passthrough")]
    if descriptor.shader_module.spirv_passthrough().is_some() {
        return resolve_spirv_passthrough_compute_pipeline_descriptor(descriptor);
    }
    #[cfg(feature = "shader-passthrough")]
    if let Some((_source, entries)) = descriptor.shader_module.msl_passthrough() {
        return resolve_msl_passthrough_compute_pipeline_descriptor(descriptor, entries, limits);
    }
    resolve_compute_pipeline_descriptor(descriptor, limits, features, subgroups, pipeline_id)
}

/// Creates HAL compute pipeline and reports validation errors through the owning device.
///
/// `user_immediate_size` is the owning pipeline layout's reserved
/// user-immediate byte budget (Block 94, `layout.immediate_size`, 0..=64).
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_hal_compute_pipeline(
    hal_device: Option<&HalDevice>,
    shader_module: &ShaderModule,
    entry_name: &str,
    constants: &[PipelineConstant],
    workgroup: Option<ResolvedComputeWorkgroup>,
    metal_bindings: &[MetalBufferBinding],
    user_immediate_size: u32,
) -> (Option<HalComputePipeline>, Option<String>) {
    let Some(hal_device) = hal_device else {
        return (None, None);
    };
    if matches!(hal_device.backend(), HalBackend::Noop) {
        return (Some(HalComputePipeline::Noop), None);
    }
    // Validate Metal slot ranges up front so the Metal compiler never sees an
    // out-of-range slot (Metal rejects these at compile-time with a cryptic
    // message that is hard to trace back to the binding layout).
    if matches!(hal_device.backend(), HalBackend::Metal) {
        if let Err(message) = validate_metal_slot_ranges(metal_bindings) {
            return (None, Some(message));
        }
    }
    let Some(workgroup) = workgroup else {
        return (
            None,
            Some("compute pipeline workgroup size reflection failed".to_owned()),
        );
    };
    let (shader, entry_point, descriptor_bindings) = match select_compute_shader_source(
        hal_device.backend(),
        shader_module,
        entry_name,
        constants,
        metal_bindings,
        hal_device.vulkan_memory_model(),
        user_immediate_size,
        hal_device.vulkan_storage_input_output16(),
        hal_device.shader_workarounds(),
    ) {
        Ok(selection) => selection,
        Err(message) => return (None, Some(message)),
    };
    match hal_device.create_compute_pipeline(
        shader,
        &entry_point,
        (workgroup.size[0], workgroup.size[1], workgroup.size[2]),
        &descriptor_bindings,
        user_immediate_size,
        workgroup.subgroup_size,
        workgroup.require_full_subgroups,
    ) {
        Ok(pipeline) => (Some(pipeline), None),
        Err(error) => (None, Some(error.to_string())),
    }
}

/// Selects the HAL shader source for a compute pipeline.
///
/// `user_immediate_size` is the owning pipeline layout's reserved
/// user-immediate byte budget (Block 94, `layout.immediate_size`, 0..=64).
/// Metal appends internal non-constant-zero and buffer-size data after this region.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_compute_shader_source(
    backend: HalBackend,
    shader_module: &ShaderModule,
    entry_name: &str,
    constants: &[PipelineConstant],
    metal_bindings: &[MetalBufferBinding],
    vulkan_memory_model: bool,
    user_immediate_size: u32,
    use_storage_input_output_16: bool,
    workarounds: yawgpu_hal::HalShaderWorkarounds,
) -> Result<(HalShaderSource, String, Vec<HalDescriptorBinding>), String> {
    #[cfg(feature = "shader-passthrough")]
    shader_module.validate_passthrough_backend(backend)?;
    let pipeline_constants = pipeline_constant_map(constants);
    match backend {
        HalBackend::Metal => {
            #[cfg(feature = "shader-passthrough")]
            if shader_module.spirv_passthrough().is_some() {
                return Err("SPIR-V passthrough shader requires the Vulkan backend".to_owned());
            }
            #[cfg(feature = "shader-passthrough")]
            if let Some((source, _entries)) = shader_module.msl_passthrough() {
                if !constants.is_empty() {
                    return Err(
                        "pipeline-overridable constants are not supported with shader passthrough"
                            .to_owned(),
                    );
                }
                return Ok((
                    HalShaderSource::Msl(source.to_owned()),
                    entry_name.to_owned(),
                    Vec::new(),
                ));
            }
            let module = shader_module
                .reflected()
                .ok_or_else(|| "compute pipeline requires a reflected shader module".to_owned())?;
            let msl_binding_map = frontend::MslBindingMap {
                resources: msl_resource_bindings(metal_bindings),
            };
            let generated = module.generate_msl(
                entry_name,
                &msl_binding_map,
                &pipeline_constants,
                user_immediate_size,
                workarounds,
            )?;
            let immediates = generated.hal_immediates(user_immediate_size);
            Ok((
                HalShaderSource::MslWithBufferSizes {
                    has_invariant_attribute: generated.has_invariant_attribute,
                    source: generated.source,
                    buffer_size_bindings: hal_msl_buffer_size_bindings(
                        &generated.buffer_size_bindings,
                    ),
                    workgroup_memory_sizes: generated.workgroup_memory_sizes,
                    immediates,
                },
                generated.entry_point,
                Vec::new(),
            ))
        }
        HalBackend::Vulkan => {
            #[cfg(feature = "shader-passthrough")]
            if let Some(words) = shader_module.spirv_passthrough() {
                if !constants.is_empty() {
                    return Err(
                        "pipeline-overridable constants are not supported with shader passthrough"
                            .to_owned(),
                    );
                }
                return Ok((
                    HalShaderSource::SpirV(words.to_vec()),
                    entry_name.to_owned(),
                    hal_descriptor_bindings(metal_bindings),
                ));
            }
            #[cfg(feature = "shader-passthrough")]
            if shader_module.msl_passthrough().is_some() {
                return Err("MSL passthrough shader requires the Metal backend".to_owned());
            }
            let external_texture = vulkan_external_texture_remaps(metal_bindings)?;
            let module = shader_module
                .reflected()
                .ok_or_else(|| "compute pipeline requires a reflected shader module".to_owned())?;
            let spirv = module.generate_spirv(
                entry_name,
                frontend::ShaderStage::Compute,
                &pipeline_constants,
                vulkan_memory_model,
                0,
                &[],
                None,
                false,
                user_immediate_size,
                use_storage_input_output_16,
                false,
                workarounds,
                &external_texture,
            )?;
            Ok((
                HalShaderSource::SpirV(spirv),
                entry_name.to_owned(),
                hal_vulkan_descriptor_bindings(metal_bindings),
            ))
        }
        #[cfg(feature = "gles")]
        HalBackend::Gles => {
            let module = shader_module
                .reflected()
                .ok_or_else(|| "compute pipeline requires a reflected shader module".to_owned())?;
            let generated = module.generate_glsl(
                entry_name,
                frontend::ShaderStage::Compute,
                &pipeline_constants,
            )?;
            Ok((
                HalShaderSource::Glsl {
                    source: generated.source,
                    stage: yawgpu_hal::HalShaderStage::Compute,
                    combined_samplers: generated.combined_samplers,
                    texture_metadata_slots: generated.texture_metadata_slots,
                    binding_remaps: generated.binding_remaps,
                    texture_metadata_ubo_binding: generated.texture_metadata_ubo_binding,
                },
                generated.entry_point,
                hal_descriptor_bindings(metal_bindings),
            ))
        }
        HalBackend::Noop => Err("Noop backend does not create HAL shader sources".to_owned()),
        _ => Err("unsupported backend does not create HAL shader sources".to_owned()),
    }
}

/// Returns frontend pipeline constants keyed the same way as WebGPU constant entries.
pub(crate) fn pipeline_constant_map(constants: &[PipelineConstant]) -> frontend::PipelineConstants {
    frontend::PipelineConstants::from_iter(
        constants
            .iter()
            .map(|constant| (constant.key.clone(), constant.value)),
    )
}

/// Returns HAL MSL buffer-size bindings.
pub(crate) fn hal_msl_buffer_size_bindings(
    bindings: &[frontend::MslBufferSizeBinding],
) -> Vec<HalMslBufferSizeBinding> {
    bindings
        .iter()
        .map(|binding| HalMslBufferSizeBinding::new(binding.group, binding.binding))
        .collect()
}

/// Returns HAL descriptor bindings.
pub(crate) fn hal_descriptor_bindings(
    bindings: &[MetalBufferBinding],
) -> Vec<HalDescriptorBinding> {
    bindings
        .iter()
        .map(|binding| HalDescriptorBinding {
            group: binding.group,
            binding: binding.binding,
            kind: match binding.kind {
                MetalBindingKind::Buffer(BufferBindingType::Uniform) => {
                    HalDescriptorBindingKind::Buffer(HalBufferBindingKind::Uniform)
                }
                MetalBindingKind::Buffer(
                    BufferBindingType::Storage | BufferBindingType::ReadOnlyStorage,
                ) => HalDescriptorBindingKind::Buffer(HalBufferBindingKind::Storage),
                MetalBindingKind::Texture => HalDescriptorBindingKind::Texture,
                MetalBindingKind::StorageTexture { access } => {
                    HalDescriptorBindingKind::StorageTexture {
                        access: hal_storage_texture_access(access),
                    }
                }
                MetalBindingKind::Sampler => HalDescriptorBindingKind::Sampler,
                MetalBindingKind::ExternalTexture => HalDescriptorBindingKind::Texture,
            },
        })
        .collect()
}

/// Returns the Vulkan descriptor list including external-texture expansion.
pub(crate) fn hal_vulkan_descriptor_bindings(
    bindings: &[MetalBufferBinding],
) -> Vec<HalDescriptorBinding> {
    let mut descriptors = hal_descriptor_bindings(bindings);
    for binding in bindings {
        if let Some((plane1, params)) = binding.vulkan_external_bindings {
            descriptors.extend([
                HalDescriptorBinding {
                    group: binding.group,
                    binding: plane1,
                    kind: HalDescriptorBindingKind::Texture,
                },
                HalDescriptorBinding {
                    group: binding.group,
                    binding: params,
                    kind: HalDescriptorBindingKind::Buffer(HalBufferBindingKind::Uniform),
                },
            ]);
        }
    }
    descriptors
}

/// Converts a storage texture access mode into the corresponding HAL value.
pub(crate) fn hal_storage_texture_access(access: StorageTextureAccess) -> HalStorageTextureAccess {
    match access {
        StorageTextureAccess::ReadOnly => HalStorageTextureAccess::ReadOnly,
        StorageTextureAccess::WriteOnly => HalStorageTextureAccess::WriteOnly,
        StorageTextureAccess::ReadWrite => HalStorageTextureAccess::ReadWrite,
    }
}

/// Returns MSL resource bindings.
pub(crate) fn msl_resource_bindings(
    bindings: &[MetalBufferBinding],
) -> Vec<frontend::MslResourceBinding> {
    bindings
        .iter()
        .map(|binding| frontend::MslResourceBinding {
            group: binding.group,
            binding: binding.binding,
            metal_index: binding.metal_index,
            ext_params_buffer_slot: binding.ext_params_buffer_slot,
            kind: match binding.kind {
                MetalBindingKind::Buffer(_) => frontend::MslResourceBindingKind::Buffer,
                MetalBindingKind::Texture | MetalBindingKind::StorageTexture { .. } => {
                    frontend::MslResourceBindingKind::Texture
                }
                MetalBindingKind::Sampler => frontend::MslResourceBindingKind::Sampler,
                MetalBindingKind::ExternalTexture => {
                    frontend::MslResourceBindingKind::ExternalTexture
                }
            },
        })
        .collect()
}

/// Returns metal buffer binding map.
///
/// For compute pipelines all entries are included in one map with per-kind
/// counters (buffer-space / texture-space / sampler-space are independent).
/// The flat `metal_index` field holds the compute slot.
///
/// For render pipelines entries visible to neither vertex nor fragment are
/// omitted. The `visibility` of each layout entry is used to build per-stage
/// per-kind counters. Each of `vertex_metal_index` and `fragment_metal_index`
/// holds that stage's slot if the entry is visible to it, including single-stage
/// entries, and is `None` otherwise. The flat `metal_index` field holds the first
/// visible render-stage slot (vertex, then fragment).
pub(crate) fn metal_buffer_binding_map(
    layouts: &[Arc<BindGroupLayout>],
    is_render: bool,
) -> Vec<MetalBufferBinding> {
    // Collect raw entries sorted by (group, binding).
    let mut raw: Vec<(u32, u32, u64, MetalBindingKind)> = Vec::new();
    for (group_index, layout) in layouts.iter().enumerate() {
        let Ok(group) = u32::try_from(group_index) else {
            break;
        };
        for entry in layout.entries() {
            let kind = match entry.kind {
                Some(BindingLayoutKind::Buffer { ty, .. }) => MetalBindingKind::Buffer(ty),
                Some(BindingLayoutKind::Texture { .. }) => MetalBindingKind::Texture,
                Some(BindingLayoutKind::StorageTexture { access, .. }) => {
                    MetalBindingKind::StorageTexture { access }
                }
                Some(BindingLayoutKind::Sampler { .. }) => MetalBindingKind::Sampler,
                Some(BindingLayoutKind::ExternalTexture) => MetalBindingKind::ExternalTexture,
                _ => continue,
            };
            raw.push((group, entry.binding, entry.visibility, kind));
        }
    }
    raw.sort_by_key(|&(group, binding, _, _)| (group, binding));

    let mut bindings = Vec::with_capacity(raw.len());

    if is_render {
        // Per-stage per-kind counters.
        let mut vtx_buf = 0u32;
        let mut vtx_tex = 0u32;
        let mut vtx_smp = 0u32;
        let mut frag_buf = 0u32;
        let mut frag_tex = 0u32;
        let mut frag_smp = 0u32;

        for (group, binding, visibility, kind) in raw {
            let in_vtx = visibility & SHADER_STAGE_VERTEX != 0;
            let in_frag = visibility & SHADER_STAGE_FRAGMENT != 0;

            if !in_vtx && !in_frag {
                continue;
            }

            // Assign per-stage slots and advance counters.
            let (
                vertex_metal_index,
                fragment_metal_index,
                ext_params_buffer_slot,
                ext_params_vertex_buffer_slot,
                ext_params_fragment_buffer_slot,
            ) = match kind {
                MetalBindingKind::Buffer(_) => {
                    let vi = if in_vtx {
                        let s = vtx_buf;
                        vtx_buf = vtx_buf.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    let fi = if in_frag {
                        let s = frag_buf;
                        frag_buf = frag_buf.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    (vi, fi, None, None, None)
                }
                MetalBindingKind::Texture | MetalBindingKind::StorageTexture { .. } => {
                    let vi = if in_vtx {
                        let s = vtx_tex;
                        vtx_tex = vtx_tex.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    let fi = if in_frag {
                        let s = frag_tex;
                        frag_tex = frag_tex.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    (vi, fi, None, None, None)
                }
                MetalBindingKind::Sampler => {
                    let vi = if in_vtx {
                        let s = vtx_smp;
                        vtx_smp = vtx_smp.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    let fi = if in_frag {
                        let s = frag_smp;
                        frag_smp = frag_smp.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    (vi, fi, None, None, None)
                }
                MetalBindingKind::ExternalTexture => {
                    // 2 plane textures + 1 params buffer per stage.
                    let vi_tex = if in_vtx {
                        let s = vtx_tex;
                        vtx_tex = vtx_tex.saturating_add(2);
                        Some(s)
                    } else {
                        None
                    };
                    let fi_tex = if in_frag {
                        let s = frag_tex;
                        frag_tex = frag_tex.saturating_add(2);
                        Some(s)
                    } else {
                        None
                    };
                    let vi_buf = if in_vtx {
                        let s = vtx_buf;
                        vtx_buf = vtx_buf.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    let fi_buf = if in_frag {
                        let s = frag_buf;
                        frag_buf = frag_buf.saturating_add(1);
                        Some(s)
                    } else {
                        None
                    };
                    // The flat slots mirror the first visible stage.
                    (vi_tex, fi_tex, vi_buf.or(fi_buf), vi_buf, fi_buf)
                }
            };

            // Flat `metal_index`: use vertex index when available, then fragment.
            let Some(metal_index) = vertex_metal_index.or(fragment_metal_index) else {
                continue;
            };

            bindings.push(MetalBufferBinding {
                vulkan_external_bindings: None,
                group,
                binding,
                metal_index,
                ext_params_buffer_slot,
                ext_params_vertex_buffer_slot,
                ext_params_fragment_buffer_slot,
                vertex_metal_index,
                fragment_metal_index,
                kind,
            });
        }
    } else {
        // Compute pipelines use one flat map with per-kind counters.
        let mut buf_idx = 0u32;
        let mut tex_idx = 0u32;
        let mut smp_idx = 0u32;

        for (group, binding, _, kind) in raw {
            let (metal_index, ext_params_buffer_slot) = match kind {
                MetalBindingKind::Buffer(_) => {
                    let s = buf_idx;
                    buf_idx = buf_idx.saturating_add(1);
                    (s, None)
                }
                MetalBindingKind::Texture | MetalBindingKind::StorageTexture { .. } => {
                    let s = tex_idx;
                    tex_idx = tex_idx.saturating_add(1);
                    (s, None)
                }
                MetalBindingKind::Sampler => {
                    let s = smp_idx;
                    smp_idx = smp_idx.saturating_add(1);
                    (s, None)
                }
                MetalBindingKind::ExternalTexture => {
                    // 2 consecutive texture slots + 1 buffer slot.
                    let tex_base = tex_idx;
                    tex_idx = tex_idx.saturating_add(2);
                    let buf_slot = buf_idx;
                    buf_idx = buf_idx.saturating_add(1);
                    (tex_base, Some(buf_slot))
                }
            };
            bindings.push(MetalBufferBinding {
                vulkan_external_bindings: None,
                group,
                binding,
                metal_index,
                ext_params_buffer_slot,
                ext_params_vertex_buffer_slot: None,
                ext_params_fragment_buffer_slot: None,
                vertex_metal_index: None,
                fragment_metal_index: None,
                kind,
            });
        }
    }

    for (group, layout) in layouts.iter().enumerate() {
        // Validated layouts fit within WebGPU's binding-number limits. If an
        // invalid layout overflows, Vulkan codegen reports the missing expansion.
        let expansion = vulkan_external_texture_expansion(layout.entries()).unwrap_or_default();
        for binding in &mut bindings {
            if usize::try_from(binding.group).ok() == Some(group) {
                binding.vulkan_external_bindings = expansion.get(&binding.binding).copied();
            }
        }
    }
    bindings
}

/// Returns the number of buffer-space slots consumed by the vertex stage of
/// a render pipeline binding map.  Used to place vertex-buffer slots
/// immediately after the bind-group buffer slots in the same `[[buffer(N)]]`
/// index space.
pub(crate) fn vertex_stage_buffer_count(metal_bindings: &[MetalBufferBinding]) -> usize {
    // Count distinct buffer-space slots used by the vertex stage.
    // For ExternalTexture the params buffer occupies the buffer space too.
    let max_slot = metal_bindings
        .iter()
        .filter_map(|b| {
            b.vertex_metal_index.and_then(|_| {
                // The vertex buffer-space slot is:
                //   - `vertex_metal_index` for Buffer bindings
                //   - `ext_params_vertex_buffer_slot` for ExternalTexture
                //     (vertex_metal_index is texture-space here)
                match b.kind {
                    MetalBindingKind::Buffer(_) => b.vertex_metal_index.map(|s| s + 1),
                    MetalBindingKind::ExternalTexture => {
                        b.ext_params_vertex_buffer_slot.map(|s| s + 1)
                    }
                    _ => None,
                }
            })
        })
        .max()
        .unwrap_or(0);
    usize::try_from(max_slot).unwrap_or(0)
}

/// Validates Metal slot assignments for a binding map and returns an error
/// if any slot index exceeds the hardware limit.
///
/// Metal limits: `[[buffer(N)]]` slots 0–30, `[[texture(N)]]` and
/// `[[sampler(N)]]` slots 0–15.
pub(crate) fn validate_metal_slot_ranges(
    metal_bindings: &[MetalBufferBinding],
) -> Result<(), String> {
    const MAX_BUFFER_SLOT: u32 = 30;
    // Metal's texture argument table has at least 31 entries (indices 0-30)
    // on every WebGPU-capable device; only the sampler table is capped at 16
    // entries (indices 0-15). Review fix: an earlier draft wrongly applied the
    // sampler cap to textures, rejecting valid max-bindings pipelines (F-077).
    const MAX_TEXTURE_SLOT: u32 = 30;
    const MAX_SAMPLER_SLOT: u32 = 15;

    for binding in metal_bindings {
        // Check flat + per-stage indices for each kind.
        let check_buf = |slot: u32| -> Result<(), String> {
            if slot > MAX_BUFFER_SLOT {
                Err(format!(
                    "Metal buffer slot {slot} exceeds the maximum allowed slot ({MAX_BUFFER_SLOT})"
                ))
            } else {
                Ok(())
            }
        };
        let check_tex = |slot: u32| -> Result<(), String> {
            if slot > MAX_TEXTURE_SLOT {
                Err(format!(
                    "Metal texture slot {slot} exceeds the maximum allowed slot ({MAX_TEXTURE_SLOT})"
                ))
            } else {
                Ok(())
            }
        };
        let check_smp = |slot: u32| -> Result<(), String> {
            if slot > MAX_SAMPLER_SLOT {
                Err(format!(
                    "Metal sampler slot {slot} exceeds the maximum allowed slot ({MAX_SAMPLER_SLOT})"
                ))
            } else {
                Ok(())
            }
        };

        match binding.kind {
            MetalBindingKind::Buffer(_) => {
                check_buf(binding.metal_index)?;
                if let Some(s) = binding.vertex_metal_index {
                    check_buf(s)?;
                }
                if let Some(s) = binding.fragment_metal_index {
                    check_buf(s)?;
                }
            }
            MetalBindingKind::Texture | MetalBindingKind::StorageTexture { .. } => {
                check_tex(binding.metal_index)?;
                if let Some(s) = binding.vertex_metal_index {
                    check_tex(s)?;
                }
                if let Some(s) = binding.fragment_metal_index {
                    check_tex(s)?;
                }
            }
            MetalBindingKind::Sampler => {
                check_smp(binding.metal_index)?;
                if let Some(s) = binding.vertex_metal_index {
                    check_smp(s)?;
                }
                if let Some(s) = binding.fragment_metal_index {
                    check_smp(s)?;
                }
            }
            MetalBindingKind::ExternalTexture => {
                // Planes are in texture-space; check base + 1 for all stages.
                let bases = [binding.metal_index]
                    .into_iter()
                    .chain(binding.vertex_metal_index)
                    .chain(binding.fragment_metal_index);
                for base in bases {
                    check_tex(base.saturating_add(1))?;
                }
                // Params buffer is in buffer-space.
                if let Some(s) = binding.ext_params_buffer_slot {
                    check_buf(s)?;
                }
                if let Some(s) = binding.ext_params_vertex_buffer_slot {
                    check_buf(s)?;
                }
                if let Some(s) = binding.ext_params_fragment_buffer_slot {
                    check_buf(s)?;
                }
            }
        }
    }
    Ok(())
}

/// Records resolve into the command stream.
pub(crate) fn resolve_compute_pipeline_descriptor(
    descriptor: &ComputePipelineDescriptor,
    limits: Limits,
    features: &FeatureSet,
    subgroups: &AdapterSubgroupProperties,
    pipeline_id: u64,
) -> Result<ResolvedPipelineParts, String> {
    if descriptor.shader_module.is_error() {
        return Err("compute pipeline shader module must not be an error module".to_owned());
    }
    let Some(module) = descriptor.shader_module.reflected() else {
        return Err("compute pipeline requires a reflected shader module".to_owned());
    };
    let entry_name = resolve_compute_entry(module, descriptor.entry_point.as_deref())?;
    let constants = resolve_pipeline_constants(module, &entry_name, &descriptor.constants)?;
    let workgroup = resolve_compute_workgroup(module, &entry_name, &constants, limits, subgroups)?;
    let bindings = module.resource_bindings_for_entry(&entry_name)?;
    validate_compute_pipeline_layout(&descriptor.layout, &bindings)?;
    let immediate_size_budget =
        resolve_compute_pipeline_immediate_size(&descriptor.layout, module, &entry_name, limits)?;
    validate_stage_immediate_size(module, &entry_name, immediate_size_budget)?;
    let immediate_required_mask = stage_immediate_required_mask(module, &entry_name)?;
    let bind_group_layouts = effective_compute_bind_group_layouts(
        &descriptor.layout,
        &bindings,
        limits,
        features,
        pipeline_id,
    )?;
    Ok((
        entry_name,
        bindings,
        Some(workgroup),
        bind_group_layouts,
        immediate_required_mask,
    ))
}

/// Records resolve into the command stream for raw MSL passthrough compute.
#[cfg(feature = "shader-passthrough")]
pub(crate) fn resolve_msl_passthrough_compute_pipeline_descriptor(
    descriptor: &ComputePipelineDescriptor,
    entries: &[MslEntryPoint],
    limits: Limits,
) -> Result<ResolvedPipelineParts, String> {
    let (layout, entry_name) = passthrough_compute_common(
        descriptor,
        "MSL passthrough compute entry point not found or missing workgroup size",
    )?;
    let Some(entry) = entries
        .iter()
        .find(|entry| entry.name == entry_name && entry.stage == ShaderStage::Compute)
    else {
        return Err(
            "MSL passthrough compute entry point not found or missing workgroup size".to_owned(),
        );
    };
    if entry.workgroup_size.contains(&0) {
        return Err(
            "MSL passthrough compute entry point not found or missing workgroup size".to_owned(),
        );
    }
    validate_passthrough_layout(layout, false)?;
    validate_compute_workgroup_size(entry.workgroup_size, limits)?;
    Ok((
        entry_name.to_owned(),
        Vec::new(),
        Some(ResolvedComputeWorkgroup {
            size: entry.workgroup_size,
            storage_size: 0,
            subgroup_size: None,
            require_full_subgroups: false,
        }),
        layout.bind_group_layouts().to_vec(),
        0,
    ))
}

/// Records resolve into the command stream for raw SPIR-V passthrough compute.
#[cfg(feature = "shader-passthrough")]
pub(crate) fn resolve_spirv_passthrough_compute_pipeline_descriptor(
    descriptor: &ComputePipelineDescriptor,
) -> Result<ResolvedPipelineParts, String> {
    let (layout, entry_name) = passthrough_compute_common(
        descriptor,
        "SPIR-V passthrough compute entry point is required",
    )?;
    validate_passthrough_layout(layout, true)?;
    Ok((
        entry_name.to_owned(),
        Vec::new(),
        Some(ResolvedComputeWorkgroup {
            size: [1, 1, 1],
            storage_size: 0,
            subgroup_size: None,
            require_full_subgroups: false,
        }),
        layout.bind_group_layouts().to_vec(),
        0,
    ))
}

/// Validates layout restrictions for native shader sources.
#[cfg(feature = "shader-passthrough")]
pub(crate) fn validate_passthrough_layout(
    layout: &PipelineLayout,
    spirv: bool,
) -> Result<(), String> {
    if spirv {
        if layout.bind_group_layouts().iter().any(|group| {
            group
                .entries()
                .iter()
                .any(|entry| matches!(entry.kind, Some(BindingLayoutKind::ExternalTexture)))
        }) {
            return Err("SPIR-V passthrough does not support external texture bindings".to_owned());
        }
    } else if layout.immediate_size() != 0 {
        return Err("MSL passthrough does not support immediates".to_owned());
    }
    Ok(())
}

#[cfg(feature = "shader-passthrough")]
fn passthrough_compute_common<'a>(
    descriptor: &'a ComputePipelineDescriptor,
    missing_entry_message: &str,
) -> Result<(&'a Arc<PipelineLayout>, &'a str), String> {
    if descriptor.shader_module.is_error() {
        return Err("compute pipeline shader module must not be an error module".to_owned());
    }
    if !descriptor.constants.is_empty() {
        return Err(
            "pipeline-overridable constants are not supported with shader passthrough".to_owned(),
        );
    }
    let ComputePipelineLayout::Explicit(layout) = &descriptor.layout else {
        return Err("shader passthrough requires an explicit pipeline layout".to_owned());
    };
    if layout.is_error() {
        return Err("compute pipeline layout must not be an error pipeline layout".to_owned());
    }
    let Some(entry_name) = descriptor
        .entry_point
        .as_deref()
        .filter(|name| !name.is_empty())
    else {
        return Err(missing_entry_message.to_owned());
    };
    Ok((layout, entry_name))
}

/// Records resolve into the command stream.
pub(crate) fn resolve_compute_entry(
    module: &frontend::ReflectedModule,
    entry_point: Option<&str>,
) -> Result<String, String> {
    let entries = module.entry_points();
    let compute_entries = entries
        .iter()
        .filter(|entry| entry.stage == frontend::ShaderStage::Compute)
        .collect::<Vec<_>>();

    match entry_point {
        None => match compute_entries.as_slice() {
            [entry] => Ok(entry.name.clone()),
            [] => Err("compute pipeline shader module has no compute entry point".to_owned()),
            _ => Err(
                "compute pipeline entryPoint is required when multiple compute entries exist"
                    .to_owned(),
            ),
        },
        Some(name) => {
            if compute_entries.iter().any(|entry| entry.name == name) {
                Ok(name.to_owned())
            } else {
                Err("compute pipeline entryPoint must name a compute entry point".to_owned())
            }
        }
    }
}

/// Stores resolved override constant data used by validation and backend submission.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedOverrideConstant {
    pub(crate) index: usize,
    pub(crate) key: String,
    pub(crate) value: f64,
}

/// Records resolve into the command stream.
pub(crate) fn resolve_pipeline_constants(
    module: &frontend::ReflectedModule,
    entry_name: &str,
    constants: &[PipelineConstant],
) -> Result<Vec<ResolvedOverrideConstant>, String> {
    let overrides = module.overrides();
    let required_indices = module.entry_point_override_indices(entry_name)?;
    let mut seen_keys = BTreeSet::new();
    let mut resolved = Vec::new();

    for constant in constants {
        if !seen_keys.insert(constant.key.as_str()) {
            return Err("pipeline constant keys must be unique".to_owned());
        }
        let index = resolve_pipeline_constant_key(&overrides, &constant.key)?;
        validate_pipeline_constant_value(&overrides[index], constant.value)?;
        resolved.push(ResolvedOverrideConstant {
            index,
            key: constant.key.clone(),
            value: constant.value,
        });
    }

    for (index, override_) in overrides.iter().enumerate() {
        if required_indices.contains(&index)
            && !override_.has_default
            && !resolved.iter().any(|constant| constant.index == index)
        {
            return Err("pipeline constant is required for override without a default".to_owned());
        }
    }

    Ok(resolved)
}

/// Records resolve into the command stream.
pub(crate) fn resolve_pipeline_constant_key(
    overrides: &[frontend::ReflectedOverride],
    key: &str,
) -> Result<usize, String> {
    if let Ok(id) = key.parse::<u16>() {
        return overrides
            .iter()
            .position(|override_| override_.id == Some(id) && key == id.to_string())
            .ok_or_else(|| "pipeline constant key does not match a shader override".to_owned());
    }

    if overrides
        .iter()
        .any(|override_| override_.id.is_some() && override_.name.as_deref() == Some(key))
    {
        return Err("pipeline constant key must use numeric id for @id overrides".to_owned());
    }

    overrides
        .iter()
        .position(|override_| override_.id.is_none() && override_.name.as_deref() == Some(key))
        .ok_or_else(|| "pipeline constant key does not match a shader override".to_owned())
}

/// Validates pipeline constant value and returns a descriptive error on failure.
pub(crate) fn validate_pipeline_constant_value(
    override_: &frontend::ReflectedOverride,
    value: f64,
) -> Result<(), String> {
    if !value.is_finite() {
        return Err("pipeline constant value must be finite".to_owned());
    }
    if override_.ty.components != 1 {
        return Err("pipeline override constants must be scalar".to_owned());
    }

    match override_.ty.scalar {
        frontend::ReflectedTypeScalarClass::Float => {
            let max = if override_.ty.width == 2 {
                65_504.0
            } else {
                f64::from(f32::MAX)
            };
            if value.abs() > max {
                return Err("pipeline constant value is outside the override type range".to_owned());
            }
        }
        frontend::ReflectedTypeScalarClass::Sint => {
            if value < f64::from(i32::MIN) || value > f64::from(i32::MAX) {
                return Err("pipeline constant value is outside the override type range".to_owned());
            }
        }
        frontend::ReflectedTypeScalarClass::Uint => {
            if value < 0.0 || value > f64::from(u32::MAX) {
                return Err("pipeline constant value is outside the override type range".to_owned());
            }
        }
        frontend::ReflectedTypeScalarClass::Bool => {}
    }
    Ok(())
}

/// Resolves and validates the compute entry point's workgroup (size, storage,
/// and explicit `@subgroup_size`) after pipeline-constant substitution.
///
/// Subgroup validation uses the size range and matrix configurations of the owning adapter.
pub(crate) fn resolve_compute_workgroup(
    module: &frontend::ReflectedModule,
    entry_name: &str,
    constants: &[ResolvedOverrideConstant],
    limits: Limits,
    subgroups: &AdapterSubgroupProperties,
) -> Result<ResolvedComputeWorkgroup, String> {
    let pipeline_constants = resolved_pipeline_constant_map(constants);
    let workgroup = module.resolved_compute_workgroup_size(entry_name, &pipeline_constants)?;
    let size = workgroup.literal_size;

    validate_compute_workgroup_size(size, limits)?;
    if workgroup.workgroup_storage_size > u64::from(limits.max_compute_workgroup_storage_size) {
        return Err("compute workgroup storage size exceeds the device limit".to_owned());
    }
    let subgroup_size =
        validate_explicit_subgroup_size(size, workgroup.subgroup_size, subgroups.size_control)?;
    validate_subgroup_matrix_workgroup(
        size[0],
        workgroup.uses_subgroup_matrix,
        subgroup_size,
        subgroups.size_range,
    )?;
    validate_subgroup_matrix_configuration(&workgroup.subgroup_matrix, &subgroups.matrix_configs)?;

    Ok(ResolvedComputeWorkgroup {
        size,
        storage_size: workgroup.workgroup_storage_size,
        subgroup_size,
        require_full_subgroups: workgroup.uses_subgroup_matrix,
    })
}

fn validate_compute_workgroup_size(size: [u32; 3], limits: Limits) -> Result<(), String> {
    if size.contains(&0) {
        return Err("compute workgroup size must be at least one".to_owned());
    }
    if size[0] > limits.max_compute_workgroup_size_x {
        return Err("compute workgroup x size exceeds the device limit".to_owned());
    }
    if size[1] > limits.max_compute_workgroup_size_y {
        return Err("compute workgroup y size exceeds the device limit".to_owned());
    }
    if size[2] > limits.max_compute_workgroup_size_z {
        return Err("compute workgroup z size exceeds the device limit".to_owned());
    }
    let invocations = size[0]
        .checked_mul(size[1])
        .and_then(|xy| xy.checked_mul(size[2]))
        .ok_or_else(|| "compute workgroup invocation count overflows".to_owned())?;
    if invocations > limits.max_compute_invocations_per_workgroup {
        return Err("compute workgroup invocation count exceeds the device limit".to_owned());
    }
    Ok(())
}

/// Validates matrix workgroups without an explicit subgroup size against the adapter maximum.
pub(crate) fn validate_subgroup_matrix_workgroup(
    x: u32,
    uses_matrix: bool,
    explicit_size: Option<u32>,
    size_range: Option<(u32, u32)>,
) -> Result<(), String> {
    if uses_matrix && explicit_size.is_none() {
        let max = size_range.map_or(0, |(_, max)| max);
        if max == 0 || !x.is_multiple_of(max) {
            return Err(format!("subgroup matrix workgroup_size.x ({x}) must be a multiple of the adapter's maximum subgroup size ({max})"));
        }
    }
    Ok(())
}

fn matrix_component_type(ty: yawgpu_tint::SubgroupMatrixType) -> HalSubgroupMatrixComponentType {
    use yawgpu_tint::SubgroupMatrixType as Tint;
    match ty {
        Tint::F32 => HalSubgroupMatrixComponentType::F32,
        Tint::F16 => HalSubgroupMatrixComponentType::F16,
        Tint::I32 => HalSubgroupMatrixComponentType::I32,
        Tint::U32 => HalSubgroupMatrixComponentType::U32,
        Tint::I8 => HalSubgroupMatrixComponentType::I8,
        Tint::U8 => HalSubgroupMatrixComponentType::U8,
    }
}

/// Matches each matrix type and each complete multiply against an adapter configuration.
pub(crate) fn validate_subgroup_matrix_configuration(
    usage: &yawgpu_tint::SubgroupMatrixInfo,
    configs: &[HalSubgroupMatrixConfig],
) -> Result<(), String> {
    use yawgpu_tint::SubgroupMatrixDirection::{Left, Result, Right};
    for ty in &usage.configs {
        let component = matrix_component_type(ty.component_type);
        let supported = configs.iter().any(|c| match ty.direction {
            Left => c.component_type == component && c.m == ty.m && c.k == ty.k,
            Right => c.component_type == component && c.n == ty.n && c.k == ty.k,
            Result => c.result_component_type == component && c.m == ty.m && c.n == ty.n,
        });
        if !supported {
            return Err(format!(
                "unsupported subgroup matrix {:?} {:?} (M={}, N={}, K={})",
                ty.direction, ty.component_type, ty.m, ty.n, ty.k
            ));
        }
    }
    for op in &usage.multiplies {
        let input = matrix_component_type(op.input_type);
        let output = matrix_component_type(op.output_type);
        if !configs.iter().any(|c| {
            c.component_type == input
                && c.result_component_type == output
                && (c.m, c.n, c.k) == (op.m, op.n, op.k)
        }) {
            return Err(format!(
                "unsupported subgroup matrix multiply {:?} -> {:?} (M={}, N={}, K={})",
                op.input_type, op.output_type, op.m, op.n, op.k
            ));
        }
    }
    Ok(())
}

/// Validates an override-resolved WGSL `@subgroup_size` against the resolved
/// workgroup size and the adapter's explicit subgroup size caps (Block 108
/// R4), returning the size the HAL must require.
///
/// Rules run in Dawn order after the workgroup-size limit checks:
/// 4 (power of two / non-zero; a backstop, since Tint now rejects both
/// non-zero non-power-of-two and zero override values while resolving the
/// workgroup info, Block 118), then 1 (`x % S == 0`, Dawn
/// `ValidateComputeStageWorkgroupSize`), 2 (`S` within the explicit range),
/// and 3 (`x·y·z / S <= maxComputeWorkgroupSubgroups`; Dawn
/// `ShaderModuleVk.cpp`). The rules are backend-independent.
pub(crate) fn validate_explicit_subgroup_size(
    workgroup_size: [u32; 3],
    subgroup_size: Option<u32>,
    caps: Option<HalSubgroupSizeControlCaps>,
) -> Result<Option<u32>, String> {
    let Some(subgroup_size) = subgroup_size else {
        return Ok(None);
    };
    if !subgroup_size.is_power_of_two() {
        return Err(format!(
            "subgroup_size attribute ({subgroup_size}) must be a power of two greater than zero"
        ));
    }
    if !workgroup_size[0].is_multiple_of(subgroup_size) {
        return Err(format!(
            "x-dimension of workgroup invocations ({}) is not a multiple of the \
             subgroup_size attribute ({subgroup_size})",
            workgroup_size[0]
        ));
    }
    let Some(caps) = caps else {
        return Err(format!(
            "subgroup_size attribute ({subgroup_size}) requires subgroup-size-control \
             capabilities, which this device does not have"
        ));
    };
    if subgroup_size < caps.min_size || subgroup_size > caps.max_size {
        return Err(format!(
            "subgroup_size attribute ({subgroup_size}) is not in the allowed range ([{}, {}])",
            caps.min_size, caps.max_size
        ));
    }
    let invocations =
        u64::from(workgroup_size[0]) * u64::from(workgroup_size[1]) * u64::from(workgroup_size[2]);
    let subgroups = invocations / u64::from(subgroup_size);
    if subgroups > u64::from(caps.max_compute_workgroup_subgroups) {
        return Err(format!(
            "number of subgroups per workgroup ({subgroups}) exceeds the maximum ({})",
            caps.max_compute_workgroup_subgroups
        ));
    }
    Ok(Some(subgroup_size))
}

fn resolved_pipeline_constant_map(
    constants: &[ResolvedOverrideConstant],
) -> frontend::PipelineConstants {
    frontend::PipelineConstants::from_iter(
        constants
            .iter()
            .map(|constant| (constant.key.clone(), constant.value)),
    )
}

/// Returns the pipeline's effective user-immediate budget in bytes (Blocks
/// 93/94) WITHOUT the auto-layout `maxImmediateSize` bound (mirrors the
/// render path's `render_pipeline_layout_immediate_size` /
/// `resolve_render_pipeline_immediate_size` split). An explicit layout
/// contributes its declared `immediateSize` (no reflection needed). An auto
/// (default) layout mirrors Dawn's default-layout rule
/// (`dawn/native/PipelineLayout.cpp:549,588-590,616` --
/// `PipelineLayoutBase::CreateDefault` sets the synthesized descriptor's
/// `immediateSize` to the max of the stages' reflected immediate usage;
/// compute has a single stage): the budget is `entry_name`'s own reflected
/// immediate data size, requiring `module` to be `Some`.
///
/// Callers: [`resolve_compute_pipeline_immediate_size`] (validation -- adds
/// the auto-arm `maxImmediateSize` bound) and `ComputePipeline::new` (HAL
/// codegen -- runs only for pipelines that already passed validation, so
/// the bound is not re-checked there).
pub(crate) fn compute_pipeline_layout_immediate_size(
    layout: &ComputePipelineLayout,
    module: Option<&frontend::ReflectedModule>,
    entry_name: &str,
) -> Result<u32, String> {
    match layout {
        ComputePipelineLayout::Explicit(layout) => Ok(layout.immediate_size()),
        ComputePipelineLayout::Auto => module
            .ok_or_else(|| "compute pipeline requires a reflected shader module".to_owned())?
            .immediate_data_size(entry_name),
    }
}

/// Resolves the pipeline's effective user-immediate byte budget for
/// validation (Blocks 93/94): [`compute_pipeline_layout_immediate_size`]
/// plus, for auto layouts, the `immediateSize <= maxImmediateSize` bound
/// Dawn applies because `CreateDefault`'s synthesized descriptor goes
/// through the ordinary validated `CreatePipelineLayout`
/// (`dawn/native/PipelineLayout.cpp:634` -> `:144-147`), with the same
/// error message `createPipelineLayout` uses
/// (`validate_pipeline_layout_descriptor`); explicit layouts were already
/// bounds-checked at their own creation.
pub(crate) fn resolve_compute_pipeline_immediate_size(
    layout: &ComputePipelineLayout,
    module: &frontend::ReflectedModule,
    entry_name: &str,
    limits: Limits,
) -> Result<u32, String> {
    let size = compute_pipeline_layout_immediate_size(layout, Some(module), entry_name)?;
    resolve_auto_pipeline_immediate_size(
        size,
        matches!(layout, ComputePipelineLayout::Auto),
        limits,
    )
}

/// Validates that `entry_name`'s reflected immediate data size -- the total
/// byte size of all `var<immediate>` (WGSL `immediate_address_space`
/// language feature) globals it statically accesses -- fits within
/// `immediate_size_budget` (the owning pipeline layout's `immediateSize`).
/// Backend-independent (Block 93): fires identically regardless of HAL,
/// including Noop. A module that merely declares an immediate unused by
/// `entry_name` reflects a size of `0` and always passes.
pub(crate) fn validate_stage_immediate_size(
    module: &frontend::ReflectedModule,
    entry_name: &str,
    immediate_size_budget: u32,
) -> Result<(), String> {
    let required = module.immediate_data_size(entry_name)?;
    if required > immediate_size_budget {
        return Err(
            "shader entry point immediate data size exceeds the pipeline layout's immediateSize"
                .to_owned(),
        );
    }
    Ok(())
}

/// Returns the required user-immediate words for a single entry point.
///
/// The mask comes from Tint's `Inspector::GetImmediateBlockInfo`: each set bit
/// is one 4-byte word that the entry point may read. Padding words are not set.
pub(crate) fn stage_immediate_required_mask(
    module: &frontend::ReflectedModule,
    entry_name: &str,
) -> Result<ImmediateWrittenMask, String> {
    let mask = module.immediate_data_used_slots(entry_name)?;
    u16::try_from(mask).map_err(|_| {
        "shader entry point immediate data used slots exceed the implementation mask".to_owned()
    })
}

/// Validates compute pipeline layout and returns a descriptive error on failure.
pub(crate) fn validate_compute_pipeline_layout(
    layout: &ComputePipelineLayout,
    bindings: &[frontend::ReflectedResourceBinding],
) -> Result<(), String> {
    let ComputePipelineLayout::Explicit(layout) = layout else {
        return Ok(());
    };
    if layout.is_error() {
        return Err("compute pipeline layout must not be an error pipeline layout".to_owned());
    }
    let requirements = bindings
        .iter()
        .cloned()
        .map(|binding| StageResourceBinding {
            stage: PipelineShaderStage::Compute,
            binding,
        })
        .collect::<Vec<_>>();
    validate_pipeline_layout_stage_bindings(layout, &requirements)
}

/// Returns effective compute bind group layouts.
pub(crate) fn effective_compute_bind_group_layouts(
    layout: &ComputePipelineLayout,
    bindings: &[frontend::ReflectedResourceBinding],
    limits: Limits,
    features: &FeatureSet,
    pipeline_id: u64,
) -> Result<Vec<Arc<BindGroupLayout>>, String> {
    match layout {
        ComputePipelineLayout::Explicit(layout) => Ok(layout.bind_group_layouts().to_vec()),
        ComputePipelineLayout::Auto => derive_bind_group_layouts(
            bindings
                .iter()
                .cloned()
                .map(|binding| StageResourceBinding {
                    stage: PipelineShaderStage::Compute,
                    binding,
                }),
            limits,
            features,
            pipeline_id,
        ),
    }
}

/// Stores binding metadata.
#[derive(Debug, Clone)]
pub(crate) struct StageResourceBinding {
    pub(crate) stage: PipelineShaderStage,
    pub(crate) binding: frontend::ReflectedResourceBinding,
}

/// Enumerates pipeline shader stage values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PipelineShaderStage {
    /// Vertex variant.
    Vertex,
    /// Fragment variant.
    Fragment,
    /// Compute variant.
    Compute,
}

/// Validates pipeline layout stage bindings and returns a descriptive error on failure.
pub(crate) fn validate_pipeline_layout_stage_bindings(
    layout: &PipelineLayout,
    requirements: &[StageResourceBinding],
) -> Result<(), String> {
    for requirement in requirements {
        let binding = &requirement.binding;
        let group = usize::try_from(binding.group)
            .map_err(|_| "shader binding group index is too large".to_owned())?;
        let Some(group_layout) = layout.bind_group_layouts().get(group) else {
            return Err("pipeline layout is missing a shader bind group".to_owned());
        };
        let Some(layout_entry) = group_layout
            .entries()
            .iter()
            .find(|entry| entry.binding == binding.binding)
        else {
            return Err("pipeline layout is missing a shader binding".to_owned());
        };
        if layout_entry.visibility & pipeline_stage_visibility_bit(requirement.stage) == 0 {
            return Err(
                "pipeline layout binding visibility does not include the shader stage".to_owned(),
            );
        }
        let Some(kind) = layout_entry.kind else {
            return Err("pipeline layout binding must be valid".to_owned());
        };
        validate_shader_binding_compat(binding, kind)?;
    }
    validate_non_filterable_gather_bindings(layout, requirements)?;

    Ok(())
}

fn validate_non_filterable_gather_bindings(
    layout: &PipelineLayout,
    requirements: &[StageResourceBinding],
) -> Result<(), String> {
    for requirement in requirements {
        let frontend::ReflectedResourceBindingKind::Texture {
            sampled,
            sample_kind,
            sample_usage: frontend::ReflectedTextureSampleUsage::Gather,
            ..
        } = requirement.binding.kind
        else {
            continue;
        };
        let shader_sample_type = reflected_texture_sample_type(
            sampled,
            sample_kind,
            frontend::ReflectedTextureSampleUsage::Gather,
        )?;

        // The texture is filterable (and textureGather is legal with a
        // Filtering sampler) only when BOTH the shader-reflected type AND the
        // explicit layout entry agree it is filterable.  The WebGPU F-061 rule
        // lets an explicit `UnfilterableFloat` layout accept a shader-reflected
        // `Float` texture — so the shader alone is not authoritative here.
        // We must also check the layout entry: if the layout says
        // `UnfilterableFloat`, the texture is non-filterable regardless of what
        // the shader reflection produces.
        let layout_sample_type = {
            let binding = &requirement.binding;
            let group = usize::try_from(binding.group).ok();
            group
                .and_then(|g| layout.bind_group_layouts().get(g))
                .and_then(|group_layout| {
                    group_layout
                        .entries()
                        .iter()
                        .find(|entry| entry.binding == binding.binding)
                })
                .and_then(|entry| entry.kind)
                .and_then(|kind| {
                    if let BindingLayoutKind::Texture { sample_type, .. } = kind {
                        Some(sample_type)
                    } else {
                        None
                    }
                })
        };

        // Skip validation only when the texture is genuinely filterable: the
        // shader says Float AND the layout says Float (or there is no explicit
        // layout entry — auto-layout, which derives filterable from the shader).
        let is_filterable = shader_sample_type == TextureSampleType::Float
            && layout_sample_type != Some(TextureSampleType::UnfilterableFloat);
        if is_filterable {
            continue;
        }

        let visibility = pipeline_stage_visibility_bit(requirement.stage);
        if layout.bind_group_layouts().iter().any(|group| {
            group.entries().iter().any(|entry| {
                entry.visibility & visibility != 0
                    && matches!(
                        entry.kind,
                        Some(BindingLayoutKind::Sampler {
                            ty: SamplerBindingType::Filtering
                        })
                    )
            })
        }) {
            return Err(
                "textureGather with a filtering sampler requires a filterable texture binding"
                    .to_owned(),
            );
        }
    }
    Ok(())
}

/// Returns derive bind group layouts.
pub(crate) fn derive_bind_group_layouts<I>(
    requirements: I,
    limits: Limits,
    features: &FeatureSet,
    pipeline_id: u64,
) -> Result<Vec<Arc<BindGroupLayout>>, String>
where
    I: IntoIterator<Item = StageResourceBinding>,
{
    let mut groups = BTreeMap::<u32, BTreeMap<u32, BindGroupLayoutEntry>>::new();
    for requirement in requirements {
        let binding = requirement.binding;
        let group = groups.entry(binding.group).or_default();
        let visibility = pipeline_stage_visibility_bit(requirement.stage);
        let derived = reflected_bind_group_layout_entry(&binding, visibility)?;
        match group.get_mut(&binding.binding) {
            Some(existing) => merge_bind_group_layout_entry(existing, derived)?,
            None => {
                group.insert(binding.binding, derived);
            }
        }
    }

    let Some(max_group) = groups.keys().next_back().copied() else {
        return Ok(Vec::new());
    };
    let group_count = usize::try_from(max_group)
        .ok()
        .and_then(|group| group.checked_add(1))
        .ok_or_else(|| "pipeline bind group index is too large".to_owned())?;
    if group_count > limits.max_bind_groups as usize {
        return Err("pipeline auto layout bind group count exceeds the device limit".to_owned());
    }

    let mut layouts = Vec::with_capacity(group_count);
    for group_index in 0..=max_group {
        let entries = groups
            .remove(&group_index)
            .map(|entries| entries.into_values().collect::<Vec<_>>())
            .unwrap_or_default();
        if let Some(message) = crate::bind_group_layout::validate_bind_group_layout_descriptor(
            &entries, limits, features,
        ) {
            return Err(message);
        }
        layouts.push(Arc::new(BindGroupLayout::new_auto(entries, pipeline_id)));
    }

    let mut stage_counts = [StageResourceCounts::default(); 3];
    for layout in &layouts {
        for entry in layout.entries() {
            let Some(kind) = entry.kind else {
                continue;
            };
            for stage in visible_stages(entry.visibility) {
                stage_counts[stage].add(kind);
            }
        }
    }

    for counts in stage_counts {
        if counts.sampled_textures > limits.max_sampled_textures_per_shader_stage {
            return Err(
                "pipeline auto layout uses too many sampled textures for one shader stage"
                    .to_owned(),
            );
        }
        if counts.samplers > limits.max_samplers_per_shader_stage {
            return Err(
                "pipeline auto layout uses too many samplers for one shader stage".to_owned(),
            );
        }
        if counts.uniform_buffers > limits.max_uniform_buffers_per_shader_stage {
            return Err(
                "pipeline auto layout uses too many uniform buffers for one shader stage"
                    .to_owned(),
            );
        }
        if counts.storage_textures > limits.max_storage_textures_per_shader_stage {
            return Err(
                "pipeline auto layout uses too many storage textures for one shader stage"
                    .to_owned(),
            );
        }
        if counts.storage_buffers > limits.max_storage_buffers_per_shader_stage {
            return Err(
                "pipeline auto layout uses too many storage buffers for one shader stage"
                    .to_owned(),
            );
        }
    }
    if stage_counts[0].storage_textures > limits.max_storage_textures_in_vertex_stage {
        return Err(
            "pipeline auto layout uses too many storage textures in the vertex stage".to_owned(),
        );
    }
    if stage_counts[1].storage_textures > limits.max_storage_textures_in_fragment_stage {
        return Err(
            "pipeline auto layout uses too many storage textures in the fragment stage".to_owned(),
        );
    }
    Ok(layouts)
}

/// Returns reflected bind group layout entry.
pub(crate) fn reflected_bind_group_layout_entry(
    binding: &frontend::ReflectedResourceBinding,
    visibility: u64,
) -> Result<BindGroupLayoutEntry, String> {
    Ok(BindGroupLayoutEntry {
        binding: binding.binding,
        visibility,
        binding_array_size: 0,
        kind: Some(reflected_binding_layout_kind(binding)?),
    })
}

/// Returns reflected binding layout kind.
pub(crate) fn reflected_binding_layout_kind(
    binding: &frontend::ReflectedResourceBinding,
) -> Result<BindingLayoutKind, String> {
    match &binding.kind {
        frontend::ReflectedResourceBindingKind::Buffer(ty) => Ok(BindingLayoutKind::Buffer {
            ty: match ty {
                frontend::ReflectedBufferType::Uniform => BufferBindingType::Uniform,
                frontend::ReflectedBufferType::Storage => BufferBindingType::Storage,
                frontend::ReflectedBufferType::ReadOnlyStorage => {
                    BufferBindingType::ReadOnlyStorage
                }
            },
            has_dynamic_offset: false,
            min_binding_size: binding.min_binding_size,
        }),
        frontend::ReflectedResourceBindingKind::Sampler { comparison } => {
            Ok(BindingLayoutKind::Sampler {
                ty: if *comparison {
                    SamplerBindingType::Comparison
                } else {
                    SamplerBindingType::Filtering
                },
            })
        }
        frontend::ReflectedResourceBindingKind::Texture {
            sampled,
            sample_kind,
            sample_usage,
            view_dimension,
            multisampled,
        } => Ok(BindingLayoutKind::Texture {
            sample_type: reflected_texture_sample_type(*sampled, *sample_kind, *sample_usage)?,
            view_dimension: reflected_texture_view_dimension(*view_dimension),
            multisampled: *multisampled,
        }),
        frontend::ReflectedResourceBindingKind::StorageTexture {
            format,
            access,
            view_dimension,
        } => Ok(BindingLayoutKind::StorageTexture {
            access: reflected_storage_texture_access(access),
            format: reflected_storage_texture_format(format)?,
            view_dimension: reflected_texture_view_dimension(*view_dimension),
        }),
        #[cfg(feature = "tiled")]
        frontend::ReflectedResourceBindingKind::InputAttachment {
            sample_kind,
            multisampled,
        } => Ok(BindingLayoutKind::InputAttachment {
            sample_type: reflected_input_attachment_sample_type(*sample_kind)?,
            multisampled: *multisampled,
        }),
        frontend::ReflectedResourceBindingKind::ExternalTexture => {
            Ok(BindingLayoutKind::ExternalTexture)
        }
    }
}

#[cfg(feature = "tiled")]
fn reflected_input_attachment_sample_type(
    sample_kind: Option<frontend::ReflectedTypeScalarClass>,
) -> Result<TextureSampleType, String> {
    match sample_kind {
        Some(frontend::ReflectedTypeScalarClass::Float) => Ok(TextureSampleType::Float),
        Some(frontend::ReflectedTypeScalarClass::Sint) => Ok(TextureSampleType::Sint),
        Some(frontend::ReflectedTypeScalarClass::Uint) => Ok(TextureSampleType::Uint),
        Some(frontend::ReflectedTypeScalarClass::Bool) | None => {
            Err("pipeline auto layout input attachment sample type is unsupported".to_owned())
        }
    }
}

/// Returns reflected texture sample type.
pub(crate) fn reflected_texture_sample_type(
    sampled: bool,
    sample_kind: Option<frontend::ReflectedTypeScalarClass>,
    sample_usage: frontend::ReflectedTextureSampleUsage,
) -> Result<TextureSampleType, String> {
    if !sampled {
        return Ok(TextureSampleType::Depth);
    }
    match sample_kind {
        Some(frontend::ReflectedTypeScalarClass::Float) => Ok(match sample_usage {
            frontend::ReflectedTextureSampleUsage::Sample
            | frontend::ReflectedTextureSampleUsage::Gather => TextureSampleType::Float,
            frontend::ReflectedTextureSampleUsage::Load => TextureSampleType::UnfilterableFloat,
        }),
        Some(frontend::ReflectedTypeScalarClass::Sint) => Ok(TextureSampleType::Sint),
        Some(frontend::ReflectedTypeScalarClass::Uint) => Ok(TextureSampleType::Uint),
        _ => Err("pipeline texture binding sample type is unsupported".to_owned()),
    }
}

/// Returns reflected texture view dimension.
pub(crate) fn reflected_texture_view_dimension(
    dimension: frontend::ReflectedTextureViewDimension,
) -> TextureViewDimension {
    match dimension {
        frontend::ReflectedTextureViewDimension::D1 => TextureViewDimension::D1,
        frontend::ReflectedTextureViewDimension::D2 => TextureViewDimension::D2,
        frontend::ReflectedTextureViewDimension::D2Array => TextureViewDimension::D2Array,
        frontend::ReflectedTextureViewDimension::Cube => TextureViewDimension::Cube,
        frontend::ReflectedTextureViewDimension::CubeArray => TextureViewDimension::CubeArray,
        frontend::ReflectedTextureViewDimension::D3 => TextureViewDimension::D3,
    }
}

/// Returns reflected storage texture access.
pub(crate) fn reflected_storage_texture_access(
    access: &frontend::ReflectedStorageTextureAccess,
) -> StorageTextureAccess {
    match (access.read, access.write) {
        (true, true) => StorageTextureAccess::ReadWrite,
        (true, false) => StorageTextureAccess::ReadOnly,
        _ => StorageTextureAccess::WriteOnly,
    }
}

/// Returns reflected storage texture format.
pub(crate) fn reflected_storage_texture_format(format: &str) -> Result<TextureFormat, String> {
    TextureFormat::from_wgsl_texel_name(format)
        .ok_or_else(|| "pipeline auto layout storage texture format is unsupported".to_owned())
}

/// Returns merge bind group layout entry.
pub(crate) fn merge_bind_group_layout_entry(
    existing: &mut BindGroupLayoutEntry,
    incoming: BindGroupLayoutEntry,
) -> Result<(), String> {
    existing.visibility |= incoming.visibility;
    match (&mut existing.kind, incoming.kind) {
        (
            Some(BindingLayoutKind::Buffer {
                ty,
                min_binding_size,
                ..
            }),
            Some(BindingLayoutKind::Buffer {
                ty: incoming_ty,
                min_binding_size: incoming_min_binding_size,
                ..
            }),
        ) if *ty == incoming_ty => {
            *min_binding_size = (*min_binding_size).max(incoming_min_binding_size);
            Ok(())
        }
        (
            Some(BindingLayoutKind::Texture { sample_type, .. }),
            Some(BindingLayoutKind::Texture {
                sample_type: incoming_sample_type,
                ..
            }),
        ) if *sample_type == incoming_sample_type
            || matches!(
                (*sample_type, incoming_sample_type),
                (
                    TextureSampleType::Float,
                    TextureSampleType::UnfilterableFloat
                ) | (
                    TextureSampleType::UnfilterableFloat,
                    TextureSampleType::Float
                )
            ) =>
        {
            if incoming_sample_type == TextureSampleType::Float {
                *sample_type = TextureSampleType::Float;
            }
            Ok(())
        }
        (Some(existing_kind), Some(incoming_kind)) if *existing_kind == incoming_kind => Ok(()),
        _ => Err("pipeline auto layout has incompatible shader bindings".to_owned()),
    }
}

/// Returns pipeline stage visibility bit.
pub(crate) fn pipeline_stage_visibility_bit(stage: PipelineShaderStage) -> u64 {
    match stage {
        PipelineShaderStage::Vertex => 1,
        PipelineShaderStage::Fragment => 2,
        PipelineShaderStage::Compute => 4,
    }
}

/// Validates shader binding compat and returns a descriptive error on failure.
pub(crate) fn validate_shader_binding_compat(
    binding: &frontend::ReflectedResourceBinding,
    layout_kind: BindingLayoutKind,
) -> Result<(), String> {
    match (&binding.kind, layout_kind) {
        (
            frontend::ReflectedResourceBindingKind::Buffer(shader_ty),
            BindingLayoutKind::Buffer {
                ty,
                min_binding_size,
                ..
            },
        ) => {
            if !buffer_binding_types_compatible(*shader_ty, ty) {
                return Err(
                    "compute pipeline layout buffer binding type is incompatible".to_owned(),
                );
            }
            if min_binding_size != 0 && min_binding_size < binding.min_binding_size {
                return Err("compute pipeline layout buffer minBindingSize is too small".to_owned());
            }
            Ok(())
        }
        (
            frontend::ReflectedResourceBindingKind::Sampler { .. },
            BindingLayoutKind::Sampler { .. },
        )
        | (
            frontend::ReflectedResourceBindingKind::Texture { .. },
            BindingLayoutKind::Texture { .. },
        )
        | (
            frontend::ReflectedResourceBindingKind::StorageTexture { .. },
            BindingLayoutKind::StorageTexture { .. },
        )
        | (
            frontend::ReflectedResourceBindingKind::ExternalTexture,
            BindingLayoutKind::ExternalTexture,
        ) => {
            let expected = reflected_binding_layout_kind(binding)?;
            if shader_binding_layout_kinds_compatible(expected, layout_kind) {
                Ok(())
            } else {
                Err(
                    "pipeline layout binding kind is incompatible with the shader binding"
                        .to_owned(),
                )
            }
        }
        #[cfg(feature = "tiled")]
        (
            frontend::ReflectedResourceBindingKind::InputAttachment { .. },
            BindingLayoutKind::InputAttachment { .. },
        ) => {
            let expected = reflected_binding_layout_kind(binding)?;
            if shader_binding_layout_kinds_compatible(expected, layout_kind) {
                Ok(())
            } else {
                Err(
                    "pipeline layout binding kind is incompatible with the shader binding"
                        .to_owned(),
                )
            }
        }
        _ => Err("compute pipeline layout binding type is incompatible".to_owned()),
    }
}

/// Returns shader binding layout kinds compatible.
pub(crate) fn shader_binding_layout_kinds_compatible(
    expected: BindingLayoutKind,
    actual: BindingLayoutKind,
) -> bool {
    // `expected` is the shader-reflected binding, `actual` is the explicit
    // pipeline-layout binding. Compatibility is NOT exact equality — it mirrors
    // the WebGPU shader↔layout rules (`doResourcesMatch`/`doSampleTypesMatch`/
    // `doAccessesMatch`): a float layout sample type accepts either float shader
    // type, a read-write layout access accepts read-write or write-only shader
    // access, and samplers match unless exactly one is a comparison sampler
    // (F-061). view dimension, multisampled and storage format must still match.
    match (expected, actual) {
        (BindingLayoutKind::Sampler { ty: shader }, BindingLayoutKind::Sampler { ty: layout }) => {
            sampler_types_compatible(layout, shader)
        }
        (
            BindingLayoutKind::Texture {
                sample_type,
                view_dimension,
                multisampled,
            },
            BindingLayoutKind::Texture {
                sample_type: actual_sample_type,
                view_dimension: actual_view_dimension,
                multisampled: actual_multisampled,
            },
        ) => {
            sample_types_compatible(actual_sample_type, sample_type)
                && view_dimension == actual_view_dimension
                && multisampled == actual_multisampled
        }
        (
            BindingLayoutKind::StorageTexture {
                access,
                format,
                view_dimension,
            },
            BindingLayoutKind::StorageTexture {
                access: actual_access,
                format: actual_format,
                view_dimension: actual_view_dimension,
            },
        ) => {
            storage_accesses_compatible(actual_access, access)
                && format == actual_format
                && view_dimension == actual_view_dimension
        }
        (BindingLayoutKind::ExternalTexture, BindingLayoutKind::ExternalTexture) => true,
        #[cfg(feature = "tiled")]
        (
            BindingLayoutKind::InputAttachment { sample_type, .. },
            BindingLayoutKind::InputAttachment {
                sample_type: actual_sample_type,
                ..
            },
        ) => {
            // Compare only `sample_type`. The shader-reflected `multisampled`
            // for an input attachment is not meaningful under Tint (always
            // `false` — WGSL/`input_attachment<T>` cannot carry multisampled-ness;
            // it is a module-wide SPIR-V generate option). The explicit pipeline
            // layout is therefore the sole authority for input-attachment
            // multisampled-ness. Sample-count consistency against the pass layout
            // is still enforced separately by rule C-1 in
            // `validate_subpass_pipeline_multisampling`, so relaxing the
            // shader↔layout kind check loses no real validation.
            sample_types_compatible(actual_sample_type, sample_type)
        }
        _ => false,
    }
}

/// Mirrors WebGPU `doSampleTypesMatch` (shader↔layout): a float layout sample
/// type (filterable or unfilterable) accepts either float shader sample type;
/// every other sample type must match exactly.
fn sample_types_compatible(layout: TextureSampleType, shader: TextureSampleType) -> bool {
    match layout {
        TextureSampleType::Float | TextureSampleType::UnfilterableFloat => matches!(
            shader,
            TextureSampleType::Float | TextureSampleType::UnfilterableFloat
        ),
        other => other == shader,
    }
}

/// Mirrors WebGPU `doAccessesMatch`: a read-write layout storage access accepts
/// a read-write or write-only shader access; every other access must match
/// exactly.
fn storage_accesses_compatible(layout: StorageTextureAccess, shader: StorageTextureAccess) -> bool {
    match layout {
        StorageTextureAccess::ReadWrite => matches!(
            shader,
            StorageTextureAccess::ReadWrite | StorageTextureAccess::WriteOnly
        ),
        other => other == shader,
    }
}

/// Mirrors WebGPU sampler compatibility: the layout and shader samplers are
/// compatible when they share a type, or when neither is a comparison sampler.
fn sampler_types_compatible(layout: SamplerBindingType, shader: SamplerBindingType) -> bool {
    layout == shader
        || (layout != SamplerBindingType::Comparison && shader != SamplerBindingType::Comparison)
}

/// Returns buffer binding types compatible.
pub(crate) fn buffer_binding_types_compatible(
    shader_ty: frontend::ReflectedBufferType,
    layout_ty: BufferBindingType,
) -> bool {
    matches!(
        (shader_ty, layout_ty),
        (
            frontend::ReflectedBufferType::Uniform,
            BufferBindingType::Uniform
        ) | (
            frontend::ReflectedBufferType::Storage,
            BufferBindingType::Storage
        ) | (
            frontend::ReflectedBufferType::ReadOnlyStorage,
            BufferBindingType::ReadOnlyStorage
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::*;
    use crate::*;
    use std::sync::Arc;

    #[test]
    fn audit_override_requirements_are_entry_scoped() {
        let module = frontend::parse_and_validate_wgsl(
            r#"
override required: u32;
@compute @workgroup_size(1) fn first() {}
@compute @workgroup_size(required) fn second() {}
"#,
        )
        .unwrap();
        assert!(resolve_pipeline_constants(&module, "first", &[]).is_ok());
        assert!(resolve_pipeline_constants(&module, "second", &[]).is_err());
        let constants = [PipelineConstant {
            key: "required".to_owned(),
            value: 2.0,
        }];
        assert!(resolve_pipeline_constants(&module, "first", &constants).is_ok());
        assert!(resolve_pipeline_constants(&module, "second", &constants).is_ok());
    }

    #[test]
    fn audit_numeric_override_keys_require_exact_decimal_spelling() {
        let module = frontend::parse_and_validate_wgsl(
            "@id(1) override n: u32 = 1; @compute @workgroup_size(n) fn cs() {}",
        )
        .unwrap();
        let overrides = module.overrides();
        assert!(resolve_pipeline_constant_key(&overrides, "1").is_ok());
        for key in ["01", "+1", "001", "n"] {
            assert!(
                resolve_pipeline_constant_key(&overrides, key).is_err(),
                "{key}"
            );
        }
        assert!(resolve_pipeline_constants(
            &module,
            "cs",
            &[
                PipelineConstant {
                    key: "1".to_owned(),
                    value: 2.0
                },
                PipelineConstant {
                    key: "01".to_owned(),
                    value: 3.0
                },
            ]
        )
        .is_err());
    }

    #[test]
    fn audit_integer_overrides_accept_in_range_fractional_values() {
        let module = frontend::parse_and_validate_wgsl("override i: i32 = 1; override u: u32 = 1; @compute @workgroup_size(1) fn cs() { let x = i; let y = u; }").unwrap();
        let overrides = module.overrides();
        for (name, accepted, rejected) in [
            (
                "i",
                vec![-1.9, 1.9, f64::from(i32::MIN), f64::from(i32::MAX)],
                vec![f64::from(i32::MIN) - 0.5, f64::from(i32::MAX) + 0.5],
            ),
            (
                "u",
                vec![0.9, 1.9, f64::from(u32::MAX)],
                vec![-0.5, f64::from(u32::MAX) + 0.5],
            ),
        ] {
            let ov = overrides
                .iter()
                .find(|ov| ov.name.as_deref() == Some(name))
                .unwrap();
            for value in accepted {
                assert!(validate_pipeline_constant_value(ov, value).is_ok());
            }
            for value in rejected.into_iter().chain([f64::NAN, f64::INFINITY]) {
                assert!(validate_pipeline_constant_value(ov, value).is_err());
            }
        }
        let workgroup = frontend::parse_and_validate_wgsl(
            "override n: u32 = 1; @compute @workgroup_size(n) fn cs() {}",
        )
        .unwrap();
        let constants = resolve_pipeline_constants(
            &workgroup,
            "cs",
            &[PipelineConstant {
                key: "n".to_owned(),
                value: 2.9,
            }],
        )
        .unwrap();
        assert_eq!(
            resolve_compute_workgroup(
                &workgroup,
                "cs",
                &constants,
                Limits::DEFAULT,
                &AdapterSubgroupProperties::default()
            )
            .unwrap()
            .size,
            [2, 1, 1]
        );
    }

    #[test]
    fn compute_pipeline_workgroup_storage_limit_is_entry_scoped() {
        let device = noop_device();
        assert_eq!(device.limits().max_compute_workgroup_storage_size, 16384);
        let shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                r#"
var<workgroup> large: array<u32, 8192>;
var<workgroup> a: array<u32, 3072>;
var<workgroup> b: array<u32, 3072>;
@compute @workgroup_size(1) fn large_cs() { large[0] = 1u; }
@compute @workgroup_size(1) fn first_cs() { a[0] = 1u; }
@compute @workgroup_size(1) fn second_cs() { b[0] = 1u; }
@fragment fn fs() -> @location(0) vec4f { return vec4f(); }
"#
                .to_owned(),
            )),
        );
        assert!(!shader.is_error());
        for entry in ["large_cs", "first_cs", "second_cs"] {
            device.push_error_scope(ErrorFilter::Validation);
            let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
                layout: ComputePipelineLayout::Auto,
                shader_module: Arc::clone(&shader),
                entry_point: Some(entry.to_owned()),
                constants: Vec::new(),
                error: None,
            });
            let error = device.pop_error_scope().expect("scope exists");
            if entry == "large_cs" {
                assert!(pipeline.is_error());
                assert_eq!(
                    error.expect("storage limit error").message,
                    "compute workgroup storage size exceeds the device limit"
                );
            } else {
                assert!(!pipeline.is_error());
                assert!(error.is_none());
            }
        }
    }

    #[test]
    fn resolve_compute_workgroup_does_not_sum_sibling_storage() {
        let module = frontend::parse_and_validate_wgsl(
            r#"
var<workgroup> a: array<u32, 3072>;
var<workgroup> b: array<u32, 3072>;
@compute @workgroup_size(1) fn first() { a[0] = 1u; }
@compute @workgroup_size(1) fn second() { b[0] = 1u; }
"#,
        )
        .unwrap();
        for entry in ["first", "second"] {
            let workgroup = resolve_compute_workgroup(
                &module,
                entry,
                &[],
                Limits::DEFAULT,
                &AdapterSubgroupProperties::default(),
            )
            .unwrap();
            assert_eq!(workgroup.storage_size, 12288);
        }
        assert!(resolve_compute_workgroup(
            &module,
            "missing",
            &[],
            Limits::DEFAULT,
            &AdapterSubgroupProperties::default(),
        )
        .is_err());
    }

    #[test]
    fn compute_pipeline_accessors_and_render_pipeline_accessors() {
        let device = noop_device();
        let compute = noop_compute_pipeline(&device);
        let render = noop_render_pipeline(&device);

        assert!(!compute.is_error());
        assert_eq!(compute.entry_name(), "cs");
        assert!(compute.bind_group_layouts().is_empty());
        assert!(!render.is_error());
        assert_eq!(render.vertex_entry_name(), "vs");
        assert_eq!(render.fragment_entry_name(), Some("fs"));
        assert!(render.bind_group_layouts().is_empty());

        let bad_shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Invalid("bad shader".to_owned())),
        );
        device.push_error_scope(ErrorFilter::Validation);
        let bad_compute = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Auto,
            shader_module: bad_shader,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("invalid compute pipeline should be scoped");
        assert!(bad_compute.is_error());
        assert_eq!(
            scoped.message,
            "compute pipeline shader module must not be an error module"
        );
    }

    /// Block 93: an entry point that statically touches a `var<immediate>`
    /// is rejected when the EXPLICIT pipeline layout reserves a smaller
    /// `immediateSize` (here 0) -- but the same shader under an AUTO layout
    /// creates successfully, because Dawn's default layout sizes its
    /// immediate budget to the stage's own reflected usage
    /// (`dawn/native/PipelineLayout.cpp:549,588-590,616`), which trivially
    /// covers it. This fires identically on Noop (backend-independent core
    /// validation; Noop `maxImmediateSize` = 64).
    #[test]
    fn compute_pipeline_rejects_entry_point_immediate_data_size_exceeding_layout_budget() {
        let device = noop_device();
        assert_eq!(device.limits().max_immediate_size, 64);
        let shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                r#"
requires immediate_address_space;

var<immediate> pc : u32;

@compute @workgroup_size(1)
fn cs() {
  let v = pc;
  _ = v;
}
"#
                .to_owned(),
            )),
        );

        let explicit_layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: Vec::new(),
            immediate_size: 0,
            error: None,
        }));
        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(explicit_layout),
            shader_module: shader.clone(),
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("pipeline touching an over-budget immediate should be scoped");
        assert!(pipeline.is_error());
        assert_eq!(
            scoped.message,
            "shader entry point immediate data size exceeds the pipeline layout's immediateSize"
        );

        // Auto layout: budget = the entry's own usage (4 bytes) <=
        // maxImmediateSize, so the same shader creates successfully (Dawn
        // CreateDefault rule).
        device.push_error_scope(ErrorFilter::Validation);
        let auto_pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Auto,
            shader_module: shader,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped_auto = device.pop_error_scope().expect("scope should exist");
        assert!(
            scoped_auto.is_none(),
            "auto-layout pipeline within maxImmediateSize must not error: {scoped_auto:?}"
        );
        assert!(!auto_pipeline.is_error());
    }

    /// An auto (default) layout whose entry point uses MORE immediate bytes
    /// than the device's `maxImmediateSize` (80 > 64) is rejected: Dawn's
    /// `CreateDefault` routes the synthesized descriptor -- `immediateSize`
    /// = the stage's usage -- through the ordinary validated
    /// `CreatePipelineLayout` (`dawn/native/PipelineLayout.cpp:634` ->
    /// `:144-147`), so the failure is the createPipelineLayout limit error,
    /// not the Block 93 entry-vs-layout mismatch.
    #[test]
    fn compute_pipeline_auto_layout_rejects_entry_point_immediate_usage_exceeding_device_limit() {
        let device = noop_device();
        assert_eq!(device.limits().max_immediate_size, 64);
        let shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                r#"
requires immediate_address_space;

struct Big { a: vec4u, b: vec4u, c: vec4u, d: vec4u, e: vec4u }

var<immediate> big : Big;

@compute @workgroup_size(1)
fn cs() {
  let v = big.a;
  _ = v;
}
"#
                .to_owned(),
            )),
        );
        assert!(!shader.is_error());

        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Auto,
            shader_module: shader,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("auto-layout pipeline using 80 immediate bytes should be scoped");
        assert!(pipeline.is_error());
        assert_eq!(
            scoped.message,
            "pipeline layout immediateSize exceeds the device limit"
        );
    }

    /// A module that only *declares* a `var<immediate>` global -- never
    /// touched by the entry point -- reflects an immediate data size of `0`
    /// and must create successfully, matching the layout's `immediateSize`
    /// budget of `0`.
    #[test]
    fn compute_pipeline_allows_declared_but_unused_immediate() {
        let device = noop_device();
        let shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                r#"
requires immediate_address_space;

var<immediate> unused_pc : u32;

@compute @workgroup_size(1)
fn cs() {}
"#
                .to_owned(),
            )),
        );
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Auto,
            shader_module: shader,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        assert!(!pipeline.is_error());
    }

    /// Block 94 S1 exercises the Block 93 `<=` rule non-vacuously now that
    /// Noop advertises `maxImmediateSize = 64`: a pipeline layout with
    /// `immediate_size: 16` accepts an entry point whose reflected
    /// `var<immediate>` usage is exactly 16 bytes and rejects one that
    /// reflects 32 bytes. Previously every constructible `immediate_size`
    /// was `0` (the device ceiling), so only the "touches any immediate at
    /// all" edge of this check was reachable (see
    /// `compute_pipeline_rejects_entry_point_immediate_data_size_exceeding_layout_budget`
    /// above); this closes the previously-vacuous non-zero-budget path.
    #[test]
    fn compute_pipeline_layout_immediate_size_16_accepts_16_byte_entry_and_rejects_32_byte_entry() {
        let device = noop_device();
        assert_eq!(device.limits().max_immediate_size, 64);
        let layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: Vec::new(),
            immediate_size: 16,
            error: None,
        }));

        let fits_shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                r#"
requires immediate_address_space;

var<immediate> pc : vec4f;

@compute @workgroup_size(1)
fn cs() {
  let v = pc;
  _ = v;
}
"#
                .to_owned(),
            )),
        );
        let fits_pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(Arc::clone(&layout)),
            shader_module: fits_shader,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        assert!(!fits_pipeline.is_error());

        let overflows_shader = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                r#"
requires immediate_address_space;

var<immediate> pc : mat2x4f;

@compute @workgroup_size(1)
fn cs() {
  let v = pc;
  _ = v;
}
"#
                .to_owned(),
            )),
        );
        device.push_error_scope(ErrorFilter::Validation);
        let overflows_pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(layout),
            shader_module: overflows_shader,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("pipeline touching a 32-byte immediate over a 16-byte budget should be scoped");
        assert!(overflows_pipeline.is_error());
        assert_eq!(
            scoped.message,
            "shader entry point immediate data size exceeds the pipeline layout's immediateSize"
        );
    }

    #[test]
    fn shader_binding_compat_defers_unspecified_min_binding_size() {
        let binding = frontend::ReflectedResourceBinding {
            group: 0,
            binding: 0,
            kind: frontend::ReflectedResourceBindingKind::Buffer(
                frontend::ReflectedBufferType::Uniform,
            ),
            min_binding_size: 4,
        };

        let layout_kind = |min_binding_size| BindingLayoutKind::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size,
        };

        assert_eq!(
            validate_shader_binding_compat(&binding, layout_kind(0)),
            Ok(())
        );
        assert_eq!(
            validate_shader_binding_compat(&binding, layout_kind(8)),
            Ok(())
        );
        assert_eq!(
            validate_shader_binding_compat(&binding, layout_kind(2)),
            Err("compute pipeline layout buffer minBindingSize is too small".to_owned())
        );
    }

    /// Block 119 R2: only a reflected buffer whose layout entry leaves
    /// `minBindingSize` at 0 is deferred to dispatch.
    #[test]
    fn required_buffer_sizes_keep_only_unspecified_layout_sizes() {
        let device = noop_device();
        let buffer_entry = |binding, min_binding_size| BindGroupLayoutEntry {
            binding,
            visibility: crate::shader::SHADER_STAGE_COMPUTE,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Buffer {
                ty: BufferBindingType::Storage,
                has_dynamic_offset: false,
                min_binding_size,
            }),
        };
        let layout = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![
                buffer_entry(0, 0),
                buffer_entry(1, 32),
                buffer_entry(2, 0),
                buffer_entry(3, 0),
            ],
            error: None,
        }));
        let reflected = |group, binding, min_binding_size| frontend::ReflectedResourceBinding {
            group,
            binding,
            kind: frontend::ReflectedResourceBindingKind::Buffer(
                frontend::ReflectedBufferType::Storage,
            ),
            min_binding_size,
        };
        let bindings = [
            reflected(0, 0, 32),
            reflected(0, 1, 32),
            // No shader-side size: nothing to check.
            reflected(0, 2, 0),
            // Binding 3 is in the layout only; these two are not in it at all.
            reflected(0, 4, 32),
            reflected(1, 0, 32),
        ];

        assert_eq!(
            required_buffer_sizes(&bindings, std::slice::from_ref(&layout)),
            [RequiredBufferSize {
                group: 0,
                binding: 0,
                size: 32
            }]
        );

        // Block 119 R2a: a binding two stages use keeps the larger size, whichever
        // stage comes first.
        for sizes in [[16, 32], [32, 16]] {
            let stages = sizes.map(|size| reflected(0, 0, size));
            assert_eq!(
                required_buffer_sizes(&stages, std::slice::from_ref(&layout)),
                [RequiredBufferSize {
                    group: 0,
                    binding: 0,
                    size: 32
                }]
            );
        }
    }

    /// Block 119 R3/R4: only `global_invocation_index` counts the workgroup
    /// size, and it wins when both builtins are used.
    #[test]
    fn linear_index_invocations_follow_the_builtins_used() {
        let linear_indexing =
            |global_invocation_index, workgroup_index| frontend::ReflectedLinearIndexing {
                global_invocation_index,
                workgroup_index,
            };
        let size = [2, 3, 4];

        assert_eq!(
            linear_index_invocations(linear_indexing(false, false), size),
            None
        );
        assert_eq!(
            linear_index_invocations(linear_indexing(false, true), size),
            Some(1)
        );
        assert_eq!(
            linear_index_invocations(linear_indexing(true, false), size),
            Some(24)
        );
        assert_eq!(
            linear_index_invocations(linear_indexing(true, true), size),
            Some(24)
        );
        // A product past u64 saturates, so it still reads as out of range.
        assert_eq!(
            linear_index_invocations(linear_indexing(true, false), [u32::MAX; 3]),
            Some(u64::MAX)
        );
    }

    #[test]
    fn external_texture_reflection_derives_exact_layout_compat() {
        let binding = frontend::ReflectedResourceBinding {
            group: 0,
            binding: 0,
            kind: frontend::ReflectedResourceBindingKind::ExternalTexture,
            min_binding_size: 0,
        };

        assert_eq!(
            reflected_binding_layout_kind(&binding),
            Ok(BindingLayoutKind::ExternalTexture)
        );
        assert_eq!(
            validate_shader_binding_compat(&binding, BindingLayoutKind::ExternalTexture),
            Ok(())
        );
        assert_eq!(
            validate_shader_binding_compat(
                &binding,
                BindingLayoutKind::Texture {
                    sample_type: TextureSampleType::Float,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            Err("compute pipeline layout binding type is incompatible".to_owned())
        );
    }

    fn reflected_texture_binding(group: u32, binding: u32) -> StageResourceBinding {
        StageResourceBinding {
            stage: PipelineShaderStage::Fragment,
            binding: frontend::ReflectedResourceBinding {
                group,
                binding,
                kind: frontend::ReflectedResourceBindingKind::Texture {
                    sampled: true,
                    sample_kind: Some(frontend::ReflectedTypeScalarClass::Float),
                    sample_usage: frontend::ReflectedTextureSampleUsage::Sample,
                    view_dimension: frontend::ReflectedTextureViewDimension::D2,
                    multisampled: false,
                },
                min_binding_size: 0,
            },
        }
    }

    fn reflected_storage_texture_binding(group: u32, binding: u32) -> StageResourceBinding {
        StageResourceBinding {
            stage: PipelineShaderStage::Fragment,
            binding: frontend::ReflectedResourceBinding {
                group,
                binding,
                kind: frontend::ReflectedResourceBindingKind::StorageTexture {
                    format: "Rgba8Unorm".to_owned(),
                    access: frontend::ReflectedStorageTextureAccess {
                        read: false,
                        write: true,
                    },
                    view_dimension: frontend::ReflectedTextureViewDimension::D2,
                },
                min_binding_size: 0,
            },
        }
    }

    #[test]
    fn derive_bind_group_layouts_rejects_aggregate_sampled_texture_stage_over_limit() {
        let limits = Limits {
            max_sampled_textures_per_shader_stage: 1,
            ..Limits::DEFAULT
        };
        let requirements = [
            reflected_texture_binding(0, 0),
            reflected_texture_binding(1, 0),
        ];

        assert_eq!(
            derive_bind_group_layouts(requirements, limits, &FeatureSet::default(), 1)
                .expect_err("aggregate sampled texture over-limit should reject auto layout"),
            "pipeline auto layout uses too many sampled textures for one shader stage"
        );
    }

    #[test]
    fn derive_bind_group_layouts_rejects_aggregate_fragment_storage_texture_over_limit() {
        let limits = Limits {
            max_storage_textures_per_shader_stage: 4,
            max_storage_textures_in_fragment_stage: 1,
            ..Limits::DEFAULT
        };
        let requirements = [
            reflected_storage_texture_binding(0, 0),
            reflected_storage_texture_binding(1, 0),
        ];

        assert_eq!(
            derive_bind_group_layouts(requirements, limits, &FeatureSet::default(), 1).expect_err(
                "aggregate fragment storage texture over-limit should reject auto layout"
            ),
            "pipeline auto layout uses too many storage textures in the fragment stage"
        );
    }

    #[test]
    fn derive_bind_group_layouts_accepts_aggregate_stage_counts_within_limits() {
        let requirements = [
            reflected_texture_binding(0, 0),
            reflected_storage_texture_binding(1, 0),
        ];
        let layouts = derive_bind_group_layouts(
            requirements,
            Limits {
                max_sampled_textures_per_shader_stage: 1,
                max_storage_textures_per_shader_stage: 1,
                max_storage_textures_in_fragment_stage: 1,
                ..Limits::DEFAULT
            },
            &FeatureSet::default(),
            1,
        )
        .expect("auto layout within aggregate stage limits should derive");

        assert_eq!(layouts.len(), 2);
        assert_eq!(layouts[0].entries().len(), 1);
        assert_eq!(layouts[1].entries().len(), 1);
    }

    #[cfg(feature = "gles")]
    #[test]
    fn select_compute_shader_source_generates_gles_glsl() {
        let device = noop_device();
        let wgsl = device.create_shader_module(ShaderModuleSource::Wgsl(
            "@compute @workgroup_size(2, 1, 1) fn cs() {}".to_owned(),
        ));

        let (source, entry, bindings) = select_compute_shader_source(
            HalBackend::Gles,
            &wgsl,
            "cs",
            &[],
            &[],
            false,
            0,
            true,
            Default::default(),
        )
        .expect("WGSL should generate GLES GLSL");

        let HalShaderSource::Glsl {
            source,
            stage: yawgpu_hal::HalShaderStage::Compute,
            combined_samplers,
            texture_metadata_slots,
            binding_remaps,
            texture_metadata_ubo_binding,
        } = source
        else {
            panic!("GLES should select compute GLSL");
        };
        assert_eq!(entry, "cs");
        assert!(bindings.is_empty());
        assert!(combined_samplers.is_empty());
        assert!(texture_metadata_slots.is_empty());
        assert!(binding_remaps.is_empty());
        assert_eq!(texture_metadata_ubo_binding, None);
        assert!(source.contains("#version 310 es"));
        assert!(source.contains("local_size_x = 2"));
    }

    #[test]
    fn select_compute_shader_source_metal_threads_invariant_attribute() {
        let device = noop_device();
        let module = device.create_shader_module(ShaderModuleSource::Wgsl(
            "@vertex fn vs() -> @invariant @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
             @compute @workgroup_size(1) fn cs() {}"
                .to_owned(),
        ));
        for _ in 0..2 {
            let (source, _, _) = select_compute_shader_source(
                HalBackend::Metal,
                &module,
                "cs",
                &[],
                &[],
                false,
                0,
                true,
                Default::default(),
            )
            .expect("generate compute MSL on Noop");
            assert!(matches!(
                source,
                HalShaderSource::MslWithBufferSizes {
                    has_invariant_attribute: false,
                    ..
                }
            ));
        }
    }

    /// Block 94 S2: a compute entry point using a user `var<immediate>`
    /// threads `HalMslImmediates` from Tint's reflection into
    /// `HalShaderSource::MslWithBufferSizes`. The block is the layout's
    /// reserved `user_immediate_size` plus the non-constant-zero word,
    /// rounded up to 16, and `frag_depth_clamp_offset` is always `None`.
    #[test]
    fn select_compute_shader_source_metal_threads_immediate_metadata_to_hal_shader_source() {
        let device = noop_device();
        let module = device.create_shader_module(ShaderModuleSource::Wgsl(
            r#"
requires immediate_address_space;

var<immediate> params : vec4f;

@compute @workgroup_size(1)
fn cs() {
  let v = params;
  _ = v;
}
"#
            .to_owned(),
        ));

        // `params` is a vec4f (16 bytes); the owning pipeline layout
        // reserves exactly that much user-immediate budget.
        let (source, entry, bindings) = select_compute_shader_source(
            HalBackend::Metal,
            &module,
            "cs",
            &[],
            &[],
            false,
            16,
            true,
            Default::default(),
        )
        .expect("compute pipeline with a user immediate should select Metal MSL");

        let HalShaderSource::MslWithBufferSizes { immediates, .. } = source else {
            panic!("Metal backend must select MslWithBufferSizes");
        };
        let immediates = immediates.expect("compute entry point references params");
        assert_eq!(immediates.user_size, 16);
        assert_eq!(immediates.block_size, 32);
        assert_eq!(immediates.frag_depth_clamp_offset, None);
        assert_eq!(immediates.buffer_sizes_offset, None);
        assert_eq!(entry, "tint_cs");
        assert!(bindings.is_empty());
    }

    #[test]
    fn select_compute_shader_source_metal_workaround_alone_delivers_immediates() {
        let device = noop_device();
        let module = device.create_shader_module(ShaderModuleSource::Wgsl(
            r#"
var<workgroup> sink: atomic<u32>;
@compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) i: u32) {
    atomicStore(&sink, i / 3u + i % 3u);
}
"#
            .to_owned(),
        ));
        for enabled in [false, true] {
            let mut flags = yawgpu_hal::HalShaderWorkarounds::default();
            flags.fix_u32_div_mod = enabled;
            let (source, _, bindings) = select_compute_shader_source(
                HalBackend::Metal,
                &module,
                "cs",
                &[],
                &[],
                false,
                0,
                true,
                flags,
            )
            .expect("generate compute MSL on Noop");
            assert!(bindings.is_empty());
            assert!(matches!(source,
                HalShaderSource::MslWithBufferSizes {
                    source, buffer_size_bindings, immediates, ..
                } if buffer_size_bindings.is_empty()
                    && msl_division_reads_immediate_zero(&source) == enabled
                    && immediates.is_some() == enabled
                    && immediates.is_none_or(|block| block.user_size == 0
                        && block.block_size > 0 && block.buffer_sizes_offset.is_none()
                        && block.frag_depth_clamp_offset.is_none())
            ));
        }
    }

    /// Block 118 R4: a sizes-only compute stage still gets an immediate
    /// block, with the sizes after the non-constant-zero word.
    #[test]
    fn select_compute_shader_source_metal_sizes_only_stage_gets_immediate_block() {
        let device = noop_device();
        let module = device.create_shader_module(ShaderModuleSource::Wgsl(
            r#"
struct Data { values: array<u32> }
@group(0) @binding(0) var<storage, read_write> data: Data;

@compute @workgroup_size(1)
fn cs() {
  data.values[0] = arrayLength(&data.values);
}
"#
            .to_owned(),
        ));

        let (source, ..) = select_compute_shader_source(
            HalBackend::Metal,
            &module,
            "cs",
            &[],
            &[],
            false,
            0,
            true,
            Default::default(),
        )
        .expect("compute pipeline should select Metal MSL");

        let HalShaderSource::MslWithBufferSizes {
            buffer_size_bindings,
            immediates,
            ..
        } = source
        else {
            panic!("Metal backend must select MslWithBufferSizes");
        };
        let immediates = immediates.expect("a stage with buffer sizes needs the block");
        assert_eq!(buffer_size_bindings.len(), 1);
        assert_eq!(immediates.user_size, 0);
        assert_eq!(immediates.buffer_sizes_offset, Some(4));
        assert_eq!(immediates.block_size, 16);
    }

    /// Block 94 S3 Vulkan counterpart of the Metal threading test above: a
    /// compute entry point using a user `var<immediate>` generates SPIR-V
    /// with the layout's user-immediate budget threaded through (Tint lowers
    /// the immediate to the push-constant block; the Vulkan HAL sizes the
    /// `VkPushConstantRange` from the same budget at pipeline creation).
    #[test]
    fn select_compute_shader_source_vulkan_generates_spirv_with_user_immediate() {
        let device = noop_device();
        let module = device.create_shader_module(ShaderModuleSource::Wgsl(
            r#"
requires immediate_address_space;

var<immediate> params : vec4f;

@compute @workgroup_size(1)
fn cs() {
  let v = params;
  _ = v;
}
"#
            .to_owned(),
        ));

        let (source, entry, bindings) = select_compute_shader_source(
            HalBackend::Vulkan,
            &module,
            "cs",
            &[],
            &[],
            false,
            16,
            true,
            Default::default(),
        )
        .expect("compute pipeline with a user immediate should select Vulkan SPIR-V");

        let HalShaderSource::SpirV(words) = source else {
            panic!("Vulkan backend must select SpirV");
        };
        assert_eq!(words.first().copied(), Some(0x0723_0203));
        assert_eq!(entry, "cs");
        assert!(bindings.is_empty());
    }

    #[test]
    fn vulkan_external_texture_numbering_and_requests_follow_layouts() {
        let device = noop_device();
        for (entries, expected) in [
            (vec![], vec![]),
            (vec![ext_entry(7, SHADER_STAGE_COMPUTE)], vec![(7, (8, 9))]),
            (
                vec![
                    ext_entry(1, SHADER_STAGE_COMPUTE),
                    buf_entry(9, SHADER_STAGE_COMPUTE),
                ],
                vec![(1, (10, 11))],
            ),
            (
                vec![
                    ext_entry(6, SHADER_STAGE_COMPUTE),
                    buf_entry(12, SHADER_STAGE_COMPUTE),
                    ext_entry(2, SHADER_STAGE_COMPUTE),
                ],
                vec![(2, (13, 14)), (6, (15, 16))],
            ),
        ] {
            assert_eq!(
                vulkan_external_texture_expansion(&entries).unwrap(),
                expected.into_iter().collect()
            );
        }
        assert!(
            vulkan_external_texture_expansion(&[ext_entry(u32::MAX, SHADER_STAGE_COMPUTE)])
                .is_err()
        );
        let layouts = [
            make_layout(&device, vec![ext_entry(5, SHADER_STAGE_COMPUTE)]),
            make_layout(
                &device,
                vec![
                    buf_entry(10, SHADER_STAGE_COMPUTE),
                    ext_entry(2, SHADER_STAGE_COMPUTE),
                    ext_entry(7, SHADER_STAGE_COMPUTE),
                ],
            ),
        ];
        let bindings = metal_buffer_binding_map(&layouts, false);
        let remaps = vulkan_external_texture_remaps(&bindings).unwrap();
        assert_eq!(
            remaps,
            vec![
                yawgpu_tint::ExternalTextureRemap {
                    group: 0,
                    binding: 5,
                    dst_group: 0,
                    plane0_slot: 5,
                    plane1_slot: 6,
                    params_slot: 7
                },
                yawgpu_tint::ExternalTextureRemap {
                    group: 1,
                    binding: 2,
                    dst_group: 1,
                    plane0_slot: 2,
                    plane1_slot: 11,
                    params_slot: 12
                },
                yawgpu_tint::ExternalTextureRemap {
                    group: 1,
                    binding: 7,
                    dst_group: 1,
                    plane0_slot: 7,
                    plane1_slot: 13,
                    params_slot: 14
                },
            ]
        );
        let descriptors = hal_vulkan_descriptor_bindings(&bindings);
        assert_eq!(descriptors.len(), 10);
        for remap in remaps {
            for (binding, kind) in [
                (remap.plane0_slot, HalDescriptorBindingKind::Texture),
                (remap.plane1_slot, HalDescriptorBindingKind::Texture),
                (
                    remap.params_slot,
                    HalDescriptorBindingKind::Buffer(HalBufferBindingKind::Uniform),
                ),
            ] {
                assert!(descriptors.iter().any(|d| d.group == remap.dst_group
                    && d.binding == binding
                    && matches!(
                        (d.kind, kind),
                        (
                            HalDescriptorBindingKind::Texture,
                            HalDescriptorBindingKind::Texture
                        ) | (
                            HalDescriptorBindingKind::Buffer(HalBufferBindingKind::Uniform),
                            HalDescriptorBindingKind::Buffer(HalBufferBindingKind::Uniform)
                        )
                    )));
            }
        }
        let mut missing = bindings.clone();
        missing[0].vulkan_external_bindings = None;
        assert!(vulkan_external_texture_remaps(&missing).is_err());
    }

    #[test]
    fn select_compute_shader_source_supports_external_texture_on_vulkan() {
        let device = noop_device();
        let wgsl = device.create_shader_module(ShaderModuleSource::Wgsl(
            r#"
@group(1) @binding(3) var tex: texture_external;
var<workgroup> sink: vec4f;
@compute @workgroup_size(1) fn cs() { sink = textureLoad(tex, vec2u(0)); }
"#
            .to_owned(),
        ));
        let external = [MetalBufferBinding {
            vulkan_external_bindings: Some((4, 5)),
            group: 1,
            binding: 3,
            metal_index: 0,
            ext_params_buffer_slot: Some(1),
            ext_params_vertex_buffer_slot: None,
            ext_params_fragment_buffer_slot: Some(1),
            vertex_metal_index: None,
            fragment_metal_index: None,
            kind: MetalBindingKind::ExternalTexture,
        }];
        let selection = select_compute_shader_source(
            HalBackend::Vulkan,
            &wgsl,
            "cs",
            &[],
            &external,
            false,
            0,
            true,
            Default::default(),
        )
        .expect("Vulkan expands external textures");
        assert_eq!(selection.2.len(), 3);
        assert!(
            matches!(selection.0, HalShaderSource::SpirV(ref words) if words[0] == 0x0723_0203)
        );
    }

    #[test]
    fn shader_layout_binding_kind_compatibility_follows_webgpu_rules() {
        // F-061 sample-type rule: a float layout (filterable/unfilterable) accepts
        // either float shader type; other types are exact.
        assert!(sample_types_compatible(
            TextureSampleType::Float,
            TextureSampleType::UnfilterableFloat
        ));
        assert!(sample_types_compatible(
            TextureSampleType::UnfilterableFloat,
            TextureSampleType::Float
        ));
        assert!(!sample_types_compatible(
            TextureSampleType::Float,
            TextureSampleType::Depth
        ));
        assert!(sample_types_compatible(
            TextureSampleType::Depth,
            TextureSampleType::Depth
        ));
        assert!(!sample_types_compatible(
            TextureSampleType::Uint,
            TextureSampleType::Sint
        ));

        // Access rule: a read-write layout accepts read-write or write-only.
        assert!(storage_accesses_compatible(
            StorageTextureAccess::ReadWrite,
            StorageTextureAccess::WriteOnly
        ));
        assert!(storage_accesses_compatible(
            StorageTextureAccess::ReadWrite,
            StorageTextureAccess::ReadWrite
        ));
        assert!(!storage_accesses_compatible(
            StorageTextureAccess::ReadOnly,
            StorageTextureAccess::WriteOnly
        ));
        assert!(!storage_accesses_compatible(
            StorageTextureAccess::WriteOnly,
            StorageTextureAccess::ReadWrite
        ));

        // Sampler rule: same type, or neither is comparison.
        assert!(sampler_types_compatible(
            SamplerBindingType::Filtering,
            SamplerBindingType::NonFiltering
        ));
        assert!(sampler_types_compatible(
            SamplerBindingType::Comparison,
            SamplerBindingType::Comparison
        ));
        assert!(!sampler_types_compatible(
            SamplerBindingType::Comparison,
            SamplerBindingType::Filtering
        ));
        assert!(!sampler_types_compatible(
            SamplerBindingType::Filtering,
            SamplerBindingType::Comparison
        ));
    }

    #[cfg(feature = "tiled")]
    #[test]
    fn input_attachment_compat_ignores_multisampled_and_checks_sample_type() {
        // The shader-reflected `multisampled` for an input attachment is always
        // `false` under Tint, so the compat check must ignore `multisampled` and
        // compare only `sample_type`. C-1 owns the sample-count consistency.
        let ia = |sample_type, multisampled| BindingLayoutKind::InputAttachment {
            sample_type,
            multisampled,
        };

        // Reflection (Float, false) vs explicit layout (Float, true) — compatible.
        assert!(shader_binding_layout_kinds_compatible(
            ia(TextureSampleType::Float, false),
            ia(TextureSampleType::Float, true),
        ));
        // And the reverse.
        assert!(shader_binding_layout_kinds_compatible(
            ia(TextureSampleType::Float, true),
            ia(TextureSampleType::Float, false),
        ));
        // Matching sample types are compatible regardless of the two flags.
        for (a, b) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(shader_binding_layout_kinds_compatible(
                ia(TextureSampleType::Uint, a),
                ia(TextureSampleType::Uint, b),
            ));
        }
        // Incompatible only on sample type (shader Float vs layout Sint).
        assert!(!shader_binding_layout_kinds_compatible(
            ia(TextureSampleType::Float, false),
            ia(TextureSampleType::Sint, true),
        ));
    }

    /// Build a minimal single-group layout with one entry per kind descriptor.
    fn make_layout(
        _device: &crate::device::Device,
        entries: Vec<BindGroupLayoutEntry>,
    ) -> Arc<BindGroupLayout> {
        Arc::new(BindGroupLayout::new(entries, false, true))
    }

    fn buf_entry(binding: u32, vis: u64) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: vis,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: 0,
            }),
        }
    }

    fn tex_entry(binding: u32, vis: u64) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: vis,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Texture {
                sample_type: TextureSampleType::Float,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            }),
        }
    }

    fn smp_entry(binding: u32, vis: u64) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: vis,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Sampler {
                ty: SamplerBindingType::Filtering,
            }),
        }
    }

    fn ext_entry(binding: u32, vis: u64) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: vis,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::ExternalTexture),
        }
    }

    #[test]
    fn metal_binding_map_per_kind_counters_are_independent() {
        // Layout: buffer@0, texture@1, sampler@2, texture@3, sampler@4
        // Expected: buffer-space: buf@0→0; texture-space: tex@1→0, tex@3→1;
        //           sampler-space: smp@2→0, smp@4→1.
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                buf_entry(0, SHADER_STAGE_COMPUTE),
                tex_entry(1, SHADER_STAGE_COMPUTE),
                smp_entry(2, SHADER_STAGE_COMPUTE),
                tex_entry(3, SHADER_STAGE_COMPUTE),
                smp_entry(4, SHADER_STAGE_COMPUTE),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], false);

        // Find each binding by kind and slot.
        let buf = bindings.iter().find(|b| b.binding == 0).unwrap();
        let tex0 = bindings.iter().find(|b| b.binding == 1).unwrap();
        let smp0 = bindings.iter().find(|b| b.binding == 2).unwrap();
        let tex1 = bindings.iter().find(|b| b.binding == 3).unwrap();
        let smp1 = bindings.iter().find(|b| b.binding == 4).unwrap();

        assert_eq!(buf.metal_index, 0, "buffer slot");
        assert_eq!(tex0.metal_index, 0, "first texture slot");
        assert_eq!(smp0.metal_index, 0, "first sampler slot");
        assert_eq!(tex1.metal_index, 1, "second texture slot");
        assert_eq!(smp1.metal_index, 1, "second sampler slot");
    }

    #[test]
    fn metal_binding_map_external_texture_consumes_two_texture_and_one_buffer_slot() {
        // ExternalTexture occupies 2 consecutive texture slots + 1 buffer slot.
        // A plain buffer after it should start at buffer slot 1 (not 0).
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                ext_entry(0, SHADER_STAGE_COMPUTE),
                buf_entry(1, SHADER_STAGE_COMPUTE),
                tex_entry(2, SHADER_STAGE_COMPUTE),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], false);

        let ext = bindings.iter().find(|b| b.binding == 0).unwrap();
        let buf = bindings.iter().find(|b| b.binding == 1).unwrap();
        let tex = bindings.iter().find(|b| b.binding == 2).unwrap();

        // ExternalTexture: texture-space base slot 0, params buffer slot 0.
        assert_eq!(ext.metal_index, 0, "ext texture base slot");
        assert_eq!(
            ext.ext_params_buffer_slot,
            Some(0),
            "ext params buffer slot"
        );
        // The plain buffer follows in buffer-space: slot 1 (after the ext params slot).
        assert_eq!(buf.metal_index, 1, "buffer after external texture");
        // The plain texture follows in texture-space: slot 2 (after plane0/plane1).
        assert_eq!(tex.metal_index, 2, "texture after external texture");
    }

    #[test]
    fn metal_binding_map_external_texture_keeps_render_stage_slots_distinct() {
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                tex_entry(0, SHADER_STAGE_FRAGMENT),
                buf_entry(1, SHADER_STAGE_VERTEX),
                ext_entry(2, SHADER_STAGE_VERTEX | SHADER_STAGE_FRAGMENT),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], true);

        let ext = bindings.iter().find(|b| b.binding == 2).unwrap();

        assert_eq!(ext.vertex_metal_index, Some(0), "vertex plane0 slot");
        assert_eq!(ext.fragment_metal_index, Some(1), "fragment plane0 slot");
        assert_eq!(
            ext.ext_params_vertex_buffer_slot,
            Some(1),
            "vertex params slot"
        );
        assert_eq!(
            ext.ext_params_fragment_buffer_slot,
            Some(0),
            "fragment params slot"
        );
        assert_eq!(
            ext.ext_params_buffer_slot,
            Some(1),
            "flat fallback slot prefers vertex"
        );
    }

    #[test]
    fn metal_binding_map_per_stage_indices_are_independent_for_render_pipelines() {
        // Render layout:
        //   binding 0 — VERTEX only (buffer)
        //   binding 1 — FRAGMENT only (texture)
        //   binding 2 — BOTH (sampler)
        // Expected:
        //   binding 0: vertex_metal_index=Some(0), fragment_metal_index=None
        //   binding 1: vertex_metal_index=None, fragment_metal_index=Some(0)
        //   binding 2 (sampler): vertex_metal_index=Some(0), fragment_metal_index=Some(0)
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                buf_entry(0, SHADER_STAGE_VERTEX),
                tex_entry(1, SHADER_STAGE_FRAGMENT),
                smp_entry(2, SHADER_STAGE_VERTEX | SHADER_STAGE_FRAGMENT),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], true);

        let buf = bindings.iter().find(|b| b.binding == 0).unwrap();
        let tex = bindings.iter().find(|b| b.binding == 1).unwrap();
        let smp = bindings.iter().find(|b| b.binding == 2).unwrap();

        // VERTEX-only buffer.
        assert_eq!(buf.vertex_metal_index, Some(0));
        assert_eq!(buf.fragment_metal_index, None);

        // FRAGMENT-only texture.
        assert_eq!(tex.vertex_metal_index, None);
        assert_eq!(tex.fragment_metal_index, Some(0));

        // BOTH sampler — each stage has its own independent counter starting at 0.
        assert_eq!(smp.vertex_metal_index, Some(0));
        assert_eq!(smp.fragment_metal_index, Some(0));
    }

    #[test]
    fn metal_vertex_buffer_start_slot_equals_vertex_stage_buffer_count() {
        use crate::render_pipeline::metal_vertex_buffer_binding_map;
        // Two VERTEX-visible buffers → vertex buffer start slot must be 2.
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                buf_entry(0, SHADER_STAGE_VERTEX),
                buf_entry(1, SHADER_STAGE_VERTEX),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], true);
        let vb_bindings = metal_vertex_buffer_binding_map(
            &[crate::VertexBufferLayout {
                used: true,
                array_stride: 4,
                step_mode: crate::VertexStepMode::Vertex,
                attributes: Vec::new(),
            }],
            &bindings,
        );
        // The one vertex buffer should start at Metal buffer slot 2.
        assert_eq!(vb_bindings[0].metal_index, 2);
    }

    #[test]
    fn validate_metal_slot_ranges_rejects_sampler_past_limit() {
        // Build 16 sampler bindings (slots 0-15) — last one is slot 15 which is
        // still in range.  The 17th would be slot 16 which must be rejected.
        let device = noop_device();
        let entries: Vec<_> = (0..17)
            .map(|i| smp_entry(i, SHADER_STAGE_COMPUTE))
            .collect();
        let layout = make_layout(&device, entries);
        let bindings = metal_buffer_binding_map(&[layout], false);

        let result = validate_metal_slot_ranges(&bindings);
        assert!(
            result.is_err(),
            "slot 16 must exceed the sampler limit of 15"
        );
        let msg = result.unwrap_err();
        assert!(
            msg.contains("sampler slot"),
            "error mentions sampler: {msg}"
        );
    }

    #[test]
    fn validate_metal_slot_ranges_accepts_valid_layout() {
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                buf_entry(0, SHADER_STAGE_COMPUTE),
                tex_entry(1, SHADER_STAGE_COMPUTE),
                smp_entry(2, SHADER_STAGE_COMPUTE),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], false);
        assert_eq!(validate_metal_slot_ranges(&bindings), Ok(()));
    }

    #[test]
    fn metal_compute_slots_ignore_render_visibility() {
        let device = noop_device();
        let layout = make_layout(
            &device,
            vec![
                buf_entry(1, SHADER_STAGE_COMPUTE | SHADER_STAGE_FRAGMENT),
                buf_entry(0, SHADER_STAGE_COMPUTE),
            ],
        );
        let compute = metal_buffer_binding_map(&[Arc::clone(&layout)], false);
        assert_eq!(
            compute
                .iter()
                .map(|b| (b.binding, b.metal_index))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, 1)]
        );
        let render = metal_buffer_binding_map(&[layout], true);
        assert_eq!(render.len(), 1);
        assert_eq!(render[0].binding, 1);
        assert_eq!(render[0].fragment_metal_index, Some(0));
        assert_eq!(render[0].vertex_metal_index, None);
        let tint = msl_resource_bindings(&compute);
        assert_eq!(
            tint.iter()
                .map(|binding| binding.metal_index)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn metal_render_map_omits_invisible_entries_without_consuming_slots() {
        let device = noop_device();
        let visible = SHADER_STAGE_VERTEX | SHADER_STAGE_FRAGMENT;
        let layout = make_layout(
            &device,
            vec![
                buf_entry(0, SHADER_STAGE_COMPUTE),
                tex_entry(1, SHADER_STAGE_COMPUTE),
                smp_entry(2, SHADER_STAGE_COMPUTE),
                ext_entry(3, SHADER_STAGE_COMPUTE),
                buf_entry(4, visible),
                tex_entry(5, visible),
                smp_entry(6, visible),
                ext_entry(7, visible),
                buf_entry(8, 0),
                tex_entry(9, 0),
                smp_entry(10, 0),
                ext_entry(11, 0),
                buf_entry(12, visible),
                tex_entry(13, visible),
                smp_entry(14, visible),
            ],
        );
        let bindings = metal_buffer_binding_map(&[layout], true);
        assert_eq!(
            bindings.iter().map(|b| b.binding).collect::<Vec<_>>(),
            vec![4, 5, 6, 7, 12, 13, 14]
        );
        for (binding, slot) in bindings.iter().zip([0, 0, 0, 1, 2, 3, 1]) {
            assert_eq!(binding.vertex_metal_index, Some(slot));
            assert_eq!(binding.fragment_metal_index, Some(slot));
        }
        assert_eq!(bindings[3].ext_params_vertex_buffer_slot, Some(1));
        assert_eq!(bindings[3].ext_params_fragment_buffer_slot, Some(1));
        for vertex in [false, true] {
            let projected = crate::render_pipeline::msl_stage_resource_bindings(&bindings, vertex);
            assert_eq!(projected.len(), bindings.len());
            assert_eq!(
                projected.iter().map(|b| b.metal_index).collect::<Vec<_>>(),
                vec![0, 0, 0, 1, 2, 3, 1]
            );
        }
    }

    #[test]
    fn msl_render_projection_does_not_fall_back_to_compute_slots() {
        let device = noop_device();
        let layout = make_layout(&device, vec![buf_entry(0, SHADER_STAGE_COMPUTE)]);
        let bindings = metal_buffer_binding_map(&[layout], false);
        assert_eq!(bindings[0].metal_index, 0);
        for vertex in [false, true] {
            assert!(
                crate::render_pipeline::msl_stage_resource_bindings(&bindings, vertex).is_empty()
            );
        }
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn msl_workgroup_limits_apply_at_pipeline_creation() {
        let device = noop_device();
        let limits = device.limits();
        for (size, expected) in [
            (
                [limits.max_compute_workgroup_size_x + 1, 1, 1],
                "compute workgroup x size exceeds the device limit",
            ),
            (
                [1, limits.max_compute_workgroup_size_y + 1, 1],
                "compute workgroup y size exceeds the device limit",
            ),
            (
                [1, 1, limits.max_compute_workgroup_size_z + 1],
                "compute workgroup z size exceeds the device limit",
            ),
            (
                [limits.max_compute_workgroup_size_x, 2, 1],
                "compute workgroup invocation count exceeds the device limit",
            ),
        ] {
            let module = msl_passthrough_module(&device, vec![msl_compute_entry("cs", size)]);
            let descriptor = msl_passthrough_descriptor(
                module,
                ComputePipelineLayout::Explicit(empty_pipeline_layout(&device)),
            );
            device.push_error_scope(ErrorFilter::Validation);
            assert!(device.create_compute_pipeline(descriptor).is_error());
            assert_eq!(device.pop_error_scope().unwrap().unwrap().message, expected);
        }
        let limits = Limits {
            max_compute_workgroup_size_x: u32::MAX,
            max_compute_workgroup_size_y: u32::MAX,
            max_compute_workgroup_size_z: u32::MAX,
            ..limits
        };
        assert_eq!(
            validate_compute_workgroup_size([u32::MAX; 3], limits).unwrap_err(),
            "compute workgroup invocation count overflows"
        );
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn native_compute_layout_restrictions_are_validation_errors() {
        let device = noop_device();
        let external = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![Arc::new(BindGroupLayout::new(
                vec![ext_entry(0, SHADER_STAGE_COMPUTE)],
                false,
                false,
            ))],
            immediate_size: 0,
            error: None,
        }));
        let immediate = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: Vec::new(),
            immediate_size: 4,
            error: None,
        }));
        assert_eq!(validate_passthrough_layout(&external, false), Ok(()));
        assert_eq!(validate_passthrough_layout(&immediate, true), Ok(()));
        for (spirv, layout, expected) in [
            (
                true,
                external,
                "SPIR-V passthrough does not support external texture bindings",
            ),
            (
                false,
                immediate,
                "MSL passthrough does not support immediates",
            ),
        ] {
            let module = if spirv {
                spirv_passthrough_module(&device)
            } else {
                msl_passthrough_module(&device, vec![msl_compute_entry("cs", [1; 3])])
            };
            let descriptor =
                spirv_passthrough_descriptor(module, ComputePipelineLayout::Explicit(layout));
            device.push_error_scope(ErrorFilter::Validation);
            assert!(device.create_compute_pipeline(descriptor).is_error());
            let error = device.pop_error_scope().unwrap().unwrap();
            assert_eq!(error.kind, crate::ErrorKind::Validation);
            assert_eq!(error.message, expected);
        }
    }

    #[cfg(feature = "shader-passthrough")]
    fn spirv_passthrough_module(device: &Device) -> Arc<ShaderModule> {
        Arc::new(
            device.create_shader_module(ShaderModuleSource::SpirvPassthrough(valid_spirv_words())),
        )
    }

    #[cfg(feature = "shader-passthrough")]
    fn msl_passthrough_module(device: &Device, entries: Vec<MslEntryPoint>) -> Arc<ShaderModule> {
        Arc::new(
            device.create_shader_module(ShaderModuleSource::MslPassthrough {
                source: "kernel void cs() {}".to_owned(),
                entries,
            }),
        )
    }

    #[cfg(feature = "shader-passthrough")]
    fn msl_compute_entry(name: &str, workgroup_size: [u32; 3]) -> MslEntryPoint {
        MslEntryPoint {
            name: name.to_owned(),
            stage: ShaderStage::Compute,
            workgroup_size,
        }
    }

    #[cfg(feature = "shader-passthrough")]
    fn empty_pipeline_layout(device: &Device) -> Arc<PipelineLayout> {
        Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: Vec::new(),
            immediate_size: 0,
            error: None,
        }))
    }

    #[cfg(feature = "shader-passthrough")]
    fn spirv_passthrough_descriptor(
        shader_module: Arc<ShaderModule>,
        layout: ComputePipelineLayout,
    ) -> ComputePipelineDescriptor {
        ComputePipelineDescriptor {
            layout,
            shader_module,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        }
    }

    #[cfg(feature = "shader-passthrough")]
    fn msl_passthrough_descriptor(
        shader_module: Arc<ShaderModule>,
        layout: ComputePipelineLayout,
    ) -> ComputePipelineDescriptor {
        ComputePipelineDescriptor {
            layout,
            shader_module,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        }
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn spirv_passthrough_compute_pipeline_builds_on_noop_with_explicit_layout() {
        let device = noop_device();
        let module = spirv_passthrough_module(&device);
        let layout = empty_pipeline_layout(&device);

        let pipeline = device.create_compute_pipeline(spirv_passthrough_descriptor(
            module,
            ComputePipelineLayout::Explicit(layout),
        ));

        assert!(!pipeline.is_error());
        assert_eq!(pipeline.entry_name(), "cs");
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn resolve_spirv_passthrough_compute_pipeline_uses_explicit_layout_and_placeholder_workgroup() {
        let device = noop_device();
        let module = spirv_passthrough_module(&device);
        let layout = empty_pipeline_layout(&device);
        let descriptor = spirv_passthrough_descriptor(
            module,
            ComputePipelineLayout::Explicit(Arc::clone(&layout)),
        );

        let (entry, bindings, workgroup, layouts, immediate_written) =
            resolve_spirv_passthrough_compute_pipeline_descriptor(&descriptor)
                .expect("SPIR-V passthrough resolve");

        assert_eq!(entry, "cs");
        assert!(bindings.is_empty());
        assert_eq!(immediate_written, 0);
        assert_eq!(
            workgroup,
            Some(ResolvedComputeWorkgroup {
                size: [1, 1, 1],
                storage_size: 0,
                subgroup_size: None,
                require_full_subgroups: false,
            })
        );
        assert_eq!(layouts.len(), layout.bind_group_layouts().len());
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn select_compute_shader_source_rejects_spirv_passthrough_on_metal() {
        let device = noop_device();
        let module = spirv_passthrough_module(&device);

        let err = select_compute_shader_source(
            HalBackend::Metal,
            &module,
            "cs",
            &[],
            &[],
            false,
            0,
            true,
            Default::default(),
        )
        .expect_err("SPIR-V passthrough must reject Metal");

        assert_eq!(err, "SPIR-V passthrough shader requires the Vulkan backend");
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn select_compute_shader_source_uses_spirv_passthrough_on_vulkan() {
        let device = noop_device();
        let module = spirv_passthrough_module(&device);
        let layout = make_layout(&device, vec![buf_entry(7, SHADER_STAGE_COMPUTE)]);
        let metal_bindings = metal_buffer_binding_map(&[layout], false);

        let (source, entry, descriptor_bindings) = select_compute_shader_source(
            HalBackend::Vulkan,
            &module,
            "cs",
            &[],
            &metal_bindings,
            false,
            0,
            true,
            Default::default(),
        )
        .expect("SPIR-V passthrough should select Vulkan source");

        let HalShaderSource::SpirV(words) = source else {
            panic!("Vulkan should select SPIR-V passthrough words");
        };
        assert_eq!(words, valid_spirv_words());
        assert_eq!(entry, "cs");
        assert_eq!(descriptor_bindings.len(), 1);
        assert_eq!(descriptor_bindings[0].group, 0);
        assert_eq!(descriptor_bindings[0].binding, 7);
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn spirv_passthrough_compute_pipeline_rejects_auto_layout() {
        let device = noop_device();
        let module = spirv_passthrough_module(&device);

        let err = resolve_compute_pipeline_descriptor_for_source(
            &spirv_passthrough_descriptor(module, ComputePipelineLayout::Auto),
            device.limits(),
            &FeatureSet::default(),
            &device.inner.subgroups,
            1,
        )
        .expect_err("auto layout should fail");

        assert_eq!(
            err,
            "shader passthrough requires an explicit pipeline layout"
        );
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn spirv_passthrough_compute_pipeline_rejects_pipeline_constants() {
        let device = noop_device();
        let module = spirv_passthrough_module(&device);
        let layout = ComputePipelineLayout::Explicit(empty_pipeline_layout(&device));
        let mut descriptor = spirv_passthrough_descriptor(module, layout);
        descriptor.constants.push(PipelineConstant {
            key: "x".to_owned(),
            value: 1.0,
        });

        let err = resolve_compute_pipeline_descriptor_for_source(
            &descriptor,
            device.limits(),
            &FeatureSet::default(),
            &device.inner.subgroups,
            1,
        )
        .expect_err("constants should fail");

        assert_eq!(
            err,
            "pipeline-overridable constants are not supported with shader passthrough"
        );
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn msl_passthrough_compute_pipeline_builds_on_noop_with_explicit_layout() {
        let device = noop_device();
        let module = msl_passthrough_module(&device, vec![msl_compute_entry("cs", [4, 1, 1])]);
        let layout = empty_pipeline_layout(&device);

        let pipeline = device.create_compute_pipeline(msl_passthrough_descriptor(
            module,
            ComputePipelineLayout::Explicit(layout),
        ));

        assert!(!pipeline.is_error());
        assert_eq!(pipeline.entry_name(), "cs");
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn select_compute_shader_source_rejects_msl_passthrough_on_vulkan() {
        let device = noop_device();
        let module = msl_passthrough_module(&device, vec![msl_compute_entry("cs", [1, 1, 1])]);

        let err = select_compute_shader_source(
            HalBackend::Vulkan,
            &module,
            "cs",
            &[],
            &[],
            false,
            0,
            true,
            Default::default(),
        )
        .expect_err("MSL passthrough must reject Vulkan");

        assert_eq!(err, "MSL passthrough shader requires the Metal backend");
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn msl_passthrough_compute_pipeline_rejects_auto_layout() {
        let device = noop_device();
        let module = msl_passthrough_module(&device, vec![msl_compute_entry("cs", [1, 1, 1])]);

        let err = resolve_compute_pipeline_descriptor_for_source(
            &msl_passthrough_descriptor(module, ComputePipelineLayout::Auto),
            device.limits(),
            &FeatureSet::default(),
            &device.inner.subgroups,
            1,
        )
        .expect_err("auto layout should fail");

        assert_eq!(
            err,
            "shader passthrough requires an explicit pipeline layout"
        );
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn msl_passthrough_compute_pipeline_requires_matching_compute_workgroup() {
        let device = noop_device();
        let layout = ComputePipelineLayout::Explicit(empty_pipeline_layout(&device));
        let missing = msl_passthrough_module(
            &device,
            vec![MslEntryPoint {
                name: "vs".to_owned(),
                stage: ShaderStage::Vertex,
                workgroup_size: [0, 0, 0],
            }],
        );

        let err = resolve_compute_pipeline_descriptor_for_source(
            &msl_passthrough_descriptor(missing, layout.clone()),
            device.limits(),
            &FeatureSet::default(),
            &device.inner.subgroups,
            1,
        )
        .expect_err("missing compute metadata should fail");
        assert_eq!(
            err,
            "MSL passthrough compute entry point not found or missing workgroup size"
        );

        let zero = Arc::new(ShaderModule::new(
            ShaderModuleSourceKind::MslPassthrough {
                source: "kernel void cs() {}".to_owned(),
                entries: vec![msl_compute_entry("cs", [1, 0, 1])],
            },
            None,
        ));
        let err = resolve_compute_pipeline_descriptor_for_source(
            &msl_passthrough_descriptor(zero, layout),
            device.limits(),
            &FeatureSet::default(),
            &device.inner.subgroups,
            1,
        )
        .expect_err("zero workgroup metadata should fail");
        assert_eq!(
            err,
            "MSL passthrough compute entry point not found or missing workgroup size"
        );
    }

    #[cfg(feature = "shader-passthrough")]
    #[test]
    fn msl_passthrough_compute_pipeline_rejects_pipeline_constants() {
        let device = noop_device();
        let module = msl_passthrough_module(&device, vec![msl_compute_entry("cs", [1, 1, 1])]);
        let layout = ComputePipelineLayout::Explicit(empty_pipeline_layout(&device));
        let mut descriptor = msl_passthrough_descriptor(module, layout);
        descriptor.constants.push(PipelineConstant {
            key: "x".to_owned(),
            value: 1.0,
        });

        let err = resolve_compute_pipeline_descriptor_for_source(
            &descriptor,
            device.limits(),
            &FeatureSet::default(),
            &device.inner.subgroups,
            1,
        )
        .expect_err("constants should fail");

        assert_eq!(
            err,
            "pipeline-overridable constants are not supported with shader passthrough"
        );
    }

    // ---- Regression A (F-078): explicit two-group compute pipeline must not error ----

    fn storage_bgl_entry(binding: u32) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: SHADER_STAGE_COMPUTE,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Buffer {
                ty: BufferBindingType::Storage,
                has_dynamic_offset: false,
                min_binding_size: 0,
            }),
        }
    }

    fn uniform_bgl_entry(binding: u32) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: SHADER_STAGE_COMPUTE,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: 0,
            }),
        }
    }

    /// Regression A: explicit two-group compute pipeline (group 0 = storage buffer;
    /// group 1 = uniform + storage) must create without error on every backend
    /// including Noop.  This was broken by the d376a1b per-kind/per-stage binding-map
    /// rework when it misclassified a compute layout as a render layout (or vice
    /// versa), producing Metal slot validation failures even on Noop.
    #[test]
    fn explicit_two_group_compute_pipeline_creates_without_error() {
        // Shader matching the CTS `robust_access,linear_memory` shape exactly:
        // group(0) binding(0): storage read_write buffer
        // group(1) binding(0): uniform buffer (constants)
        // group(1) binding(1): storage read_write buffer (result)
        const WGSL: &str = "\
struct Constants { zero: u32 }\n\
struct Result { value: u32 }\n\
@group(0) @binding(0) var<storage, read_write> src: array<u32>;\n\
@group(1) @binding(0) var<uniform> constants: Constants;\n\
@group(1) @binding(1) var<storage, read_write> result: Result;\n\
@compute @workgroup_size(1)\n\
fn main() {\n\
  _ = constants.zero;\n\
  result.value = select(src[0], 0u, constants.zero == 0u);\n\
}\n";

        let device = noop_device();

        // BGL 0: one storage buffer binding with COMPUTE visibility.
        let bgl0 = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![storage_bgl_entry(0)],
            error: None,
        }));

        // BGL 1: uniform (binding 0) + storage read_write (binding 1), COMPUTE visibility.
        let bgl1 = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![uniform_bgl_entry(0), storage_bgl_entry(1)],
            error: None,
        }));

        let layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![Arc::clone(&bgl0), Arc::clone(&bgl1)],
            immediate_size: 0,
            error: None,
        }));

        let module =
            Arc::new(device.create_shader_module(ShaderModuleSource::Wgsl(WGSL.to_owned())));
        assert!(!module.is_error(), "shader module must compile");

        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(Arc::clone(&layout)),
            shader_module: Arc::clone(&module),
            entry_point: Some("main".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device.pop_error_scope().expect("scope should exist");
        assert!(!pipeline.is_error(), "pipeline must not be an error");
        assert_eq!(
            scoped, None,
            "no validation error expected for explicit two-group compute pipeline"
        );

        // Also verify the metal binding map assigns per-kind slots correctly:
        // Buffer indices must be sequential across groups (0, 1, 2).
        let bindings = pipeline.metal_bindings();
        let b00 = bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 0)
            .expect("group 0 binding 0 must be present");
        let b10 = bindings
            .iter()
            .find(|b| b.group == 1 && b.binding == 0)
            .expect("group 1 binding 0 must be present");
        let b11 = bindings
            .iter()
            .find(|b| b.group == 1 && b.binding == 1)
            .expect("group 1 binding 1 must be present");

        assert_eq!(b00.metal_index, 0, "group0/binding0 must be buffer slot 0");
        assert_eq!(b10.metal_index, 1, "group1/binding0 must be buffer slot 1");
        assert_eq!(b11.metal_index, 2, "group1/binding1 must be buffer slot 2");

        // All are compute-layout entries: per-stage indices must be None.
        assert_eq!(b00.vertex_metal_index, None);
        assert_eq!(b00.fragment_metal_index, None);
        assert_eq!(b10.vertex_metal_index, None);
        assert_eq!(b10.fragment_metal_index, None);
        assert_eq!(b11.vertex_metal_index, None);
        assert_eq!(b11.fragment_metal_index, None);
    }

    /// Regression A (empty-group variant): group 0 is EMPTY (no entries), group 1
    /// has uniform + storage.  The empty BGL is valid and must not cause an error.
    #[test]
    fn explicit_two_group_compute_pipeline_with_empty_group0_creates_without_error() {
        const WGSL: &str = "\
struct Constants { zero: u32 }\n\
struct Result { value: u32 }\n\
@group(1) @binding(0) var<uniform> constants: Constants;\n\
@group(1) @binding(1) var<storage, read_write> result: Result;\n\
@compute @workgroup_size(1)\n\
fn main() {\n\
  _ = constants.zero;\n\
  result.value = 0u;\n\
}\n";

        let device = noop_device();

        // BGL 0: intentionally empty.
        let bgl0 = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![],
            error: None,
        }));

        // BGL 1: uniform + storage.
        let bgl1 = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![uniform_bgl_entry(0), storage_bgl_entry(1)],
            error: None,
        }));

        let layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![Arc::clone(&bgl0), Arc::clone(&bgl1)],
            immediate_size: 0,
            error: None,
        }));

        let module =
            Arc::new(device.create_shader_module(ShaderModuleSource::Wgsl(WGSL.to_owned())));
        assert!(!module.is_error(), "shader module must compile");

        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(Arc::clone(&layout)),
            shader_module: Arc::clone(&module),
            entry_point: Some("main".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device.pop_error_scope().expect("scope should exist");
        assert!(
            !pipeline.is_error(),
            "pipeline with empty group 0 must not be an error"
        );
        assert_eq!(scoped, None, "no validation error expected");
    }

    // ---- F-080: unfilterable-float texture + filtering sampler must error ----
    //
    // CTS: api,validation,non_filterable_texture:non_filterable_texture_with_filtering_sampler
    //
    // The WGSL shader uses texture_2d<f32> (shader-reflected as Float) with
    // textureGather.  The explicit BGL declares the texture slot as
    // UnfilterableFloat.  The F-061 compat rule allows an UnfilterableFloat
    // layout to accept a Float shader binding — but the explicit
    // UnfilterableFloat combined with a Filtering sampler must still produce a
    // validation error.  Before the fix, the shader-Float early-exit in
    // validate_non_filterable_gather_bindings skipped the check, accepting the
    // invalid combination silently.

    /// Makes a BGL entry for a texture with the given sample type and visibility.
    fn tex_entry_with_sample_type(
        binding: u32,
        vis: u64,
        sample_type: TextureSampleType,
    ) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: vis,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Texture {
                sample_type,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            }),
        }
    }

    /// Makes a BGL entry for a sampler with the given type and visibility.
    fn smp_entry_with_type(binding: u32, vis: u64, ty: SamplerBindingType) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: vis,
            binding_array_size: 0,
            kind: Some(BindingLayoutKind::Sampler { ty }),
        }
    }

    /// WGSL for the CTS non_filterable_texture test: texture_2d<f32> at
    /// @group(0) @binding(0), sampler at @group(group_ndx) @binding(1),
    /// used together in textureGather — all from a compute entry point.
    fn non_filterable_wgsl(group_ndx: u32) -> String {
        format!(
            r"
@group(0) @binding(0) var t: texture_2d<f32>;
@group({group_ndx}) @binding(1) var s: sampler;

fn test() {{
  _ = textureGather(0, t, s, vec2f(0.0));
}}

@compute @workgroup_size(1) fn cs() {{ test(); }}
",
        )
    }

    /// Regression test (F-080): explicit BGL `UnfilterableFloat` texture + `Filtering`
    /// sampler in the same group must produce a validation error on compute pipeline
    /// creation.
    #[test]
    fn unfilterable_float_texture_with_filtering_sampler_rejects_compute_pipeline() {
        let device = noop_device();

        let vis = SHADER_STAGE_COMPUTE;
        let bgl = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![
                tex_entry_with_sample_type(0, vis, TextureSampleType::UnfilterableFloat),
                smp_entry_with_type(1, vis, SamplerBindingType::Filtering),
            ],
            error: None,
        }));
        let layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![Arc::clone(&bgl)],
            immediate_size: 0,
            error: None,
        }));
        let module =
            Arc::new(device.create_shader_module(ShaderModuleSource::Wgsl(non_filterable_wgsl(0))));
        assert!(!module.is_error(), "shader module must compile");

        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(layout),
            shader_module: module,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("unfilterable_float+filtering_sampler must produce a validation error (F-080)");
        assert!(pipeline.is_error());
        assert_eq!(
            scoped.message,
            "textureGather with a filtering sampler requires a filterable texture binding"
        );
    }

    /// Positive case (F-080): explicit BGL `Float` texture + `Filtering` sampler
    /// must succeed.
    #[test]
    fn filterable_float_texture_with_filtering_sampler_accepts_compute_pipeline() {
        let device = noop_device();

        let vis = SHADER_STAGE_COMPUTE;
        let bgl = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![
                tex_entry_with_sample_type(0, vis, TextureSampleType::Float),
                smp_entry_with_type(1, vis, SamplerBindingType::Filtering),
            ],
            error: None,
        }));
        let layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![Arc::clone(&bgl)],
            immediate_size: 0,
            error: None,
        }));
        let module =
            Arc::new(device.create_shader_module(ShaderModuleSource::Wgsl(non_filterable_wgsl(0))));
        assert!(!module.is_error(), "shader module must compile");

        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(layout),
            shader_module: module,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device.pop_error_scope().expect("scope should exist");
        assert!(!pipeline.is_error(), "Float+Filtering must succeed");
        assert_eq!(
            scoped, None,
            "no validation error expected for filterable Float"
        );
    }

    /// Cross-group variant (F-080, sameGroup=false): texture in group 0, sampler
    /// in group 1 — the rejection must still fire.
    #[test]
    fn unfilterable_float_texture_cross_group_filtering_sampler_rejects_compute_pipeline() {
        let device = noop_device();

        let vis = SHADER_STAGE_COMPUTE;
        let bgl0 = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![tex_entry_with_sample_type(
                0,
                vis,
                TextureSampleType::UnfilterableFloat,
            )],
            error: None,
        }));
        let bgl1 = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![smp_entry_with_type(1, vis, SamplerBindingType::Filtering)],
            error: None,
        }));
        let layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![Arc::clone(&bgl0), Arc::clone(&bgl1)],
            immediate_size: 0,
            error: None,
        }));
        // Sampler is at group 1, binding 1.
        let module =
            Arc::new(device.create_shader_module(ShaderModuleSource::Wgsl(non_filterable_wgsl(1))));
        assert!(!module.is_error(), "shader module must compile");

        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Explicit(layout),
            shader_module: module,
            entry_point: Some("cs".to_owned()),
            constants: Vec::new(),
            error: None,
        });
        let scoped = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("cross-group unfilterable+filtering must produce a validation error (F-080)");
        assert!(pipeline.is_error());
        assert_eq!(
            scoped.message,
            "textureGather with a filtering sampler requires a filterable texture binding"
        );
    }

    // --- Block 108: `subgroup-size-control` (`@subgroup_size`) ---------------

    const NOOP_SUBGROUP_SIZE_CONTROL_CAPS: HalSubgroupSizeControlCaps =
        HalSubgroupSizeControlCaps::new(4, 4, 64);

    fn subgroup_size_control_device() -> Device {
        noop_adapter()
            .create_device(None, &[Feature::SubgroupSizeControl], "", "")
            .expect("Noop adapter should create a subgroup-size-control device")
    }

    /// A device whose workgroup-size limits admit more than
    /// `maxComputeWorkgroupSubgroups · S` invocations, so rule 3 is reachable
    /// behind the (Dawn-ordered) workgroup limit checks.
    fn subgroup_size_control_device_with_large_workgroups() -> Device {
        let mut limits = Limits::DEFAULT;
        limits.max_compute_invocations_per_workgroup = 1024;
        limits.max_compute_workgroup_size_x = 1024;
        let features: FeatureSet = [Feature::SubgroupSizeControl, Feature::Subgroups]
            .into_iter()
            .collect();
        Device::from_hal_with_adapter_properties(
            hal_noop_device(),
            limits,
            features,
            "",
            "",
            1.0,
            AdapterSubgroupProperties {
                size_control: Some(NOOP_SUBGROUP_SIZE_CONTROL_CAPS),
                ..Default::default()
            },
        )
    }

    fn subgroup_size_wgsl(workgroup_size: &str, subgroup_size: &str) -> String {
        format!(
            "enable subgroups;\nenable subgroup_size_control;\n\
             override sg: u32 = 4;\n\
             @compute @workgroup_size({workgroup_size}) @subgroup_size({subgroup_size})\n\
             fn cs() {{ _ = sg; }}\n"
        )
    }

    fn subgroup_size_descriptor(
        device: &Device,
        wgsl: &str,
        constants: Vec<PipelineConstant>,
    ) -> ComputePipelineDescriptor {
        let module =
            Arc::new(device.create_shader_module(ShaderModuleSource::Wgsl(wgsl.to_owned())));
        assert!(!module.is_error(), "{:?}", module.diagnostic());
        ComputePipelineDescriptor {
            layout: ComputePipelineLayout::Auto,
            shader_module: module,
            entry_point: Some("cs".to_owned()),
            constants,
            error: None,
        }
    }

    /// Creates the pipeline through the error-dispatching (sync) path and
    /// returns the scoped validation message, if any.
    fn create_subgroup_size_pipeline(
        device: &Device,
        wgsl: &str,
        constants: Vec<PipelineConstant>,
    ) -> Option<String> {
        let descriptor = subgroup_size_descriptor(device, wgsl, constants);
        device.push_error_scope(ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(descriptor);
        let scoped = device.pop_error_scope().expect("scope should exist");
        assert_eq!(pipeline.is_error(), scoped.is_some());
        scoped.map(|error| error.message)
    }

    fn sg_constant(value: f64) -> Vec<PipelineConstant> {
        vec![PipelineConstant {
            key: "sg".to_owned(),
            value,
        }]
    }

    #[test]
    fn subgroup_matrix_workgroup_uses_maximum_only_without_an_explicit_size() {
        let range = Some((2, 4));
        assert!(validate_subgroup_matrix_workgroup(4, true, None, range).is_ok());
        assert!(validate_subgroup_matrix_workgroup(6, true, None, range).is_err());
        assert!(validate_subgroup_matrix_workgroup(6, false, None, range).is_ok());
        assert!(validate_subgroup_matrix_workgroup(6, true, Some(2), range).is_ok());
    }

    #[test]
    fn subgroup_matrix_types_match_their_operand_dimensions_and_component() {
        use yawgpu_tint::{
            SubgroupMatrixConfig, SubgroupMatrixDirection::*, SubgroupMatrixInfo,
            SubgroupMatrixType::*,
        };
        let supported = [HalSubgroupMatrixConfig::new(
            HalSubgroupMatrixComponentType::F16,
            HalSubgroupMatrixComponentType::F32,
            4,
            8,
            16,
        )];
        for (direction, component_type, m, n, k) in [
            (Left, F16, 4, 0, 16),
            (Right, F16, 0, 8, 16),
            (Result, F32, 4, 8, 0),
        ] {
            let config = SubgroupMatrixConfig {
                direction,
                component_type,
                m,
                n,
                k,
            };
            let check = |c| {
                validate_subgroup_matrix_configuration(
                    &SubgroupMatrixInfo {
                        configs: vec![c],
                        multiplies: vec![],
                    },
                    &supported,
                )
            };
            assert!(check(config).is_ok());
            assert!(check(SubgroupMatrixConfig {
                component_type: I32,
                ..config
            })
            .is_err());
            for changed in [
                SubgroupMatrixConfig { m: 32, ..config },
                SubgroupMatrixConfig { n: 32, ..config },
                SubgroupMatrixConfig { k: 32, ..config },
            ] {
                let unused = (direction == Left && changed.n == 32)
                    || (direction == Right && changed.m == 32)
                    || (direction == Result && changed.k == 32);
                assert_eq!(check(changed).is_ok(), unused, "{changed:?}");
            }
        }
    }

    #[test]
    fn subgroup_matrix_multiply_must_match_one_complete_configuration() {
        use yawgpu_tint::{SubgroupMatrixInfo, SubgroupMatrixMultiply, SubgroupMatrixType};
        use HalSubgroupMatrixComponentType::{F16, F32};
        let op = SubgroupMatrixMultiply {
            m: 4,
            n: 8,
            k: 16,
            input_type: SubgroupMatrixType::F16,
            output_type: SubgroupMatrixType::F32,
        };
        let usage = SubgroupMatrixInfo {
            configs: vec![],
            multiplies: vec![op],
        };
        let mixed = HalSubgroupMatrixConfig::new(F16, F32, 4, 8, 16);
        assert!(validate_subgroup_matrix_configuration(&usage, &[mixed]).is_ok());
        let error = validate_subgroup_matrix_configuration(
            &usage,
            &[
                HalSubgroupMatrixConfig::new(F16, F16, 4, 8, 16),
                HalSubgroupMatrixConfig::new(F32, F32, 4, 8, 16),
            ],
        )
        .unwrap_err();
        assert!(error.contains("F16 -> F32 (M=4, N=8, K=16)"), "{error}");
    }

    #[test]
    fn noop_compute_pipeline_validates_matrix_workgroups_types_and_shapes() {
        let device = noop_adapter()
            .create_device(None, &[Feature::ChromiumExperimentalSubgroupMatrix], "", "")
            .unwrap();
        for (x, ty, dim, expected_error) in [
            (4, "f32", 8, None),
            (6, "f32", 8, Some("workgroup_size.x (6)")),
            (4, "f32", 4, Some("F32 (M=4")),
            (4, "i32", 8, Some("I32 (M=8")),
        ] {
            let src = format!(
                "enable chromium_experimental_subgroup_matrix; enable subgroups;
                @compute @workgroup_size({x}) fn cs() {{
                  let left = subgroup_matrix_left<{ty},{dim},{dim}>();
                  let right = subgroup_matrix_right<{ty},{dim},{dim}>();
                  _ = subgroupMatrixMultiply<{ty}>(left, right);
                }}"
            );
            let error = create_subgroup_size_pipeline(&device, &src, vec![]);
            match expected_error {
                Some(message) => assert!(
                    error.as_deref().is_some_and(|e| e.contains(message)),
                    "{error:?}"
                ),
                None => assert_eq!(error, None),
            }
        }
        assert_eq!(
            create_subgroup_size_pipeline(
                &device,
                "@compute @workgroup_size(6) fn cs() {}",
                vec![]
            ),
            None
        );
    }

    #[test]
    fn subgroup_matrix_pipeline_validates_overridden_workgroup_size() {
        let device = noop_adapter()
            .create_device(None, &[Feature::ChromiumExperimentalSubgroupMatrix], "", "")
            .unwrap();
        let source = "enable chromium_experimental_subgroup_matrix; enable subgroups;
            override x: u32;
            @compute @workgroup_size(x) fn cs() {
                let left = subgroup_matrix_left<f32,8,8>();
                let right = subgroup_matrix_right<f32,8,8>();
                _ = subgroupMatrixMultiply<f32>(left, right);
            }";
        let create = |x| {
            create_subgroup_size_pipeline(
                &device,
                source,
                vec![PipelineConstant {
                    key: "x".to_owned(),
                    value: x,
                }],
            )
        };
        assert_eq!(
            create(6.0).as_deref(),
            Some("subgroup matrix workgroup_size.x (6) must be a multiple of the adapter's maximum subgroup size (4)")
        );
        assert_eq!(create(8.0), None);
    }

    #[test]
    fn subgroup_matrix_entry_point_requires_full_subgroups() {
        let device = noop_adapter()
            .create_device(None, &[Feature::ChromiumExperimentalSubgroupMatrix], "", "")
            .unwrap();
        let source = "enable chromium_experimental_subgroup_matrix; enable subgroups;
            @compute @workgroup_size(4) fn matrix() {
                let left = subgroup_matrix_left<f32,8,8>();
                let right = subgroup_matrix_right<f32,8,8>();
                _ = subgroupMatrixMultiply<f32>(left, right);
            }
            @compute @workgroup_size(4) fn plain() {}";
        for (entry, expected) in [("matrix", true), ("plain", false)] {
            let mut descriptor = subgroup_size_descriptor(&device, source, vec![]);
            descriptor.entry_point = Some(entry.into());
            let (_, _, workgroup, _, _) = resolve_compute_pipeline_descriptor(
                &descriptor,
                device.limits(),
                &device.features(),
                &device.inner.subgroups,
                1,
            )
            .unwrap();
            assert_eq!(workgroup.unwrap().require_full_subgroups, expected);
            assert!(!device.create_compute_pipeline(descriptor).is_error());
        }
    }

    #[test]
    fn validate_explicit_subgroup_size_passes_through_absent_attribute() {
        assert_eq!(
            validate_explicit_subgroup_size([6, 1, 1], None, None),
            Ok(None)
        );
        assert_eq!(
            validate_explicit_subgroup_size([6, 1, 1], None, Some(NOOP_SUBGROUP_SIZE_CONTROL_CAPS)),
            Ok(None)
        );
    }

    #[test]
    fn validate_explicit_subgroup_size_applies_rules_in_dawn_order() {
        let caps = Some(HalSubgroupSizeControlCaps::new(8, 32, 16));

        assert_eq!(
            validate_explicit_subgroup_size([64, 2, 1], Some(16), caps),
            Ok(Some(16))
        );
        // Rule 4 (power of two / non-zero) precedes rule 1.
        let err = validate_explicit_subgroup_size([7, 1, 1], Some(12), caps).unwrap_err();
        assert!(err.contains("must be a power of two"), "{err}");
        let err = validate_explicit_subgroup_size([8, 1, 1], Some(0), caps).unwrap_err();
        assert!(err.contains("must be a power of two"), "{err}");
        // Rule 1 precedes rule 2 (64 is out of range, 12 % 64 != 0).
        let err = validate_explicit_subgroup_size([12, 1, 1], Some(64), caps).unwrap_err();
        assert_eq!(
            err,
            "x-dimension of workgroup invocations (12) is not a multiple of the \
             subgroup_size attribute (64)"
        );
        // Rule 2, below and above the range.
        let err = validate_explicit_subgroup_size([8, 1, 1], Some(4), caps).unwrap_err();
        assert_eq!(
            err,
            "subgroup_size attribute (4) is not in the allowed range ([8, 32])"
        );
        let err = validate_explicit_subgroup_size([64, 1, 1], Some(64), caps).unwrap_err();
        assert!(err.contains("not in the allowed range"), "{err}");
        // Rule 3: 8·4·5 / 8 = 20 > 16; exactly 16 passes.
        let err = validate_explicit_subgroup_size([8, 4, 5], Some(8), caps).unwrap_err();
        assert_eq!(
            err,
            "number of subgroups per workgroup (20) exceeds the maximum (16)"
        );
        assert_eq!(
            validate_explicit_subgroup_size([8, 4, 4], Some(8), caps),
            Ok(Some(8))
        );
    }

    #[test]
    fn validate_explicit_subgroup_size_rejects_attribute_without_caps() {
        let err = validate_explicit_subgroup_size([8, 1, 1], Some(4), None).unwrap_err();
        assert!(err.contains("subgroup-size-control"), "{err}");
    }

    #[test]
    fn subgroup_size_attribute_valid_pipeline_creates() {
        let device = subgroup_size_control_device();

        assert_eq!(
            create_subgroup_size_pipeline(&device, &subgroup_size_wgsl("8", "4"), Vec::new()),
            None
        );
        // 256 invocations / 4 = 64 subgroups, exactly the Noop maximum.
        assert_eq!(
            create_subgroup_size_pipeline(&device, &subgroup_size_wgsl("256", "4"), Vec::new()),
            None
        );
    }

    #[test]
    fn subgroup_size_attribute_rule_1_rejects_x_not_multiple() {
        let device = subgroup_size_control_device();

        let message =
            create_subgroup_size_pipeline(&device, &subgroup_size_wgsl("6", "4"), Vec::new())
                .expect("x = 6 is not a multiple of 4");
        assert_eq!(
            message,
            "x-dimension of workgroup invocations (6) is not a multiple of the \
             subgroup_size attribute (4)"
        );
    }

    #[test]
    fn subgroup_size_attribute_rule_2_rejects_out_of_range_size() {
        let device = subgroup_size_control_device();

        let message =
            create_subgroup_size_pipeline(&device, &subgroup_size_wgsl("8", "8"), Vec::new())
                .expect("8 is outside the Noop range [4, 4]");
        assert_eq!(
            message,
            "subgroup_size attribute (8) is not in the allowed range ([4, 4])"
        );
    }

    #[test]
    fn subgroup_size_attribute_rule_3_rejects_too_many_subgroups() {
        let device = subgroup_size_control_device_with_large_workgroups();

        assert_eq!(
            create_subgroup_size_pipeline(&device, &subgroup_size_wgsl("256", "4"), Vec::new()),
            None
        );
        let message =
            create_subgroup_size_pipeline(&device, &subgroup_size_wgsl("260", "4"), Vec::new())
                .expect("260 / 4 = 65 subgroups");
        assert_eq!(
            message,
            "number of subgroups per workgroup (65) exceeds the maximum (64)"
        );
        let message = create_subgroup_size_pipeline(
            &device,
            &subgroup_size_wgsl("4, 4, 17", "4"),
            Vec::new(),
        )
        .expect("4·4·17 / 4 = 68 subgroups");
        assert_eq!(
            message,
            "number of subgroups per workgroup (68) exceeds the maximum (64)"
        );
    }

    #[test]
    fn subgroup_size_attribute_override_driven_size_is_validated_after_substitution() {
        let device = subgroup_size_control_device();
        let wgsl = subgroup_size_wgsl("8", "sg");

        // Default (4) and an explicit valid constant succeed.
        assert_eq!(
            create_subgroup_size_pipeline(&device, &wgsl, Vec::new()),
            None
        );
        assert_eq!(
            create_subgroup_size_pipeline(&device, &wgsl, sg_constant(4.0)),
            None
        );
        // Out of range after substitution (rule 2).
        let message = create_subgroup_size_pipeline(&device, &wgsl, sg_constant(8.0))
            .expect("sg = 8 is outside [4, 4]");
        assert!(message.contains("not in the allowed range"), "{message}");
        // Tint rejects a non-zero non-power-of-two override value during
        // substitution, with its own message (Block 118 R12).
        let message = create_subgroup_size_pipeline(&device, &wgsl, sg_constant(6.0))
            .expect("sg = 6 is not a power of two");
        assert_eq!(
            message,
            "error: @subgroup_size value must be a power of two"
        );
        // Zero is rejected by Tint's IR validator, so it does not reach core
        // rule 4 either. The rule's own test calls it directly.
        let message = create_subgroup_size_pipeline(&device, &wgsl, sg_constant(0.0))
            .expect("sg = 0 is not a power of two");
        assert_eq!(
            message,
            "error: @subgroup_size param must be greater than 0"
        );
    }

    #[test]
    fn subgroup_size_attribute_async_path_reports_same_errors() {
        let device = subgroup_size_control_device();
        let cases = [
            (subgroup_size_wgsl("8", "4"), Vec::new(), false),
            (subgroup_size_wgsl("6", "4"), Vec::new(), true),
            (subgroup_size_wgsl("8", "8"), Vec::new(), true),
            (subgroup_size_wgsl("8", "sg"), sg_constant(6.0), true),
        ];
        for (wgsl, constants, expect_error) in cases {
            let descriptor = subgroup_size_descriptor(&device, &wgsl, constants.clone());
            device.push_error_scope(ErrorFilter::Validation);
            let pipeline = device.create_compute_pipeline_without_error_dispatch(descriptor);
            let scoped = device.pop_error_scope().expect("scope should exist");

            assert!(scoped.is_none(), "async path must not dispatch: {wgsl}");
            assert_eq!(pipeline.is_error(), expect_error, "{wgsl}");
            // Same verdict as the sync path.
            assert_eq!(
                create_subgroup_size_pipeline(&device, &wgsl, constants).is_some(),
                expect_error,
                "{wgsl}"
            );
        }
    }

    #[test]
    fn required_subgroup_size_reaches_hal_descriptor() {
        let device = subgroup_size_control_device();
        let resolve = |wgsl: &str, constants: Vec<PipelineConstant>| {
            let descriptor = subgroup_size_descriptor(&device, wgsl, constants);
            let (_, _, workgroup, _, _) = resolve_compute_pipeline_descriptor(
                &descriptor,
                device.limits(),
                &device.features(),
                &device.inner.subgroups,
                1,
            )
            .expect("pipeline should resolve");
            workgroup
                .expect("WGSL compute pipelines resolve a workgroup")
                .subgroup_size
        };

        assert_eq!(resolve(&subgroup_size_wgsl("8", "4"), Vec::new()), Some(4));
        // Override-free module: the literal fast path must not drop the attribute.
        assert_eq!(
            resolve(
                "enable subgroups;
enable subgroup_size_control;
                 @compute @workgroup_size(8) @subgroup_size(4) fn cs() {}",
                Vec::new()
            ),
            Some(4)
        );
        assert_eq!(
            resolve(&subgroup_size_wgsl("8", "sg"), sg_constant(4.0)),
            Some(4)
        );
        assert_eq!(
            resolve("@compute @workgroup_size(8) fn cs() {}", Vec::new()),
            None
        );
        // A module with overrides but no attribute also resolves to `None`.
        assert_eq!(
            resolve(
                "override n: u32 = 8;\n@compute @workgroup_size(n) fn cs() {}",
                Vec::new()
            ),
            None
        );
    }
}
