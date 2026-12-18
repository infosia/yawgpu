//! Tint shader frontend — yawgpu's WGSL→{MSL, SPIR-V, GLSL} compiler and
//! reflection source, backed by Dawn's Tint via the `yawgpu-tint` shim. This is
//! the sole shader frontend (the `crate::frontend` alias points here), and the
//! render path emits per-stage shader sources for pipeline creation.

#[cfg(feature = "gles")]
use std::collections::BTreeSet;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::shader::{CompilationMessage, CompilationSeverity};
pub(crate) use crate::shader_types::*;

/// Converts HAL flags to the corresponding Tint SPIR-V writer flags.
fn tint_spirv_workarounds(
    workarounds: yawgpu_hal::HalShaderWorkarounds,
) -> yawgpu_tint::SpirvWorkarounds {
    let mut tint_workarounds = yawgpu_tint::SpirvWorkarounds::default();
    tint_workarounds.use_spirv_1_4 = workarounds.use_spirv_1_4;
    tint_workarounds.use_demote_to_helper_invocation = workarounds.use_demote_to_helper_invocation;
    tint_workarounds.native_dot_4x8_packed = workarounds.native_dot_4x8_packed;
    tint_workarounds.disable_image_robustness = workarounds.disable_image_robustness;
    tint_workarounds.disable_storage_runtime_sized_array_index_clamping =
        workarounds.disable_storage_runtime_sized_array_index_clamping;
    tint_workarounds.use_zero_initialize_workgroup_memory =
        workarounds.use_zero_initialize_workgroup_memory;
    tint_workarounds.use_maximal_reconvergence = workarounds.use_maximal_reconvergence;
    tint_workarounds.use_subgroup_uniform_control_flow =
        workarounds.use_subgroup_uniform_control_flow;
    tint_workarounds.polyfill_bool_vec_dynamic_store = workarounds.polyfill_bool_vec_dynamic_store;
    tint_workarounds.replace_workgroup_atomic_store_with_exchange =
        workarounds.replace_workgroup_atomic_store_with_exchange;
    tint_workarounds.replace_unsigned_compare_zero = workarounds.replace_unsigned_compare_zero;
    tint_workarounds.polyfill_float_negation = workarounds.polyfill_float_negation;
    tint_workarounds.polyfill_float_abs = workarounds.polyfill_float_abs;
    tint_workarounds.polyfill_length_scalar_float = workarounds.polyfill_length_scalar_float;
    tint_workarounds.polyfill_distance_scalar_float = workarounds.polyfill_distance_scalar_float;
    tint_workarounds.polyfill_case_switch = workarounds.polyfill_case_switch;
    tint_workarounds.texture_sample_compare_2d_polyfill =
        workarounds.texture_sample_compare_2d_polyfill;
    tint_workarounds.scalarize_max_min_clamp = workarounds.scalarize_max_min_clamp;
    tint_workarounds.polyfill_pack_unpack_4x8_norm = workarounds.polyfill_pack_unpack_4x8_norm;
    tint_workarounds.dva_transform_handle = workarounds.dva_transform_handle;
    tint_workarounds.polyfill_saturate_as_min_max_f16 =
        workarounds.polyfill_saturate_as_min_max_f16;
    tint_workarounds.collapse_subgroup_min_max = workarounds.collapse_subgroup_min_max;
    tint_workarounds.pass_matrix_by_pointer = workarounds.pass_matrix_by_pointer;
    tint_workarounds.disable_storage_subgroup_matrix_clamping =
        workarounds.disable_storage_subgroup_matrix_clamping;
    tint_workarounds.cooperative_matrix_stride_is_matrix_elements =
        workarounds.cooperative_matrix_stride_is_matrix_elements;
    tint_workarounds
}

/// Converts HAL flags to the corresponding Tint MSL writer flags.
fn tint_msl_workarounds(
    workarounds: yawgpu_hal::HalShaderWorkarounds,
) -> yawgpu_tint::MslWorkarounds {
    let mut tint_workarounds = yawgpu_tint::MslWorkarounds::default();
    tint_workarounds.disable_demote_to_helper = workarounds.disable_demote_to_helper;
    tint_workarounds.fix_u32_div_mod = workarounds.fix_u32_div_mod;
    tint_workarounds.polyfill_bool_vec_dynamic_store = workarounds.polyfill_bool_vec_dynamic_store;
    tint_workarounds.disable_module_constant_f16 = workarounds.disable_module_constant_f16;
    tint_workarounds.polyfill_unpack_2x16_snorm = workarounds.polyfill_unpack_2x16_snorm;
    tint_workarounds.polyfill_unpack_2x16_unorm = workarounds.polyfill_unpack_2x16_unorm;
    tint_workarounds.polyfill_tanh_f16 = workarounds.polyfill_tanh_f16;
    tint_workarounds.polyfill_clamp_float = workarounds.polyfill_clamp_float;
    tint_workarounds.collapse_subgroup_min_max = workarounds.collapse_subgroup_min_max;
    tint_workarounds.replace_workgroup_bool_with_u32 = workarounds.replace_workgroup_bool_with_u32;
    tint_workarounds.scalarize_max_min_clamp = workarounds.scalarize_max_min_clamp;
    tint_workarounds
}

/// Canonical, order-insensitive, hashable form of `PipelineConstants`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CanonicalConstants(Vec<(String, u64)>);

impl From<&PipelineConstants> for CanonicalConstants {
    fn from(constants: &PipelineConstants) -> Self {
        let mut constants = constants
            .constants
            .iter()
            .map(|(name, value)| (name.clone(), value.to_bits()))
            .collect::<Vec<_>>();
        constants.sort_by(|(lhs, _), (rhs, _)| lhs.cmp(rhs));
        Self(constants)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MslCodegenKey {
    workarounds: yawgpu_tint::MslWorkarounds,
    entry_point: String,
    binding_map: MslBindingMap,
    constants: CanonicalConstants,
    subpass_color_slots: Vec<((u32, u32), u32)>,
    vertex_buffers: Vec<MslVertexBufferBinding>,
    disable_robustness: bool,
    emit_vertex_point_size: bool,
    fixed_sample_mask: u32,
    user_immediate_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SpirvCodegenKey {
    external_texture: Vec<yawgpu_tint::ExternalTextureRemap>,
    emit_vertex_point_size: bool,
    // Includes use_spirv_1_4: the module version participates in cache identity.
    workarounds: yawgpu_tint::SpirvWorkarounds,
    entry_point: String,
    constants: CanonicalConstants,
    vulkan_memory_model: bool,
    use_storage_input_output_16: bool,
    framebuffer_fetch_descriptor_set: u32,
    multisampled_input_attachments: Vec<yawgpu_tint::BindingPoint>,
    polyfill_pixel_center: Option<u32>,
    needs_frag_depth_range: bool,
    user_immediate_size: u32,
}

#[cfg(feature = "gles")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GlslCodegenKey {
    entry_point: String,
    stage: ShaderStage,
    constants: CanonicalConstants,
    bindings: Vec<GlslBindingKeyEntry>,
}

#[cfg(feature = "gles")]
#[derive(Debug, Clone)]
pub(crate) struct GlslBindingInfo {
    tint: yawgpu_tint::Bindings,
    hal_remaps: Vec<yawgpu_hal::HalGlesBindingRemap>,
    key: Vec<GlslBindingKeyEntry>,
}

#[cfg(feature = "gles")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlslBindingKeyEntry {
    class: GlslBindingClass,
    group: u32,
    binding: u32,
    dst_binding: u32,
}

#[cfg(feature = "gles")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GlslBindingClass {
    Uniform,
    Storage,
    Texture,
    StorageTexture,
    Sampler,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct WorkgroupResolveKey {
    entry_point: String,
    constants: CanonicalConstants,
}

/// Stores reflected shader module data used by validation and backend submission.
///
/// Reflection (entry points, per-entry IO, per-entry resource bindings,
/// fragment builtins, overrides) is memoized lazily on first access: each
/// shader module is parsed once but reflected repeatedly by pipeline
/// validation (a render pipeline resolve queries the same entry point's IO
/// and resource bindings from several independent validators), and every
/// accessor previously re-crossed the Tint FFI boundary on each call — see
/// finding F5 in `specs/tracking/tint-integration-refactor.md`. The caches
/// are filled lazily (not at construction) so `createShaderModule` — which
/// never touches most of this data for shaders that are never used in a
/// pipeline — does not get more expensive.
#[derive(Debug)]
pub struct ReflectedModule {
    /// Tint program.
    pub program: yawgpu_tint::Program,
    /// Non-fatal compilation warnings.
    pub(crate) warnings: Vec<CompilationMessage>,
    /// Raw Tint entry-point reflection, memoized once. Backing store for
    /// [`Self::entry_points`], [`Self::entry_point_io`], and
    /// [`Self::fragment_builtins`], which all need per-entry fields (stage,
    /// `frag_depth_used`, …) that the simplified [`ReflectedEntryPoint`]
    /// does not carry.
    raw_entry_points: OnceLock<Vec<yawgpu_tint::EntryPoint>>,
    /// Memoized [`Self::entry_points`] result.
    entry_points_cache: OnceLock<Vec<ReflectedEntryPoint>>,
    /// Per-entry-point IO reflection, memoized by entry-point name on first
    /// [`Self::entry_point_io`] call for that name. `None` means the entry
    /// point does not exist (also memoized, so a repeated miss is free).
    entry_point_io_cache: Mutex<HashMap<String, Option<ReflectedEntryPointIo>>>,
    /// Per-entry-point resource-binding reflection, memoized by entry-point
    /// name on first [`Self::resource_bindings_for_entry`] call for that
    /// name. Caches the `Result` (including the "entry point not found"
    /// error) so a repeated call never re-crosses the FFI boundary.
    resource_bindings_cache: Mutex<HashMap<String, Result<Vec<ReflectedResourceBinding>, String>>>,
    /// Per-entry-point immediate data size (bytes), memoized by entry-point
    /// name on first [`Self::immediate_data_size`] call for that name.
    /// Caches the `Result` (including the "entry point not found" error) so
    /// a repeated call never re-crosses the FFI boundary.
    immediate_data_size_cache: Mutex<HashMap<String, Result<u32, String>>>,
    /// Per-entry-point required immediate-data slots, memoized by entry-point
    /// name on first [`Self::immediate_data_used_slots`] call for that name.
    /// Caches the `Result` (including the "entry point not found" error) so
    /// a repeated call never re-crosses the FFI boundary.
    immediate_data_used_slots_cache: Mutex<HashMap<String, Result<u64, String>>>,
    /// Per-module MSL codegen results. Values include memoized `Err`s because
    /// failures are deterministic for a module and key, so repeated failing
    /// pipeline creation must not re-cross Tint. Entries live as long as the
    /// module and are bounded by distinct pipeline configs ever created from
    /// it; if profiles demand a cap later, clear-all-at-N is the intended
    /// escape hatch. The lock is held across Tint codegen to dedup concurrent
    /// identical compiles; shared-program codegen is documented concurrent-safe,
    /// so this is policy rather than soundness. The only nested cache call is
    /// `resource_bindings_for_entry`, which uses a different mutex, and
    /// per-generator mutexes keep unrelated generators unserialized.
    msl_codegen_cache: Mutex<HashMap<MslCodegenKey, Result<GeneratedMsl, String>>>,
    /// Per-module SPIR-V codegen results. Values include memoized `Err`s
    /// because failures are deterministic for a module and key, so repeated
    /// failing pipeline creation must not re-cross Tint. Entries live as long
    /// as the module and are bounded by distinct pipeline configs ever created
    /// from it; if profiles demand a cap later, clear-all-at-N is the intended
    /// escape hatch. The lock is held across Tint codegen to dedup concurrent
    /// identical compiles; shared-program codegen is documented concurrent-safe,
    /// so this is policy rather than soundness. The miss branch nests no cache
    /// call at all, and
    /// per-generator mutexes keep unrelated generators unserialized.
    spirv_codegen_cache: Mutex<HashMap<SpirvCodegenKey, Result<Vec<u32>, String>>>,
    /// Per-module GLSL codegen results. Values include memoized `Err`s because
    /// failures are deterministic for a module and key, so repeated failing
    /// pipeline creation must not re-cross Tint. Entries live as long as the
    /// module and are bounded by distinct pipeline configs ever created from
    /// it; if profiles demand a cap later, clear-all-at-N is the intended
    /// escape hatch. The lock is held across Tint codegen to dedup concurrent
    /// identical compiles; shared-program codegen is documented concurrent-safe,
    /// so this is policy rather than soundness. The only nested cache call is
    /// `resource_bindings_for_entry`, which uses a different mutex, and
    /// per-generator mutexes keep unrelated generators unserialized.
    #[cfg(feature = "gles")]
    glsl_codegen_cache: Mutex<HashMap<GlslCodegenKey, Result<GeneratedGlsl, String>>>,
    /// Per-module workgroup-size resolve results. Values include memoized
    /// `Err`s because failures are deterministic for a module and key, so
    /// repeated failing pipeline creation must not re-cross Tint. Entries live
    /// as long as the module and are bounded by distinct pipeline configs ever
    /// created from it; if profiles demand a cap later, clear-all-at-N is the
    /// intended escape hatch. The lock is held across Tint resolve to dedup
    /// concurrent identical resolves; shared-program codegen/resolve is
    /// documented concurrent-safe, so this is policy rather than soundness.
    /// The miss branch nests `overrides()` / `compute_workgroup_size()` into
    /// `raw_entry_points()`, which is a `OnceLock`, and per-generator mutexes
    /// keep unrelated generators unserialized.
    workgroup_resolve_cache:
        Mutex<HashMap<WorkgroupResolveKey, Result<ReflectedWorkgroupSize, String>>>,
    /// Counts actual Tint codegen/resolve executions, excluding cache hits.
    codegen_misses: AtomicUsize,
    /// Memoized [`Self::fragment_builtins`] backing data (all fragment
    /// entry points), computed once.
    fragment_builtins_cache: OnceLock<Vec<ReflectedFragmentBuiltins>>,
    /// Memoized [`Self::overrides`] result.
    overrides_cache: OnceLock<Vec<ReflectedOverride>>,
    /// Tint module overrides, including implicit ids, shared by reflection queries.
    raw_overrides_cache: OnceLock<Result<Vec<yawgpu_tint::Override>, String>>,
    /// Per-entry-point override indices, including deterministic lookup failures.
    entry_point_override_indices_cache: Mutex<HashMap<String, Result<Vec<usize>, String>>>,
    #[cfg(test)]
    entry_point_override_misses: AtomicUsize,
}

// `ReflectedModule` is `Send + Sync` via ordinary auto-trait derivation, with
// no `unsafe impl` needed here (refactor finding F3,
// `specs/tracking/tint-integration-refactor.md`): `yawgpu_tint::Program`
// itself now carries `unsafe impl Send`/`Sync` (see its SAFETY comment in
// `yawgpu-tint/src/lib.rs`, which cites the Tint/Dawn source evidence this
// was previously asserted here without), and every other field is ordinary
// owned Rust data (`OnceLock`/`Mutex` around `String`/`Vec`/`HashMap`) that
// is already `Send + Sync` on its own. The `Mutex` around each cache still
// serializes concurrent *reflection* calls into `program` from the Rust
// side, matching the shim-side `reflection_mutex` (same finding) — that
// mutex is about avoiding redundant `Inspector` rebuilds (F5), not filling a
// soundness gap.

/// Returns parse and validate wgsl.
///
/// Test-only convenience wrapper around [`parse_and_validate_wgsl_gated`] with
/// every optional-feature gate enabled; production code always calls the
/// gated form directly so it can pass the device's actual feature set.
#[cfg(test)]
pub(crate) fn parse_and_validate_wgsl(src: &str) -> Result<ReflectedModule, String> {
    parse_and_validate_wgsl_gated(src, true, true, true, true, true, true, true, true)
}

/// Returns parse and validate wgsl using the supplied feature gates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_and_validate_wgsl_gated(
    src: &str,
    shader_f16: bool,
    subgroups: bool,
    subgroup_size_control: bool,
    subgroup_matrix: bool,
    dual_source_blending: bool,
    clip_distances: bool,
    primitive_index: bool,
    atomic_vec2u_min_max: bool,
) -> Result<ReflectedModule, String> {
    let program = yawgpu_tint::Program::parse(
        src,
        shader_f16,
        subgroups,
        subgroup_size_control,
        subgroup_matrix,
        dual_source_blending,
        clip_distances,
        primitive_index,
        atomic_vec2u_min_max,
        crate::SUPPORTED_WGSL_LANGUAGE_FEATURES,
    )
    .map_err(|e| e.to_string())?;
    let warnings = program
        .diagnostics()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|diagnostic| diagnostic.severity == yawgpu_tint::DiagnosticSeverity::Warning)
        .map(|diagnostic| CompilationMessage {
            severity: CompilationSeverity::Warning,
            message: diagnostic.message,
            line_num: 0,
            line_pos: 0,
            offset: 0,
            length: 0,
        })
        .collect();
    Ok(ReflectedModule {
        program,
        warnings,
        raw_entry_points: OnceLock::new(),
        entry_points_cache: OnceLock::new(),
        entry_point_io_cache: Mutex::new(HashMap::new()),
        resource_bindings_cache: Mutex::new(HashMap::new()),
        immediate_data_size_cache: Mutex::new(HashMap::new()),
        immediate_data_used_slots_cache: Mutex::new(HashMap::new()),
        msl_codegen_cache: Mutex::new(HashMap::new()),
        spirv_codegen_cache: Mutex::new(HashMap::new()),
        #[cfg(feature = "gles")]
        glsl_codegen_cache: Mutex::new(HashMap::new()),
        workgroup_resolve_cache: Mutex::new(HashMap::new()),
        codegen_misses: AtomicUsize::new(0),
        fragment_builtins_cache: OnceLock::new(),
        overrides_cache: OnceLock::new(),
        raw_overrides_cache: OnceLock::new(),
        entry_point_override_indices_cache: Mutex::new(HashMap::new()),
        #[cfg(test)]
        entry_point_override_misses: AtomicUsize::new(0),
    })
}

impl ReflectedModule {
    /// Counts actual Tint codegen/resolve executions, excluding cache hits.
    #[allow(dead_code)]
    pub(crate) fn codegen_miss_count(&self) -> usize {
        self.codegen_misses.load(Ordering::Relaxed)
    }

    /// Generates spirv for the validated shader module.
    ///
    /// `vulkan_memory_model` enables Tint's SPV_KHR_vulkan_memory_model output
    /// when the Vulkan backend enabled `VK_KHR_vulkan_memory_model` /
    /// `vulkanMemoryModel` and `vulkanMemoryModelDeviceScope`. SPIR-V robustness stays enabled.
    /// `use_storage_input_output_16` mirrors the enabled Vulkan
    /// `storageInputOutput16` feature; false makes Tint widen f16 stage IO.
    ///
    /// `multisampled_input_attachments` lists the WGSL binding points of the
    /// multisampled input attachments: Tint lowers each listed one to a
    /// multisampled `SubpassData` image (read with the 2-arg
    /// `inputAttachmentLoad(ia, sample_index)` overload) and every other one to
    /// a single-sampled image, so per-sample MSAA subpass input and
    /// single-sampled input can share one module. The list is part of the
    /// codegen cache key.
    ///
    /// `user_immediate_size` is the owning pipeline layout's reserved
    /// user-immediate byte budget (Block 94, 0..=64; see
    /// [`Self::generate_msl`]). It only affects output when
    /// `needs_frag_depth_range` is true:
    /// the internal depth-range immediates land at push-constant byte offsets
    /// `{user_immediate_size, user_immediate_size + 4}`, directly after
    /// the user region.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_spirv(
        &self,
        entry_name: &str,
        _stage: ShaderStage,
        pipeline_constants: &PipelineConstants,
        vulkan_memory_model: bool,
        framebuffer_fetch_descriptor_set: u32,
        multisampled_input_attachments: &[yawgpu_tint::BindingPoint],
        polyfill_pixel_center: Option<u32>,
        needs_frag_depth_range: bool,
        user_immediate_size: u32,
        use_storage_input_output_16: bool,
        emit_vertex_point_size: bool,
        workarounds: yawgpu_hal::HalShaderWorkarounds,
        external_texture: &[yawgpu_tint::ExternalTextureRemap],
    ) -> Result<Vec<u32>, String> {
        let workarounds = tint_spirv_workarounds(workarounds);
        let key = SpirvCodegenKey {
            external_texture: external_texture.to_vec(),
            emit_vertex_point_size,
            workarounds,
            entry_point: entry_name.to_owned(),
            constants: CanonicalConstants::from(pipeline_constants),
            vulkan_memory_model,
            use_storage_input_output_16,
            framebuffer_fetch_descriptor_set,
            multisampled_input_attachments: multisampled_input_attachments.to_vec(),
            polyfill_pixel_center,
            needs_frag_depth_range,
            user_immediate_size,
        };
        let mut cache = self
            .spirv_codegen_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(&key) {
            return cached.clone();
        }
        self.codegen_misses.fetch_add(1, Ordering::Relaxed);
        let generated = self
            .program
            .generate_spirv(
                entry_name,
                &yawgpu_tint::Bindings {
                    external_texture: external_texture.to_vec(),
                    ..Default::default()
                },
                &override_values(pipeline_constants),
                true,
                vulkan_memory_model,
                framebuffer_fetch_descriptor_set,
                multisampled_input_attachments,
                polyfill_pixel_center,
                needs_frag_depth_range,
                user_immediate_size,
                use_storage_input_output_16,
                emit_vertex_point_size,
                workarounds,
            )
            .map_err(|e| e.to_string());
        cache.insert(key, generated.clone());
        generated
    }

    /// Generates GLSL ES for the validated shader module.
    ///
    /// Vertex stages request Tint's `first_instance_offset` (offset `0`,
    /// GLES has no other internal immediate sharing that struct) so
    /// `@builtin(instance_index)` is offset by the WebGPU `firstInstance`
    /// draw parameter -- see `yawgpu_tint::Program::generate_glsl` and
    /// `tint_shim.h`'s `yawgpu_tint_generate_glsl` docs (F2,
    /// specs/tracking/tint-integration-refactor.md slice R6). Non-vertex
    /// stages never read `instance_index`, so they skip it.
    ///
    /// GLES receives an explicit flat binding remap (see
    /// `glsl_binding_info`) so GLSL `layout(binding = N)` values are
    /// collision-free across WebGPU bind groups and match the binding numbers
    /// carried to `yawgpu-hal` for `glBindBufferRange` / `glBindImageTexture`.
    #[cfg(feature = "gles")]
    pub(crate) fn generate_glsl(
        &self,
        entry_name: &str,
        stage: ShaderStage,
        pipeline_constants: &PipelineConstants,
    ) -> Result<GeneratedGlsl, String> {
        let bindings = glsl_binding_info(&self.resource_bindings_for_entry(entry_name)?)?;
        self.generate_glsl_with_bindings(entry_name, stage, pipeline_constants, &bindings)
    }

    /// Generates GLSL ES using the supplied GLES flat binding map.
    #[cfg(feature = "gles")]
    pub(crate) fn generate_glsl_with_bindings(
        &self,
        entry_name: &str,
        stage: ShaderStage,
        pipeline_constants: &PipelineConstants,
        bindings: &GlslBindingInfo,
    ) -> Result<GeneratedGlsl, String> {
        let key = GlslCodegenKey {
            entry_point: entry_name.to_owned(),
            stage,
            constants: CanonicalConstants::from(pipeline_constants),
            bindings: bindings.key.clone(),
        };
        let mut cache = self
            .glsl_codegen_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(&key) {
            return cached.clone();
        }
        self.codegen_misses.fetch_add(1, Ordering::Relaxed);
        let generated = (|| {
            let first_instance_offset = matches!(stage, ShaderStage::Vertex).then_some(0);
            let depth_range_offsets = (matches!(stage, ShaderStage::Fragment)
                && self
                    .fragment_builtins(entry_name)
                    .is_some_and(|b| b.frag_depth))
            .then_some([4, 8]);
            let source = self
                .program
                .generate_glsl(
                    entry_name,
                    &bindings.tint,
                    &override_values(pipeline_constants),
                    first_instance_offset,
                    depth_range_offsets,
                )
                .map_err(|e| e.to_string())?;
            Ok(GeneratedGlsl {
                source: source.source,
                entry_point: entry_name.to_owned(),
                combined_samplers: source
                    .combined_samplers
                    .into_iter()
                    .map(hal_combined_sampler)
                    .collect(),
                texture_metadata_slots: hal_texture_metadata_slots(
                    source.texture_metadata_slots,
                    &bindings.tint.texture,
                )?,
                binding_remaps: bindings.hal_remaps.clone(),
                texture_metadata_ubo_binding: source.texture_metadata_ubo_binding,
            })
        })();
        cache.insert(key, generated.clone());
        generated
    }

    /// Generates msl for the validated shader module.
    ///
    /// `user_immediate_size` is the owning pipeline layout's reserved
    /// user-immediate byte budget (Block 94, `layout.immediate_size`,
    /// 0..=64); it sets where the pipeline-internal immediates are appended
    /// after the user prefix (for compute, the non-constant-zero word and any
    /// buffer sizes; see `yawgpu_tint::Program::generate_msl`'s doc comment).
    pub(crate) fn generate_msl(
        &self,
        entry_name: &str,
        binding_map: &MslBindingMap,
        pipeline_constants: &PipelineConstants,
        user_immediate_size: u32,
        workarounds: yawgpu_hal::HalShaderWorkarounds,
    ) -> Result<GeneratedMsl, String> {
        // Robustness ENABLED (disable_robustness = false): WebGPU requires
        // out-of-bounds safety in compute shaders too.
        self.generate_stage_msl(
            entry_name,
            binding_map,
            pipeline_constants,
            &[],
            &[],
            false,
            false,
            0xFFFF_FFFF,
            user_immediate_size,
            workarounds,
        )
    }

    /// Generates render vertex MSL for a validated shader module.
    ///
    /// `user_immediate_size` -- see [`Self::generate_msl`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_render_vertex_msl(
        &self,
        entry_name: &str,
        binding_map: &MslBindingMap,
        vertex_buffers: &[MslVertexBufferBinding],
        force_point_size: bool,
        pipeline_constants: &PipelineConstants,
        user_immediate_size: u32,
        workarounds: yawgpu_hal::HalShaderWorkarounds,
    ) -> Result<GeneratedMsl, String> {
        // `force_point_size` makes Tint emit `[[point_size]] = 1.0` (point-list
        // topology requires it on Metal).
        self.generate_stage_msl(
            entry_name,
            binding_map,
            pipeline_constants,
            &[],
            vertex_buffers,
            false,
            force_point_size,
            0xFFFF_FFFF,
            user_immediate_size,
            workarounds,
        )
    }

    /// Generates render fragment MSL for a validated shader module.
    ///
    /// `user_immediate_size` -- see [`Self::generate_msl`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_render_fragment_msl(
        &self,
        entry_name: &str,
        binding_map: &MslBindingMap,
        subpass_color_slots: &[((u32, u32), u32)],
        pipeline_constants: &PipelineConstants,
        sample_mask: u32,
        user_immediate_size: u32,
        workarounds: yawgpu_hal::HalShaderWorkarounds,
    ) -> Result<GeneratedMsl, String> {
        self.generate_stage_msl(
            entry_name,
            binding_map,
            pipeline_constants,
            subpass_color_slots,
            &[],
            false,
            false,
            sample_mask,
            user_immediate_size,
            workarounds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_stage_msl(
        &self,
        entry_name: &str,
        binding_map: &MslBindingMap,
        pipeline_constants: &PipelineConstants,
        subpass_color_slots: &[((u32, u32), u32)],
        vertex_buffers: &[MslVertexBufferBinding],
        disable_robustness: bool,
        emit_vertex_point_size: bool,
        fixed_sample_mask: u32,
        user_immediate_size: u32,
        workarounds: yawgpu_hal::HalShaderWorkarounds,
    ) -> Result<GeneratedMsl, String> {
        let workarounds = tint_msl_workarounds(workarounds);
        let key = MslCodegenKey {
            workarounds,
            entry_point: entry_name.to_owned(),
            binding_map: binding_map.clone(),
            constants: CanonicalConstants::from(pipeline_constants),
            subpass_color_slots: subpass_color_slots.to_vec(),
            vertex_buffers: vertex_buffers.to_vec(),
            disable_robustness,
            emit_vertex_point_size,
            fixed_sample_mask,
            user_immediate_size,
        };
        let mut cache = self
            .msl_codegen_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(&key) {
            return cached.clone();
        }
        self.codegen_misses.fetch_add(1, Ordering::Relaxed);
        let generated = (|| {
            let tint_vertex_buffers = tint_vertex_buffers(vertex_buffers)?;
            let bindings = tint_bindings_for_msl(
                binding_map,
                &self.resource_bindings_for_entry(entry_name)?,
                subpass_color_slots,
            )?;
            let output = self
                .program
                .generate_msl(
                    entry_name,
                    &bindings,
                    &override_values(pipeline_constants),
                    // The wrapper takes `robust` (robustness ENABLED), which is the
                    // negation of this fn's `disable_robustness`.
                    !disable_robustness,
                    emit_vertex_point_size,
                    &tint_vertex_buffers,
                    fixed_sample_mask,
                    user_immediate_size,
                    workarounds,
                )
                .map_err(|e| e.to_string())?;
            let buffer_size_bindings = output
                .buffer_size_bindings
                .into_iter()
                .map(|binding| MslBufferSizeBinding {
                    group: binding.group,
                    binding: binding.binding,
                })
                .collect::<Vec<_>>();
            Ok(GeneratedMsl {
                has_invariant_attribute: output.has_invariant_attribute,
                source: output.source,
                entry_point: output.entry_point,
                buffer_size_bindings,
                frag_depth_clamp_offset: output.frag_depth_clamp_offset,
                immediate_slot: output.immediate_slot,
                immediate_block_size: output.immediate_block_size,
                buffer_sizes_offset: output.buffer_sizes_offset,
                workgroup_memory_sizes: output
                    .workgroup_allocations
                    .iter()
                    .map(|&size| size.div_ceil(16) * 16)
                    .collect(),
            })
        })();
        cache.insert(key, generated.clone());
        generated
    }

    /// Returns the raw Tint entry-point reflection, memoized on first access.
    ///
    /// `unwrap_or_default()` (m4, code review of the Tint-integration
    /// refactor): `self.program.entry_points()` can only return `Err` in two
    /// cases, neither reachable here. (1) `TintError::Unavailable`, when
    /// this build does not link Tint (`HAVE_TINT` false) -- but then
    /// `yawgpu_tint::Program::parse` itself already returns that same error
    /// first, in `parse_and_validate_wgsl_gated` above, so a `ReflectedModule`
    /// is never constructed for that build in the first place. (2)
    /// `TintError::Reflection`, from the FFI accessor
    /// `yawgpu_tint_entry_point_get` returning `false` -- but that shim
    /// function (`tint_shim.cpp`) only ever reads out of the
    /// `YawgpuTintProgram::entry_points` vector, which is populated once,
    /// unconditionally, by `yawgpu_tint_program_create` at parse time (no
    /// `Inspector` re-construction, no scope for a fresh failure), and the
    /// Rust-side loop in [`yawgpu_tint::Program::entry_points`] only ever
    /// indexes `0..count` where `count` came from that same vector's
    /// `size()` -- so the bounds check inside the shim accessor can never
    /// trip. A widened error surface (`resource_bindings_for_entry`
    /// reporting the underlying reflection error instead of "entry point not
    /// found") would therefore never actually manifest; propagating a
    /// `Result` through `raw_entry_points` and every one of its ~10 call
    /// sites in this file was judged not worth the churn for an
    /// unreachable path. If this ever proves reachable (e.g. a future Tint
    /// upgrade changes the shim's failure modes), that is a bug to fix at
    /// the shim/FFI layer, not a signal to thread `Result` through this
    /// accessor.
    fn raw_entry_points(&self) -> &[yawgpu_tint::EntryPoint] {
        self.raw_entry_points
            .get_or_init(|| self.program.entry_points().unwrap_or_default())
    }

    /// Returns entry points reflected by the validated shader module.
    pub(crate) fn entry_points(&self) -> Vec<ReflectedEntryPoint> {
        self.entry_points_cache
            .get_or_init(|| {
                self.raw_entry_points()
                    .iter()
                    .map(|entry| ReflectedEntryPoint {
                        name: entry.name.clone(),
                        stage: shader_stage(entry.stage),
                    })
                    .collect()
            })
            .clone()
    }

    /// Returns compute workgroup size reflected by the validated shader
    /// module, or `None` if `entry_point` is not a compute entry point, its
    /// `@workgroup_size` is not fully literal, or it needs IR reflection for `@subgroup_size` or subgroup matrices.
    ///
    /// This is the literal-size fast path: Tint's Inspector only populates
    /// `EntryPoint::workgroup_size` when every dimension resolved to a
    /// constant during semantic analysis (`sem::Function::WorkgroupSize()`
    /// returns `None` for a dimension that is any override-expression, even
    /// one with a default), so a `Some` here means the size has zero
    /// override dependence. Dimensions come from the already-memoized
    /// [`Self::raw_entry_points`]; workgroup storage size still requires an
    /// entry-scoped IR query. [`Self::resolved_compute_workgroup_size`] uses
    /// this helper only when the module declares no overrides at all; other
    /// modules take the override-resolving IR path.
    fn compute_workgroup_size(
        &self,
        entry_point: &str,
    ) -> Result<Option<ReflectedWorkgroupSize>, String> {
        // `@subgroup_size` is not reflected by Tint's Inspector, so an entry
        // point that declares it always takes the IR path, which reports the
        // resolved value (Block 108 R4).
        let Some(literal_size) = self
            .raw_entry_points()
            .iter()
            .find(|entry| {
                entry.name == entry_point && entry.stage == yawgpu_tint::PipelineStage::Compute
            })
            .filter(|entry| !entry.has_subgroup_size && !entry.uses_subgroup_matrix)
            .and_then(|entry| entry.workgroup_size)
        else {
            return Ok(None);
        };

        Ok(Some(ReflectedWorkgroupSize {
            entry_point: entry_point.to_owned(),
            literal_size,
            subgroup_size: None,
            uses_subgroup_matrix: false,
            subgroup_matrix: Default::default(),
            workgroup_storage_size: self
                .program
                .workgroup_storage_size(entry_point, &[])
                .map_err(|e| e.to_string())?,
        }))
    }

    /// Returns the linear-index builtins `entry_point` uses. A name that is not
    /// a compute entry point uses neither.
    pub(crate) fn compute_linear_indexing(&self, entry_point: &str) -> ReflectedLinearIndexing {
        self.raw_entry_points()
            .iter()
            .find(|entry| {
                entry.name == entry_point && entry.stage == yawgpu_tint::PipelineStage::Compute
            })
            .map_or_else(ReflectedLinearIndexing::default, |entry| {
                ReflectedLinearIndexing {
                    global_invocation_index: entry.global_invocation_index_used,
                    workgroup_index: entry.workgroup_index_used,
                }
            })
    }

    /// Returns compute workgroup size after resolving pipeline constants.
    ///
    /// Short-circuits to the literal-size fast path
    /// ([`Self::compute_workgroup_size`]) only when the module declares no
    /// overrides at all; any override-bearing module goes through
    /// [`yawgpu_tint::Program::resolved_workgroup_info`], one shim call that
    /// lowers once, applies entry-scoped `SubstituteOverrides`, and reads the
    /// resolved workgroup, subgroup, and storage sizes from the same IR. This
    /// direct IR query replaced generating a full SPIR-V module just to grep
    /// `OpExecutionMode LocalSize` back out of it (finding F6 in
    /// `specs/tracking/tint-integration-refactor.md`).
    ///
    /// The "no overrides declared" gate is load-bearing for WebGPU
    /// pipeline-creation validation, not just storage-size accuracy: an
    /// override whose initializer fails const-eval (e.g. `override bad: u32 =
    /// 1u / zero;` with `zero` defaulting to 0) must fail
    /// `createComputePipeline` for an entry point that references it as a
    /// *captured* validation error at resolve time — exactly where the old
    /// SPIR-V round trip surfaced it — not later at HAL shader compilation,
    /// where it would land in the device error sink as an *uncaptured* error
    /// (CTS `compute_pipeline:overrides,entry_point,validation_error`).
    /// Because the shim query substitutes entry-scoped (`SingleEntryPoint`
    /// before `SubstituteOverrides`, like the generate paths), a sibling
    /// entry point that does not reference the bad override still resolves
    /// successfully.
    pub(crate) fn resolved_compute_workgroup_size(
        &self,
        entry_point: &str,
        pipeline_constants: &PipelineConstants,
    ) -> Result<ReflectedWorkgroupSize, String> {
        let key = WorkgroupResolveKey {
            entry_point: entry_point.to_owned(),
            constants: CanonicalConstants::from(pipeline_constants),
        };
        let mut cache = self
            .workgroup_resolve_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(&key) {
            return cached.clone();
        }
        self.codegen_misses.fetch_add(1, Ordering::Relaxed);
        let resolved = (|| {
            if self.overrides().is_empty() {
                if let Some(reflected) = self.compute_workgroup_size(entry_point)? {
                    return Ok(reflected);
                }
            }
            let overrides = override_values(pipeline_constants);
            let info = self
                .program
                .resolved_workgroup_info(entry_point, &overrides)
                .map_err(|e| e.to_string())?;
            Ok(ReflectedWorkgroupSize {
                entry_point: entry_point.to_owned(),
                literal_size: info.workgroup_size,
                subgroup_size: info.subgroup_size,
                uses_subgroup_matrix: self
                    .raw_entry_points()
                    .iter()
                    .any(|entry| entry.name == entry_point && entry.uses_subgroup_matrix),
                subgroup_matrix: info.subgroup_matrix,
                workgroup_storage_size: info.workgroup_storage_size,
            })
        })();
        cache.insert(key, resolved.clone());
        resolved
    }

    /// Returns entry point IO reflected by the validated shader module for a
    /// single `entry_point`, or `None` if no entry point with that name
    /// exists. Memoized per entry-point name: every render-pipeline
    /// validator that needs IO reflection (vertex inputs, inter-stage
    /// outputs/inputs, inter-stage builtin count, fragment outputs) looks up
    /// exactly one entry point, so this only ever reflects each entry point
    /// once regardless of how many validators ask for it.
    pub(crate) fn entry_point_io(&self, entry_point: &str) -> Option<ReflectedEntryPointIo> {
        // No panics in library code (CLAUDE.md): a poisoned lock here only
        // means some *other* thread panicked mid-insert; the cache map
        // itself is never left semantically inconsistent (inserts happen
        // only after `build_entry_point_io`/`build_resource_bindings_for_entry`
        // already returned a complete value, see below), so recovering the
        // inner guard and carrying on is safe.
        let mut cache = self
            .entry_point_io_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(entry_point) {
            return cached.clone();
        }
        let computed = self.build_entry_point_io(entry_point);
        cache.insert(entry_point.to_owned(), computed.clone());
        computed
    }

    fn build_entry_point_io(&self, entry_point: &str) -> Option<ReflectedEntryPointIo> {
        let entry = self
            .raw_entry_points()
            .iter()
            .find(|entry| entry.name == entry_point)?;
        let is_compute = entry.stage == yawgpu_tint::PipelineStage::Compute;
        Some(ReflectedEntryPointIo {
            inputs: if is_compute {
                Vec::new()
            } else {
                self.program
                    .entry_point_inputs(&entry.name)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(reflected_io_location)
                    .collect()
            },
            outputs: if is_compute {
                Vec::new()
            } else {
                self.program
                    .entry_point_outputs(&entry.name)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(reflected_io_location)
                    .collect()
            },
            input_inter_stage_builtins: input_inter_stage_builtin_count(entry),
            entry_point: entry.name.clone(),
        })
    }

    /// Returns resource bindings for entry reflected by the validated shader module.
    ///
    /// Memoized per entry-point name (including the "entry point not found"
    /// error), so a repeated call for the same entry point never re-crosses
    /// the FFI boundary.
    pub(crate) fn resource_bindings_for_entry(
        &self,
        entry_point: &str,
    ) -> Result<Vec<ReflectedResourceBinding>, String> {
        // See the matching comment on `entry_point_io`'s lock above: a
        // poisoned lock does not imply an inconsistent cache, so recover
        // rather than panic (no panics in library code, CLAUDE.md).
        let mut cache = self
            .resource_bindings_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(entry_point) {
            return cached.clone();
        }
        let computed = self.build_resource_bindings_for_entry(entry_point);
        cache.insert(entry_point.to_owned(), computed.clone());
        computed
    }

    fn build_resource_bindings_for_entry(
        &self,
        entry_point: &str,
    ) -> Result<Vec<ReflectedResourceBinding>, String> {
        // Tint's `GetResourceBindings` silently returns an empty vector for an
        // unknown entry point rather than erroring, so this existence check is
        // load-bearing for the "entry point not found" error surface below —
        // it must run before, not after, the FFI call. It reads the raw
        // entry-point cache (already filled at parse time on the shim side,
        // see `YawgpuTintProgram::entry_points`) rather than re-crossing the
        // FFI boundary with a fresh `entry_points()` call.
        let entry_exists = self
            .raw_entry_points()
            .iter()
            .any(|entry| entry.name == entry_point);
        if !entry_exists {
            return Err("shader entry point was not found for resource reflection".to_owned());
        }

        self.program
            .resource_bindings(entry_point)
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(reflected_resource_binding)
            .collect()
    }

    /// Returns `entry_point`'s immediate data size in bytes -- the total
    /// byte size of all `var<immediate>` (WGSL `immediate_address_space`
    /// language feature) globals it statically accesses. `0` means the
    /// entry point declares/uses no immediates (including a module that
    /// merely declares one unused by the entry point). Errors if
    /// `entry_point` does not name an entry point in the module.
    ///
    /// Memoized per entry-point name (including the "entry point not found"
    /// error), so a repeated call for the same entry point never re-crosses
    /// the FFI boundary.
    pub(crate) fn immediate_data_size(&self, entry_point: &str) -> Result<u32, String> {
        // See the matching comment on `entry_point_io`'s lock above: a
        // poisoned lock does not imply an inconsistent cache, so recover
        // rather than panic (no panics in library code, CLAUDE.md).
        let mut cache = self
            .immediate_data_size_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(entry_point) {
            return cached.clone();
        }
        let computed = self
            .program
            .immediate_data_size(entry_point)
            .map_err(|e| e.to_string());
        cache.insert(entry_point.to_owned(), computed.clone());
        computed
    }

    /// Returns `entry_point`'s required immediate-data slots as a bitmask.
    ///
    /// Bit N corresponds to bytes `[4*N, 4*N+4)` of the user immediate block.
    /// This is Tint's `Inspector::GetImmediateBlockInfo` result: non-padding
    /// words of statically referenced `var<immediate>` variables are set;
    /// struct/matrix padding words are not. Errors if `entry_point` does not
    /// name an entry point in the module.
    pub(crate) fn immediate_data_used_slots(&self, entry_point: &str) -> Result<u64, String> {
        // See the matching comment on `entry_point_io`'s lock above: a
        // poisoned lock does not imply an inconsistent cache, so recover
        // rather than panic (no panics in library code, CLAUDE.md).
        let mut cache = self
            .immediate_data_used_slots_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(entry_point) {
            return cached.clone();
        }
        let computed = self
            .program
            .immediate_data_used_slots(entry_point)
            .map_err(|e| e.to_string());
        cache.insert(entry_point.to_owned(), computed.clone());
        computed
    }

    /// Returns fragment builtins reflected by the validated shader module for
    /// a single `entry_point`, or `None` if no fragment entry point with that
    /// name exists. Both call sites (`frag_depth` / `sample_mask` output
    /// checks) look up exactly one entry point.
    pub(crate) fn fragment_builtins(&self, entry_point: &str) -> Option<ReflectedFragmentBuiltins> {
        self.fragment_builtins_cache
            .get_or_init(|| {
                self.raw_entry_points()
                    .iter()
                    .filter(|entry| entry.stage == yawgpu_tint::PipelineStage::Fragment)
                    .map(|entry| ReflectedFragmentBuiltins {
                        entry_point: entry.name.clone(),
                        frag_depth: entry.frag_depth_used,
                        sample_mask: entry.sample_mask_used,
                    })
                    .collect::<Vec<_>>()
            })
            .iter()
            .find(|builtins| builtins.entry_point == entry_point)
            .cloned()
    }

    /// Returns the `@color(N)` framebuffer-fetch slots read by the given fragment entry point.
    ///
    /// Slots are ascending. Returns empty if the shader uses no framebuffer fetch.
    pub(crate) fn fragment_color_inputs(&self, entry_point: &str) -> Vec<u32> {
        let mut slots = self
            .program
            .entry_point_inputs(entry_point)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|variable| variable.color)
            .collect::<Vec<_>>();
        slots.sort_unstable();
        slots.dedup();
        slots
    }

    /// Returns whether the given fragment entry point needs the Vulkan
    /// pixel-center polyfill for `@builtin(position)`.
    ///
    /// WebGPU requires `@builtin(position)` in a fragment shader to always be
    /// the pixel-center (fragment) coordinate, never a sample position. Under
    /// Vulkan sample-rate shading the SPIR-V `FragCoord` builtin instead
    /// reflects the covered sample's location, so it must be reconstructed.
    /// This mirrors Dawn's `RenderPipeline::NeedsPixelCenterPolyfill`
    /// (`UseSampleRateShading() && UsesFragPosition()`): the polyfill is needed
    /// only when the fragment reads `@builtin(position)` AND sample-rate shading
    /// is active — i.e. `sample_count > 1` and the fragment uses a
    /// `@interpolate(_, sample)` input, `@builtin(sample_index)`, or framebuffer
    /// fetch (all of which force per-sample fragment invocation).
    pub(crate) fn fragment_needs_pixel_center_polyfill(
        &self,
        entry_point: &str,
        sample_count: u32,
    ) -> bool {
        if sample_count <= 1 {
            return false;
        }
        let Some(entry) = self.raw_entry_points().iter().find(|entry| {
            entry.name == entry_point && entry.stage == yawgpu_tint::PipelineStage::Fragment
        }) else {
            return false;
        };
        if !entry.frag_position_used {
            return false;
        }
        let inputs = self
            .program
            .entry_point_inputs(entry_point)
            .unwrap_or_default();
        let uses_sample_interpolant = inputs.iter().any(|variable| {
            variable.interpolation_sampling == yawgpu_tint::InterpolationSampling::Sample
        });
        let uses_framebuffer_fetch = inputs.iter().any(|variable| variable.color.is_some());
        uses_sample_interpolant || entry.sample_index_used || uses_framebuffer_fetch
    }

    /// Returns whether this fragment needs the viewport depth-range immediates
    /// for the pixel-center polyfill or shader-written depth with clipping enabled.
    pub(crate) fn fragment_needs_depth_range(
        &self,
        entry_point: &str,
        sample_count: u32,
        unclipped_depth: bool,
    ) -> bool {
        !unclipped_depth
            && (self.fragment_needs_pixel_center_polyfill(entry_point, sample_count)
                || self
                    .fragment_builtins(entry_point)
                    .is_some_and(|builtins| builtins.frag_depth))
    }

    /// Returns the lowest inter-stage `@location` index not used by the given
    /// vertex entry point's outputs.
    ///
    /// The pixel-center polyfill adds a `center_pos` inter-stage varying carried
    /// from the vertex stage to the fragment stage, so it needs a free location.
    /// Fragment inputs are a subset of vertex outputs, so a location free in the
    /// vertex outputs is also free in the fragment inputs (matching Dawn, which
    /// scans the vertex stage's used inter-stage variables). The search is
    /// bounded by the output count, so a free index in `0..=len` always exists.
    pub(crate) fn free_inter_stage_location(&self, vertex_entry_point: &str) -> u32 {
        let used = self
            .program
            .entry_point_outputs(vertex_entry_point)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|variable| variable.location)
            .collect::<HashSet<u32>>();
        (0..=used.len() as u32)
            .find(|location| !used.contains(location))
            .unwrap_or(used.len() as u32)
    }

    /// Returns true when the fragment entry point writes a second dual-source
    /// blend output (`@location(0) @blend_src(1)`).
    pub(crate) fn fragment_writes_blend_src_1(&self, entry_point: &str) -> bool {
        self.program
            .entry_point_outputs(entry_point)
            .unwrap_or_default()
            .into_iter()
            .any(|variable| variable.blend_src == Some(1))
    }

    /// Returns the vertex clip-distances array size reflected for `entry_point`.
    pub(crate) fn vertex_clip_distances_size(&self, entry_point: &str) -> u32 {
        self.raw_entry_points()
            .iter()
            .find(|entry| {
                entry.stage == yawgpu_tint::PipelineStage::Vertex && entry.name == entry_point
            })
            .and_then(|entry| entry.clip_distances_size)
            .unwrap_or(0)
    }

    /// Returns module override indices referenced by this entry point.
    pub(crate) fn entry_point_override_indices(
        &self,
        entry_point: &str,
    ) -> Result<Vec<usize>, String> {
        self.entry_point_override_indices_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(entry_point.to_owned())
            .or_insert_with(|| {
                #[cfg(test)]
                self.entry_point_override_misses
                    .fetch_add(1, Ordering::Relaxed);
                let ids = self
                    .program
                    .entry_point_override_ids(entry_point)
                    .map_err(|err| err.to_string())?;
                let overrides = self.raw_overrides()?;
                Ok(overrides
                    .iter()
                    .enumerate()
                    .filter_map(|(index, ov)| ids.contains(&ov.id).then_some(index))
                    .collect())
            })
            .clone()
    }

    fn raw_overrides(&self) -> Result<&[yawgpu_tint::Override], String> {
        self.raw_overrides_cache
            .get_or_init(|| self.program.overrides().map_err(|err| err.to_string()))
            .as_deref()
            .map_err(Clone::clone)
    }

    /// Returns overrides reflected by the validated shader module, memoized once.
    pub(crate) fn overrides(&self) -> Vec<ReflectedOverride> {
        self.overrides_cache
            .get_or_init(|| {
                self.raw_overrides()
                    .unwrap_or_default()
                    .iter()
                    .cloned()
                    .map(reflected_override)
                    .collect()
            })
            .clone()
    }
}

fn shader_stage(stage: yawgpu_tint::PipelineStage) -> ShaderStage {
    match stage {
        yawgpu_tint::PipelineStage::Vertex => ShaderStage::Vertex,
        yawgpu_tint::PipelineStage::Fragment => ShaderStage::Fragment,
        yawgpu_tint::PipelineStage::Compute => ShaderStage::Compute,
    }
}

fn override_values(constants: &PipelineConstants) -> Vec<yawgpu_tint::OverrideValue> {
    constants
        .constants
        .iter()
        .map(|(name, value)| yawgpu_tint::OverrideValue {
            name: name.clone(),
            value: *value,
        })
        .collect()
}

fn tint_vertex_buffers(
    vertex_buffers: &[MslVertexBufferBinding],
) -> Result<Vec<yawgpu_tint::VertexBuffer>, String> {
    vertex_buffers
        .iter()
        .map(|buffer| {
            let array_stride = u32::try_from(buffer.array_stride)
                .map_err(|_| "MSL vertex buffer array stride exceeds u32".to_owned())?;
            let attributes = buffer
                .attributes
                .iter()
                .map(|attribute| {
                    let offset = u32::try_from(attribute.offset)
                        .map_err(|_| "MSL vertex attribute offset exceeds u32".to_owned())?;
                    Ok(yawgpu_tint::VertexAttribute {
                        format: tint_vertex_format(attribute.format),
                        offset,
                        shader_location: attribute.shader_location,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(yawgpu_tint::VertexBuffer {
                slot: buffer.slot,
                metal_index: buffer.metal_index,
                array_stride,
                step_mode: tint_vertex_step_mode(buffer.step_mode),
                attributes,
            })
        })
        .collect()
}

fn tint_vertex_step_mode(step_mode: MslVertexStepMode) -> yawgpu_tint::VertexStepMode {
    match step_mode {
        MslVertexStepMode::Vertex => yawgpu_tint::VertexStepMode::Vertex,
        MslVertexStepMode::Instance => yawgpu_tint::VertexStepMode::Instance,
    }
}

fn tint_vertex_format(format: MslVertexFormat) -> yawgpu_tint::VertexFormat {
    match format {
        MslVertexFormat::Uint8 => yawgpu_tint::VertexFormat::Uint8,
        MslVertexFormat::Uint8x2 => yawgpu_tint::VertexFormat::Uint8x2,
        MslVertexFormat::Uint8x4 => yawgpu_tint::VertexFormat::Uint8x4,
        MslVertexFormat::Sint8 => yawgpu_tint::VertexFormat::Sint8,
        MslVertexFormat::Sint8x2 => yawgpu_tint::VertexFormat::Sint8x2,
        MslVertexFormat::Sint8x4 => yawgpu_tint::VertexFormat::Sint8x4,
        MslVertexFormat::Unorm8 => yawgpu_tint::VertexFormat::Unorm8,
        MslVertexFormat::Unorm8x2 => yawgpu_tint::VertexFormat::Unorm8x2,
        MslVertexFormat::Unorm8x4 => yawgpu_tint::VertexFormat::Unorm8x4,
        MslVertexFormat::Snorm8 => yawgpu_tint::VertexFormat::Snorm8,
        MslVertexFormat::Snorm8x2 => yawgpu_tint::VertexFormat::Snorm8x2,
        MslVertexFormat::Snorm8x4 => yawgpu_tint::VertexFormat::Snorm8x4,
        MslVertexFormat::Uint16 => yawgpu_tint::VertexFormat::Uint16,
        MslVertexFormat::Uint16x2 => yawgpu_tint::VertexFormat::Uint16x2,
        MslVertexFormat::Uint16x4 => yawgpu_tint::VertexFormat::Uint16x4,
        MslVertexFormat::Sint16 => yawgpu_tint::VertexFormat::Sint16,
        MslVertexFormat::Sint16x2 => yawgpu_tint::VertexFormat::Sint16x2,
        MslVertexFormat::Sint16x4 => yawgpu_tint::VertexFormat::Sint16x4,
        MslVertexFormat::Unorm16 => yawgpu_tint::VertexFormat::Unorm16,
        MslVertexFormat::Unorm16x2 => yawgpu_tint::VertexFormat::Unorm16x2,
        MslVertexFormat::Unorm16x4 => yawgpu_tint::VertexFormat::Unorm16x4,
        MslVertexFormat::Snorm16 => yawgpu_tint::VertexFormat::Snorm16,
        MslVertexFormat::Snorm16x2 => yawgpu_tint::VertexFormat::Snorm16x2,
        MslVertexFormat::Snorm16x4 => yawgpu_tint::VertexFormat::Snorm16x4,
        MslVertexFormat::Float16 => yawgpu_tint::VertexFormat::Float16,
        MslVertexFormat::Float16x2 => yawgpu_tint::VertexFormat::Float16x2,
        MslVertexFormat::Float16x4 => yawgpu_tint::VertexFormat::Float16x4,
        MslVertexFormat::Float32 => yawgpu_tint::VertexFormat::Float32,
        MslVertexFormat::Float32x2 => yawgpu_tint::VertexFormat::Float32x2,
        MslVertexFormat::Float32x3 => yawgpu_tint::VertexFormat::Float32x3,
        MslVertexFormat::Float32x4 => yawgpu_tint::VertexFormat::Float32x4,
        MslVertexFormat::Uint32 => yawgpu_tint::VertexFormat::Uint32,
        MslVertexFormat::Uint32x2 => yawgpu_tint::VertexFormat::Uint32x2,
        MslVertexFormat::Uint32x3 => yawgpu_tint::VertexFormat::Uint32x3,
        MslVertexFormat::Uint32x4 => yawgpu_tint::VertexFormat::Uint32x4,
        MslVertexFormat::Sint32 => yawgpu_tint::VertexFormat::Sint32,
        MslVertexFormat::Sint32x2 => yawgpu_tint::VertexFormat::Sint32x2,
        MslVertexFormat::Sint32x3 => yawgpu_tint::VertexFormat::Sint32x3,
        MslVertexFormat::Sint32x4 => yawgpu_tint::VertexFormat::Sint32x4,
        MslVertexFormat::Unorm10_10_10_2 => yawgpu_tint::VertexFormat::Unorm10_10_10_2,
        MslVertexFormat::Unorm8x4Bgra => yawgpu_tint::VertexFormat::Unorm8x4Bgra,
        MslVertexFormat::Snorm10_10_10_2 => yawgpu_tint::VertexFormat::Snorm10_10_10_2,
    }
}

fn tint_bindings_for_msl(
    binding_map: &MslBindingMap,
    resource_bindings: &[ReflectedResourceBinding],
    subpass_color_slots: &[((u32, u32), u32)],
) -> Result<yawgpu_tint::Bindings, String> {
    let resources = resource_bindings
        .iter()
        .map(|binding| ((binding.group, binding.binding), &binding.kind))
        .collect::<HashMap<_, _>>();
    let mut bindings = yawgpu_tint::Bindings::default();
    for binding in &binding_map.resources {
        let remap = yawgpu_tint::BindingRemap {
            group: binding.group,
            binding: binding.binding,
            dst_group: 0,
            dst_binding: binding.metal_index,
        };
        match binding.kind {
            MslResourceBindingKind::Buffer => {
                match resources.get(&(binding.group, binding.binding)).copied() {
                    Some(ReflectedResourceBindingKind::Buffer(ReflectedBufferType::Uniform)) => {
                        bindings.uniform.push(remap);
                    }
                    Some(ReflectedResourceBindingKind::Buffer(
                        ReflectedBufferType::Storage | ReflectedBufferType::ReadOnlyStorage,
                    )) => {
                        bindings.storage.push(remap);
                    }
                    Some(_) => {
                        return Err(
                            "MSL buffer binding map entry does not match reflected resource kind"
                                .to_owned(),
                        );
                    }
                    None => {}
                }
            }
            MslResourceBindingKind::Texture => {
                match resources.get(&(binding.group, binding.binding)).copied() {
                    Some(ReflectedResourceBindingKind::StorageTexture { .. }) => {
                        bindings.storage_texture.push(remap);
                    }
                    Some(ReflectedResourceBindingKind::Texture { .. }) => {
                        bindings.texture.push(remap);
                    }
                    Some(_) => {
                        return Err(
                            "MSL texture binding map entry does not match reflected resource kind"
                                .to_owned(),
                        );
                    }
                    None => {}
                }
            }
            MslResourceBindingKind::Sampler => {
                match resources.get(&(binding.group, binding.binding)).copied() {
                    Some(ReflectedResourceBindingKind::Sampler { .. }) => {
                        bindings.sampler.push(remap);
                    }
                    Some(_) => {
                        return Err(
                            "MSL sampler binding map entry does not match reflected resource kind"
                                .to_owned(),
                        );
                    }
                    None => {}
                }
            }
            MslResourceBindingKind::ExternalTexture => {
                match resources.get(&(binding.group, binding.binding)).copied() {
                    Some(ReflectedResourceBindingKind::ExternalTexture) => {
                        let params_slot = binding.ext_params_buffer_slot.ok_or_else(|| {
                            "MSL external texture binding is missing its params buffer slot"
                                .to_owned()
                        })?;
                        bindings
                            .external_texture
                            .push(yawgpu_tint::ExternalTextureRemap {
                                group: binding.group,
                                binding: binding.binding,
                                dst_group: 0,
                                plane0_slot: binding.metal_index,
                                plane1_slot: binding.metal_index + 1,
                                params_slot,
                            });
                    }
                    Some(_) => {
                        return Err(
                            "MSL external texture binding map entry does not match reflected resource kind"
                                .to_owned(),
                        );
                    }
                    None => {}
                }
            }
        }
    }
    bindings.input_attachment_color_index = subpass_color_slots
        .iter()
        .map(
            |&((group, binding), color_slot)| yawgpu_tint::InputAttachmentColorIndex {
                group,
                binding,
                color_slot,
            },
        )
        .collect();
    Ok(bindings)
}

/// Returns flat GLES binding remaps for Tint and the HAL.
///
/// GLES has a flat binding namespace per resource class, while WGSL uses
/// `(group, binding)`. Assign each resource class a deterministic dense
/// sequence sorted by `(group, binding)` and force `dst_group = 0`. UBO,
/// SSBO, and image remaps are also returned for the HAL because those GL calls
/// consume the binding number directly. Sampled textures and samplers still
/// bind through Tint's linked uniform names, but they participate in the Tint
/// remap so combined-sampler lowering stays deterministic across groups.
///
/// Tint's GLES texture-metadata UBO is placed by the shim at the next free
/// uniform-buffer binding after `bindings.uniform`, so dense user UBOs
/// naturally reserve that following binding for the internal block.
#[cfg(feature = "gles")]
pub(crate) fn glsl_binding_info(
    resource_bindings: &[ReflectedResourceBinding],
) -> Result<GlslBindingInfo, String> {
    let mut uniforms = BTreeSet::new();
    let mut storages = BTreeSet::new();
    let mut textures = BTreeSet::new();
    let mut storage_textures = BTreeSet::new();
    let mut samplers = BTreeSet::new();
    for binding in resource_bindings {
        let point = (binding.group, binding.binding);
        match binding.kind {
            ReflectedResourceBindingKind::Buffer(ReflectedBufferType::Uniform) => {
                uniforms.insert(point);
            }
            ReflectedResourceBindingKind::Buffer(
                ReflectedBufferType::Storage | ReflectedBufferType::ReadOnlyStorage,
            ) => {
                storages.insert(point);
            }
            ReflectedResourceBindingKind::Texture { .. } => {
                textures.insert(point);
            }
            ReflectedResourceBindingKind::StorageTexture { .. } => {
                storage_textures.insert(point);
            }
            ReflectedResourceBindingKind::Sampler { .. } => {
                samplers.insert(point);
            }
            _ => {}
        }
    }

    let mut bindings = yawgpu_tint::Bindings::default();
    let mut hal_remaps = Vec::new();
    let mut key = Vec::new();
    append_glsl_remaps(
        &mut bindings.uniform,
        &uniforms,
        GlslBindingClass::Uniform,
        Some(yawgpu_hal::HalGlesBindingClass::UniformBuffer),
        &mut hal_remaps,
        &mut key,
    )?;
    append_glsl_remaps(
        &mut bindings.storage,
        &storages,
        GlslBindingClass::Storage,
        Some(yawgpu_hal::HalGlesBindingClass::StorageBuffer),
        &mut hal_remaps,
        &mut key,
    )?;
    append_glsl_remaps(
        &mut bindings.texture,
        &textures,
        GlslBindingClass::Texture,
        None,
        &mut hal_remaps,
        &mut key,
    )?;
    append_glsl_remaps(
        &mut bindings.storage_texture,
        &storage_textures,
        GlslBindingClass::StorageTexture,
        Some(yawgpu_hal::HalGlesBindingClass::StorageTexture),
        &mut hal_remaps,
        &mut key,
    )?;
    append_glsl_remaps(
        &mut bindings.sampler,
        &samplers,
        GlslBindingClass::Sampler,
        None,
        &mut hal_remaps,
        &mut key,
    )?;

    Ok(GlslBindingInfo {
        tint: bindings,
        hal_remaps,
        key,
    })
}

#[cfg(feature = "gles")]
fn append_glsl_remaps(
    tint_remaps: &mut Vec<yawgpu_tint::BindingRemap>,
    points: &BTreeSet<(u32, u32)>,
    class: GlslBindingClass,
    hal_class: Option<yawgpu_hal::HalGlesBindingClass>,
    hal_remaps: &mut Vec<yawgpu_hal::HalGlesBindingRemap>,
    key: &mut Vec<GlslBindingKeyEntry>,
) -> Result<(), String> {
    for (flat_binding, &(group, binding)) in points.iter().enumerate() {
        let flat_binding = u32::try_from(flat_binding)
            .map_err(|_| "GLES flat binding number exceeds u32 range".to_owned())?;
        tint_remaps.push(yawgpu_tint::BindingRemap {
            group,
            binding,
            dst_group: 0,
            dst_binding: flat_binding,
        });
        if let Some(class) = hal_class {
            hal_remaps.push(yawgpu_hal::HalGlesBindingRemap::new(
                group,
                binding,
                class,
                flat_binding,
            ));
        }
        key.push(GlslBindingKeyEntry {
            class,
            group,
            binding,
            dst_binding: flat_binding,
        });
    }
    Ok(())
}

#[cfg(feature = "gles")]
fn hal_combined_sampler(combined: yawgpu_tint::CombinedSampler) -> yawgpu_hal::HalCombinedSampler {
    yawgpu_hal::HalCombinedSampler {
        glsl_uniform_name: combined.glsl_uniform_name,
        texture_group: combined.texture_group,
        texture_binding: combined.texture_binding,
        sampler_group: combined.sampler_group,
        sampler_binding: combined.sampler_binding,
        uses_placeholder_sampler: combined.uses_placeholder_sampler,
    }
}

#[cfg(feature = "gles")]
fn hal_texture_metadata_slots(
    slots: Vec<yawgpu_tint::TextureMetadataSlot>,
    remaps: &[yawgpu_tint::BindingRemap],
) -> Result<Vec<yawgpu_hal::HalTextureMetadataSlot>, String> {
    slots
        .into_iter()
        .map(|slot| {
            if slot.group != 0 {
                return Err(format!(
                    "GLES texture metadata slot uses unsupported post-remap group {}",
                    slot.group
                ));
            }
            let remap = remaps
                .iter()
                .find(|remap| remap.dst_group == slot.group && remap.dst_binding == slot.binding)
                .ok_or_else(|| {
                    format!(
                        "GLES texture metadata slot binding {}:{} was not found in texture remaps",
                        slot.group, slot.binding
                    )
                })?;
            Ok(yawgpu_hal::HalTextureMetadataSlot {
                offset: slot.offset,
                texture_group: remap.group,
                texture_binding: remap.binding,
            })
        })
        .collect()
}

fn reflected_resource_binding(
    binding: yawgpu_tint::ResourceBinding,
) -> Result<ReflectedResourceBinding, String> {
    Ok(ReflectedResourceBinding {
        group: binding.group,
        binding: binding.binding,
        kind: resource_binding_kind(&binding)?,
        min_binding_size: binding.size,
    })
}

fn resource_binding_kind(
    binding: &yawgpu_tint::ResourceBinding,
) -> Result<ReflectedResourceBindingKind, String> {
    match binding.resource_type {
        yawgpu_tint::ResourceType::UniformBuffer => Ok(ReflectedResourceBindingKind::Buffer(
            ReflectedBufferType::Uniform,
        )),
        yawgpu_tint::ResourceType::StorageBuffer => Ok(ReflectedResourceBindingKind::Buffer(
            ReflectedBufferType::Storage,
        )),
        yawgpu_tint::ResourceType::ReadOnlyStorageBuffer => Ok(
            ReflectedResourceBindingKind::Buffer(ReflectedBufferType::ReadOnlyStorage),
        ),
        yawgpu_tint::ResourceType::Sampler => Ok(ReflectedResourceBindingKind::Sampler {
            comparison: binding.sampler_type == yawgpu_tint::SamplerType::Comparison,
        }),
        yawgpu_tint::ResourceType::SampledTexture => Ok(texture_binding_kind(binding, false, true)),
        yawgpu_tint::ResourceType::MultisampledTexture => {
            Ok(texture_binding_kind(binding, true, true))
        }
        yawgpu_tint::ResourceType::DepthTexture => Ok(depth_texture_binding_kind(binding, false)),
        yawgpu_tint::ResourceType::DepthMultisampledTexture => {
            Ok(depth_texture_binding_kind(binding, true))
        }
        yawgpu_tint::ResourceType::WriteOnlyStorageTexture => Ok(storage_texture_binding_kind(
            binding,
            ReflectedStorageTextureAccess {
                read: false,
                write: true,
            },
        )?),
        yawgpu_tint::ResourceType::ReadOnlyStorageTexture => Ok(storage_texture_binding_kind(
            binding,
            ReflectedStorageTextureAccess {
                read: true,
                write: false,
            },
        )?),
        yawgpu_tint::ResourceType::ReadWriteStorageTexture => Ok(storage_texture_binding_kind(
            binding,
            ReflectedStorageTextureAccess {
                read: true,
                write: true,
            },
        )?),
        yawgpu_tint::ResourceType::ExternalTexture => {
            Ok(ReflectedResourceBindingKind::ExternalTexture)
        }
        yawgpu_tint::ResourceType::ReadOnlyTexelBuffer
        | yawgpu_tint::ResourceType::ReadWriteTexelBuffer => {
            Err("tint: unsupported reflected resource binding type".to_owned())
        }
        #[cfg(feature = "tiled")]
        yawgpu_tint::ResourceType::InputAttachment => Ok(input_attachment_binding_kind(binding)),
        #[cfg(not(feature = "tiled"))]
        yawgpu_tint::ResourceType::InputAttachment => {
            Err("tint: unsupported reflected resource binding type".to_owned())
        }
    }
}

#[cfg(feature = "tiled")]
fn input_attachment_binding_kind(
    binding: &yawgpu_tint::ResourceBinding,
) -> ReflectedResourceBindingKind {
    ReflectedResourceBindingKind::InputAttachment {
        sample_kind: sampled_kind(binding.sampled_kind),
        multisampled: binding.resource_type == yawgpu_tint::ResourceType::MultisampledTexture,
    }
}

fn texture_binding_kind(
    binding: &yawgpu_tint::ResourceBinding,
    multisampled: bool,
    sampled: bool,
) -> ReflectedResourceBindingKind {
    ReflectedResourceBindingKind::Texture {
        sampled,
        sample_kind: sampled_kind(binding.sampled_kind),
        sample_usage: texture_sample_usage(binding.sample_usage),
        view_dimension: texture_view_dimension(binding.dim),
        multisampled,
    }
}

fn depth_texture_binding_kind(
    binding: &yawgpu_tint::ResourceBinding,
    multisampled: bool,
) -> ReflectedResourceBindingKind {
    ReflectedResourceBindingKind::Texture {
        sampled: false,
        sample_kind: None,
        sample_usage: texture_sample_usage(binding.sample_usage),
        view_dimension: texture_view_dimension(binding.dim),
        multisampled,
    }
}

fn texture_sample_usage(usage: yawgpu_tint::TextureSampleUsage) -> ReflectedTextureSampleUsage {
    match usage {
        yawgpu_tint::TextureSampleUsage::Load => ReflectedTextureSampleUsage::Load,
        yawgpu_tint::TextureSampleUsage::Sample => ReflectedTextureSampleUsage::Sample,
        yawgpu_tint::TextureSampleUsage::Gather => ReflectedTextureSampleUsage::Gather,
    }
}

fn storage_texture_binding_kind(
    binding: &yawgpu_tint::ResourceBinding,
    access: ReflectedStorageTextureAccess,
) -> Result<ReflectedResourceBindingKind, String> {
    Ok(ReflectedResourceBindingKind::StorageTexture {
        format: texel_format(binding.texel_format)?,
        access,
        view_dimension: texture_view_dimension(binding.dim),
    })
}

fn sampled_kind(kind: yawgpu_tint::SampledKind) -> Option<ReflectedTypeScalarClass> {
    match kind {
        yawgpu_tint::SampledKind::Float
        | yawgpu_tint::SampledKind::Filterable
        | yawgpu_tint::SampledKind::Unfilterable
        | yawgpu_tint::SampledKind::UnknownFilterable => Some(ReflectedTypeScalarClass::Float),
        yawgpu_tint::SampledKind::UInt => Some(ReflectedTypeScalarClass::Uint),
        yawgpu_tint::SampledKind::SInt => Some(ReflectedTypeScalarClass::Sint),
    }
}

fn texture_view_dimension(dim: yawgpu_tint::TextureDimension) -> ReflectedTextureViewDimension {
    match dim {
        yawgpu_tint::TextureDimension::D1 => ReflectedTextureViewDimension::D1,
        yawgpu_tint::TextureDimension::D2 => ReflectedTextureViewDimension::D2,
        yawgpu_tint::TextureDimension::D2Array => ReflectedTextureViewDimension::D2Array,
        yawgpu_tint::TextureDimension::D3 => ReflectedTextureViewDimension::D3,
        yawgpu_tint::TextureDimension::Cube => ReflectedTextureViewDimension::Cube,
        yawgpu_tint::TextureDimension::CubeArray => ReflectedTextureViewDimension::CubeArray,
        yawgpu_tint::TextureDimension::None => ReflectedTextureViewDimension::D2,
    }
}

fn reflected_io_location(variable: yawgpu_tint::StageVariable) -> Option<ReflectedIoLocation> {
    Some(ReflectedIoLocation {
        location: variable.location?,
        ty: reflected_stage_variable_type(variable.component_type, variable.composition_type)?,
        interpolation: reflected_interpolation(variable.interpolation_type),
        sampling: reflected_sampling(variable.interpolation_sampling),
    })
}

fn reflected_stage_variable_type(
    component: yawgpu_tint::ComponentType,
    composition: yawgpu_tint::CompositionType,
) -> Option<ReflectedTypeClass> {
    let (scalar, width) = match component {
        yawgpu_tint::ComponentType::F32 => (ReflectedTypeScalarClass::Float, 4),
        yawgpu_tint::ComponentType::U32 => (ReflectedTypeScalarClass::Uint, 4),
        yawgpu_tint::ComponentType::I32 => (ReflectedTypeScalarClass::Sint, 4),
        yawgpu_tint::ComponentType::F16 => (ReflectedTypeScalarClass::Float, 2),
        yawgpu_tint::ComponentType::Unknown => return None,
    };
    let components = match composition {
        yawgpu_tint::CompositionType::Scalar => 1,
        yawgpu_tint::CompositionType::Vec2 => 2,
        yawgpu_tint::CompositionType::Vec3 => 3,
        yawgpu_tint::CompositionType::Vec4 => 4,
        yawgpu_tint::CompositionType::Unknown => return None,
    };
    Some(ReflectedTypeClass {
        scalar,
        components,
        width,
    })
}

fn reflected_interpolation(
    interpolation: yawgpu_tint::InterpolationType,
) -> Option<ReflectedInterpolation> {
    match interpolation {
        yawgpu_tint::InterpolationType::Perspective => Some(ReflectedInterpolation::Perspective),
        yawgpu_tint::InterpolationType::Linear => Some(ReflectedInterpolation::Linear),
        yawgpu_tint::InterpolationType::Flat => Some(ReflectedInterpolation::Flat),
        yawgpu_tint::InterpolationType::Unknown => None,
    }
}

fn reflected_sampling(sampling: yawgpu_tint::InterpolationSampling) -> Option<ReflectedSampling> {
    match sampling {
        yawgpu_tint::InterpolationSampling::None | yawgpu_tint::InterpolationSampling::Unknown => {
            None
        }
        yawgpu_tint::InterpolationSampling::Center => Some(ReflectedSampling::Center),
        yawgpu_tint::InterpolationSampling::Centroid => Some(ReflectedSampling::Centroid),
        yawgpu_tint::InterpolationSampling::Sample => Some(ReflectedSampling::Sample),
        yawgpu_tint::InterpolationSampling::First => Some(ReflectedSampling::First),
        yawgpu_tint::InterpolationSampling::Either => Some(ReflectedSampling::Either),
    }
}

fn input_inter_stage_builtin_count(entry: &yawgpu_tint::EntryPoint) -> u32 {
    if entry.stage == yawgpu_tint::PipelineStage::Compute {
        return 0;
    }
    // WebGPU counts these stage-input builtins against
    // `maxInterStageShaderVariables`: front_facing, sample_index, input
    // sample_mask, primitive_index, subgroup_invocation_id, and subgroup_size.
    // Tint reflects each as an entry-point boolean; position and all other
    // builtins are intentionally excluded from this count.
    u32::from(entry.front_facing_used)
        + u32::from(entry.sample_index_used)
        + u32::from(entry.input_sample_mask_used)
        + u32::from(entry.primitive_index_used)
        + u32::from(entry.subgroup_invocation_id_used)
        + u32::from(entry.subgroup_size_used)
}

fn texel_format(format: yawgpu_tint::TexelFormat) -> Result<String, String> {
    let name = match format {
        yawgpu_tint::TexelFormat::R8Snorm => "R8Snorm",
        yawgpu_tint::TexelFormat::R8Uint => "R8Uint",
        yawgpu_tint::TexelFormat::R8Sint => "R8Sint",
        yawgpu_tint::TexelFormat::Rg8Unorm => "Rg8Unorm",
        yawgpu_tint::TexelFormat::Rg8Snorm => "Rg8Snorm",
        yawgpu_tint::TexelFormat::Rg8Uint => "Rg8Uint",
        yawgpu_tint::TexelFormat::Rg8Sint => "Rg8Sint",
        yawgpu_tint::TexelFormat::R16Unorm => "R16Unorm",
        yawgpu_tint::TexelFormat::R16Snorm => "R16Snorm",
        yawgpu_tint::TexelFormat::R16Uint => "R16Uint",
        yawgpu_tint::TexelFormat::R16Sint => "R16Sint",
        yawgpu_tint::TexelFormat::R16Float => "R16Float",
        yawgpu_tint::TexelFormat::Rg16Unorm => "Rg16Unorm",
        yawgpu_tint::TexelFormat::Rg16Snorm => "Rg16Snorm",
        yawgpu_tint::TexelFormat::Rg16Uint => "Rg16Uint",
        yawgpu_tint::TexelFormat::Rg16Sint => "Rg16Sint",
        yawgpu_tint::TexelFormat::Rg16Float => "Rg16Float",
        yawgpu_tint::TexelFormat::Bgra8Unorm => "Bgra8Unorm",
        yawgpu_tint::TexelFormat::Rgba8Unorm => "Rgba8Unorm",
        yawgpu_tint::TexelFormat::Rgba8Snorm => "Rgba8Snorm",
        yawgpu_tint::TexelFormat::Rgba8Uint => "Rgba8Uint",
        yawgpu_tint::TexelFormat::Rgba8Sint => "Rgba8Sint",
        yawgpu_tint::TexelFormat::Rgba16Unorm => "Rgba16Unorm",
        yawgpu_tint::TexelFormat::Rgba16Snorm => "Rgba16Snorm",
        yawgpu_tint::TexelFormat::Rgba16Uint => "Rgba16Uint",
        yawgpu_tint::TexelFormat::Rgba16Sint => "Rgba16Sint",
        yawgpu_tint::TexelFormat::Rgba16Float => "Rgba16Float",
        yawgpu_tint::TexelFormat::R32Uint => "R32Uint",
        yawgpu_tint::TexelFormat::R32Sint => "R32Sint",
        yawgpu_tint::TexelFormat::R32Float => "R32Float",
        yawgpu_tint::TexelFormat::Rg32Uint => "Rg32Uint",
        yawgpu_tint::TexelFormat::Rg32Sint => "Rg32Sint",
        yawgpu_tint::TexelFormat::Rg32Float => "Rg32Float",
        yawgpu_tint::TexelFormat::Rgba32Uint => "Rgba32Uint",
        yawgpu_tint::TexelFormat::Rgba32Sint => "Rgba32Sint",
        yawgpu_tint::TexelFormat::Rgba32Float => "Rgba32Float",
        yawgpu_tint::TexelFormat::R8Unorm => "R8Unorm",
        yawgpu_tint::TexelFormat::Rgb10A2Uint => "Rgb10a2Uint",
        yawgpu_tint::TexelFormat::Rgb10A2Unorm => "Rgb10a2Unorm",
        yawgpu_tint::TexelFormat::Rg11B10Ufloat => "Rg11b10Ufloat",
        yawgpu_tint::TexelFormat::None => {
            return Err("tint: storage texture has no texel format".to_owned());
        }
    };
    Ok(name.to_owned())
}

fn reflected_override(override_: yawgpu_tint::Override) -> ReflectedOverride {
    let ty = match override_.type_class {
        yawgpu_tint::OverrideType::Bool => ReflectedTypeClass {
            scalar: ReflectedTypeScalarClass::Bool,
            components: 1,
            width: 1,
        },
        yawgpu_tint::OverrideType::Float32 => ReflectedTypeClass {
            scalar: ReflectedTypeScalarClass::Float,
            components: 1,
            width: 4,
        },
        yawgpu_tint::OverrideType::Uint32 => ReflectedTypeClass {
            scalar: ReflectedTypeScalarClass::Uint,
            components: 1,
            width: 4,
        },
        yawgpu_tint::OverrideType::Int32 => ReflectedTypeClass {
            scalar: ReflectedTypeScalarClass::Sint,
            components: 1,
            width: 4,
        },
        yawgpu_tint::OverrideType::Float16 => ReflectedTypeClass {
            scalar: ReflectedTypeScalarClass::Float,
            components: 1,
            width: 2,
        },
    };
    let default_value = override_.has_default.then_some(match override_.type_class {
        yawgpu_tint::OverrideType::Bool => {
            ReflectedOverrideValue::Bool(override_.default_value != 0.0)
        }
        _ => ReflectedOverrideValue::Number(override_.default_value),
    });

    ReflectedOverride {
        name: (!override_.name.is_empty()).then_some(override_.name),
        // Only surface the id when `@id` is explicit, matching the default
        // frontend — yawgpu keys constants by numeric id only for `@id`
        // overrides, and Tint assigns an implicit id to every override.
        id: override_.has_explicit_id.then_some(override_.id),
        ty,
        has_default: override_.has_default,
        default_value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hal_workarounds_map_only_to_same_named_tint_flags() {
        macro_rules! one_hot_hal_flags {
            ($($field:ident),* $(,)?) => {
                [$(
                    {
                        let mut flags = yawgpu_hal::HalShaderWorkarounds::default();
                        flags.$field = true;
                        (stringify!($field), flags)
                    },
                )*]
            };
        }
        macro_rules! named_tint_flags {
            ($flags:ident; $($field:ident),* $(,)?) => {
                [$( (stringify!($field), $flags.$field), )*]
            };
        }
        assert_eq!(
            tint_msl_workarounds(Default::default()),
            yawgpu_tint::MslWorkarounds::default()
        );
        assert_eq!(
            tint_spirv_workarounds(Default::default()),
            yawgpu_tint::SpirvWorkarounds::default()
        );
        for (enabled_name, hal) in one_hot_hal_flags!(
            disable_demote_to_helper,
            use_spirv_1_4,
            use_demote_to_helper_invocation,
            native_dot_4x8_packed,
            disable_image_robustness,
            disable_storage_runtime_sized_array_index_clamping,
            use_zero_initialize_workgroup_memory,
            use_maximal_reconvergence,
            use_subgroup_uniform_control_flow,
            fix_u32_div_mod,
            polyfill_bool_vec_dynamic_store,
            replace_workgroup_atomic_store_with_exchange,
            replace_unsigned_compare_zero,
            disable_module_constant_f16,
            polyfill_unpack_2x16_snorm,
            polyfill_unpack_2x16_unorm,
            polyfill_tanh_f16,
            polyfill_clamp_float,
            collapse_subgroup_min_max,
            replace_workgroup_bool_with_u32,
            scalarize_max_min_clamp,
            polyfill_float_negation,
            polyfill_float_abs,
            polyfill_length_scalar_float,
            polyfill_distance_scalar_float,
            polyfill_case_switch,
            texture_sample_compare_2d_polyfill,
            polyfill_pack_unpack_4x8_norm,
            dva_transform_handle,
            polyfill_saturate_as_min_max_f16,
            pass_matrix_by_pointer,
            disable_storage_subgroup_matrix_clamping,
            cooperative_matrix_stride_is_matrix_elements,
        ) {
            let msl = tint_msl_workarounds(hal);
            let spirv = tint_spirv_workarounds(hal);
            let msl_flags = named_tint_flags!(msl;
                disable_demote_to_helper,
                fix_u32_div_mod,
                polyfill_bool_vec_dynamic_store,
                disable_module_constant_f16,
                polyfill_unpack_2x16_snorm,
                polyfill_unpack_2x16_unorm,
                polyfill_tanh_f16,
                polyfill_clamp_float,
                collapse_subgroup_min_max,
                replace_workgroup_bool_with_u32,
                scalarize_max_min_clamp,
            );
            let spirv_flags = named_tint_flags!(spirv;
                use_spirv_1_4,
                use_demote_to_helper_invocation,
                native_dot_4x8_packed,
                disable_image_robustness,
                disable_storage_runtime_sized_array_index_clamping,
                use_zero_initialize_workgroup_memory,
                use_maximal_reconvergence,
                use_subgroup_uniform_control_flow,
                polyfill_bool_vec_dynamic_store,
                replace_workgroup_atomic_store_with_exchange,
                replace_unsigned_compare_zero,
                polyfill_float_negation,
                polyfill_float_abs,
                polyfill_length_scalar_float,
                polyfill_distance_scalar_float,
                polyfill_case_switch,
                texture_sample_compare_2d_polyfill,
                scalarize_max_min_clamp,
                polyfill_pack_unpack_4x8_norm,
                dva_transform_handle,
                polyfill_saturate_as_min_max_f16,
                collapse_subgroup_min_max,
                pass_matrix_by_pointer,
                disable_storage_subgroup_matrix_clamping,
                cooperative_matrix_stride_is_matrix_elements,
            );
            for (writer, flags) in [
                ("MSL", msl_flags.as_slice()),
                ("SPIR-V", spirv_flags.as_slice()),
            ] {
                for &(name, enabled) in flags {
                    assert_eq!(enabled, name == enabled_name,
                        "HAL {enabled_name} must only enable the same-named {writer} flag, checked {name}");
                }
            }
        }
    }

    #[test]
    fn codegen_workaround_flags_each_cause_a_cache_miss() {
        let module = parse_and_validate_wgsl("@compute @workgroup_size(1) fn cs() {}").unwrap();
        let constants = PipelineConstants::default();
        let bindings = MslBindingMap {
            resources: Vec::new(),
        };
        let mut msl_flags = [yawgpu_hal::HalShaderWorkarounds::default(); 11];
        msl_flags[1].fix_u32_div_mod = true;
        msl_flags[2].polyfill_bool_vec_dynamic_store = true;
        msl_flags[3].disable_module_constant_f16 = true;
        msl_flags[4].polyfill_unpack_2x16_snorm = true;
        msl_flags[5].polyfill_unpack_2x16_unorm = true;
        msl_flags[6].polyfill_tanh_f16 = true;
        msl_flags[7].polyfill_clamp_float = true;
        msl_flags[8].collapse_subgroup_min_max = true;
        msl_flags[9].replace_workgroup_bool_with_u32 = true;
        msl_flags[10].scalarize_max_min_clamp = true;
        for (i, flags) in msl_flags.into_iter().enumerate() {
            for _ in 0..2 {
                module
                    .generate_msl("cs", &bindings, &constants, 0, flags)
                    .unwrap();
                assert_eq!(module.codegen_miss_count(), i + 1);
            }
        }
        let mut spirv_flags = [yawgpu_hal::HalShaderWorkarounds::default(); 20];
        spirv_flags[1].polyfill_bool_vec_dynamic_store = true;
        spirv_flags[2].replace_workgroup_atomic_store_with_exchange = true;
        spirv_flags[3].replace_unsigned_compare_zero = true;
        spirv_flags[4].disable_image_robustness = true;
        spirv_flags[5].disable_storage_runtime_sized_array_index_clamping = true;
        spirv_flags[6].polyfill_float_negation = true;
        spirv_flags[7].polyfill_float_abs = true;
        spirv_flags[8].polyfill_length_scalar_float = true;
        spirv_flags[9].polyfill_distance_scalar_float = true;
        spirv_flags[10].polyfill_case_switch = true;
        spirv_flags[11].texture_sample_compare_2d_polyfill = true;
        spirv_flags[12].scalarize_max_min_clamp = true;
        spirv_flags[13].polyfill_pack_unpack_4x8_norm = true;
        spirv_flags[14].dva_transform_handle = true;
        spirv_flags[15].polyfill_saturate_as_min_max_f16 = true;
        spirv_flags[16].collapse_subgroup_min_max = true;
        spirv_flags[17].pass_matrix_by_pointer = true;
        spirv_flags[18].disable_storage_subgroup_matrix_clamping = true;
        spirv_flags[19].cooperative_matrix_stride_is_matrix_elements = true;
        for (i, flags) in spirv_flags.into_iter().enumerate() {
            for _ in 0..2 {
                module
                    .generate_spirv(
                        "cs",
                        ShaderStage::Compute,
                        &constants,
                        false,
                        0,
                        &[],
                        None,
                        false,
                        0,
                        true,
                        false,
                        flags,
                        &[],
                    )
                    .unwrap();
                assert_eq!(module.codegen_miss_count(), 11 + i + 1);
            }
        }
    }

    #[test]
    fn phase_review_m5_override_lookup_memoizes_success_errors_and_concurrent_calls() {
        let module = std::sync::Arc::new(parse_and_validate_wgsl("override x: u32 = 1; @compute @workgroup_size(x) fn cs() {} @compute @workgroup_size(1) fn other() {}").unwrap());
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let module = module.clone();
                std::thread::spawn(move || {
                    for _ in 0..4 {
                        assert_eq!(module.entry_point_override_indices("cs").unwrap(), vec![0]);
                        assert!(module
                            .entry_point_override_indices("other")
                            .unwrap()
                            .is_empty());
                        assert!(module.entry_point_override_indices("missing").is_err());
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(
            module.entry_point_override_misses.load(Ordering::Relaxed),
            3
        );
        assert!(module.raw_overrides_cache.get().is_some());
        assert_eq!(module.overrides().len(), 1);
    }

    #[test]
    fn phase_review_m6_override_initializer_keeps_transitive_dependency() {
        let module = parse_and_validate_wgsl("@id(5) override source: u32; override derived: u32 = source + 1; @compute @workgroup_size(derived) fn cs() {} @compute @workgroup_size(1) fn unrelated() {}").unwrap();
        let overrides = module.overrides();
        let indices = module.entry_point_override_indices("cs").unwrap();
        let mut names: Vec<_> = indices
            .iter()
            .map(|&i| overrides[i].name.as_deref().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, vec!["derived", "source"]);
        assert!(module
            .entry_point_override_indices("unrelated")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn audit_t4_spirv_f16_io_capability_follows_device_option() {
        let source = "enable f16; @fragment fn fs(@location(0) x: vec4<f16>) -> @location(0) vec4<f32> { return vec4<f32>(x); }";
        let program = parse_and_validate_wgsl(source).unwrap();
        for enabled in [true, false, true] {
            let words = program
                .generate_spirv(
                    "fs",
                    ShaderStage::Fragment,
                    &PipelineConstants::default(),
                    false,
                    0,
                    &[],
                    None,
                    false,
                    0,
                    enabled,
                    false,
                    Default::default(),
                    &[],
                )
                .unwrap();
            let mut i = 5;
            let mut storage_io16 = false;
            while i < words.len() {
                let count = (words[i] >> 16) as usize;
                assert!(count > 0);
                // OpCapability StorageInputOutput16.
                if words[i] & 0xffff == 17 && words[i + 1] == 4436 {
                    storage_io16 = true;
                }
                i += count;
            }
            assert_eq!(storage_io16, enabled);
        }
        assert_eq!(program.codegen_miss_count(), 2);
    }

    fn empty_msl_binding_map() -> MslBindingMap {
        MslBindingMap {
            resources: Vec::new(),
        }
    }

    #[test]
    fn texel_format_matches_reflected_storage_texture_format_names() {
        for (format, expected) in [
            (yawgpu_tint::TexelFormat::Rgb10A2Uint, "Rgb10a2Uint"),
            (yawgpu_tint::TexelFormat::Rgb10A2Unorm, "Rgb10a2Unorm"),
            (yawgpu_tint::TexelFormat::Rg11B10Ufloat, "Rg11b10Ufloat"),
        ] {
            let name = texel_format(format).unwrap();
            assert_eq!(name, expected);
            assert!(crate::TextureFormat::from_wgsl_texel_name(&name).is_some());
        }
    }

    #[test]
    fn generate_msl_cache_preserves_entry_scoped_invariant_attribute() {
        let module = parse_and_validate_wgsl(
            "@vertex fn vs_invariant() -> @invariant @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
             @vertex fn vs_plain() -> @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
             @fragment fn fs() -> @location(0) vec4f { return vec4f(1); }
             @compute @workgroup_size(1) fn cs() {}",
        ).unwrap();
        let constants = PipelineConstants::default();
        let bindings = empty_msl_binding_map();
        for (index, (entry, expected)) in [
            ("vs_invariant", true),
            ("vs_plain", false),
            ("fs", false),
            ("cs", false),
        ]
        .into_iter()
        .enumerate()
        {
            let first = module
                .generate_msl(entry, &bindings, &constants, 0, Default::default())
                .unwrap();
            let cached = module
                .generate_msl(entry, &bindings, &constants, 0, Default::default())
                .unwrap();
            assert_eq!(first.has_invariant_attribute, expected, "{entry}");
            assert_eq!(cached.has_invariant_attribute, expected, "{entry}");
            assert_eq!(first, cached);
            assert_eq!(module.codegen_miss_count(), index + 1);
        }
    }

    #[test]
    fn generate_msl_memoizes_identical_requests() {
        let module = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();
        let binding_map = empty_msl_binding_map();

        let first = module
            .generate_msl("cs", &binding_map, &constants, 0, Default::default())
            .unwrap();
        let second = module
            .generate_msl("cs", &binding_map, &constants, 0, Default::default())
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);

        let _ = module
            .generate_msl("cs", &binding_map, &constants, 4, Default::default())
            .unwrap();
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn generate_msl_key_is_constant_order_insensitive() {
        let module = parse_and_validate_wgsl(
            r#"
override x: u32 = 1;
override y: u32 = 2;

@compute @workgroup_size(1)
fn cs() {
  _ = x + y;
}
"#,
        )
        .unwrap();
        let binding_map = empty_msl_binding_map();
        let xy = PipelineConstants::from_iter([("x".to_owned(), 3.0), ("y".to_owned(), 4.0)]);
        let yx = PipelineConstants::from_iter([("y".to_owned(), 4.0), ("x".to_owned(), 3.0)]);

        let first = module
            .generate_msl("cs", &binding_map, &xy, 0, Default::default())
            .unwrap();
        let second = module
            .generate_msl("cs", &binding_map, &yx, 0, Default::default())
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);
    }

    #[test]
    fn generate_msl_distinguishes_constant_values() {
        let module = parse_and_validate_wgsl(
            r#"
override x: u32 = 1;

@group(0) @binding(0) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(1)
fn cs() {
  data[0] = x;
}
"#,
        )
        .unwrap();
        let binding_map = MslBindingMap {
            resources: vec![MslResourceBinding {
                group: 0,
                binding: 0,
                metal_index: 0,
                ext_params_buffer_slot: None,
                kind: MslResourceBindingKind::Buffer,
            }],
        };
        let one = PipelineConstants::from_iter([("x".to_owned(), 1.0)]);
        let two = PipelineConstants::from_iter([("x".to_owned(), 2.0)]);

        let first = module
            .generate_msl("cs", &binding_map, &one, 0, Default::default())
            .unwrap();
        let second = module
            .generate_msl("cs", &binding_map, &two, 0, Default::default())
            .unwrap();
        assert_ne!(first.source, second.source);
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn generate_msl_memoizes_error_results() {
        let module = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap();
        let binding_map = empty_msl_binding_map();
        let constants = PipelineConstants::default();

        let first = module
            .generate_msl("missing", &binding_map, &constants, 0, Default::default())
            .unwrap_err();
        let second = module
            .generate_msl("missing", &binding_map, &constants, 0, Default::default())
            .unwrap_err();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);
    }

    #[test]
    fn generate_render_vertex_msl_memoizes_with_vertex_buffers() {
        let module = parse_and_validate_wgsl(
            r#"
@vertex
fn vs(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> {
  return p;
}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();
        let binding_map = empty_msl_binding_map();
        let vertex_buffers = vec![MslVertexBufferBinding {
            slot: 0,
            metal_index: 2,
            array_stride: 16,
            step_mode: MslVertexStepMode::Vertex,
            attributes: vec![MslVertexAttribute {
                shader_location: 0,
                offset: 0,
                format: MslVertexFormat::Float32x4,
            }],
        }];

        let first = module
            .generate_render_vertex_msl(
                "vs",
                &binding_map,
                &vertex_buffers,
                false,
                &constants,
                0,
                Default::default(),
            )
            .unwrap();
        let second = module
            .generate_render_vertex_msl(
                "vs",
                &binding_map,
                &vertex_buffers,
                false,
                &constants,
                0,
                Default::default(),
            )
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);

        let mut changed = vertex_buffers.clone();
        changed[0].attributes[0].offset = 4;
        let _ = module
            .generate_render_vertex_msl(
                "vs",
                &binding_map,
                &changed,
                false,
                &constants,
                0,
                Default::default(),
            )
            .unwrap();
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn generate_render_fragment_msl_distinguishes_sample_mask() {
        let module = parse_and_validate_wgsl(
            r#"
@fragment
fn fs() -> @builtin(sample_mask) u32 {
  return 0xffffffffu;
}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();
        let binding_map = empty_msl_binding_map();

        let all = module
            .generate_render_fragment_msl(
                "fs",
                &binding_map,
                &[],
                &constants,
                0xFFFF_FFFF,
                0,
                Default::default(),
            )
            .unwrap();
        let narrow = module
            .generate_render_fragment_msl(
                "fs",
                &binding_map,
                &[],
                &constants,
                0xF,
                0,
                Default::default(),
            )
            .unwrap();
        assert_ne!(all.source, narrow.source);
        assert_eq!(module.codegen_miss_count(), 2);

        let repeat = module
            .generate_render_fragment_msl(
                "fs",
                &binding_map,
                &[],
                &constants,
                0xF,
                0,
                Default::default(),
            )
            .unwrap();
        assert_eq!(narrow, repeat);
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn generate_spirv_external_texture_map_participates_in_cache_key() {
        let module = parse_and_validate_wgsl(
            r#"
@group(1) @binding(3) var tex: texture_external;
@group(0) @binding(0) var<storage, read_write> output: vec4f;
@compute @workgroup_size(1) fn cs() { output = textureLoad(tex, vec2u(0)); }
"#,
        )
        .unwrap();
        let mut remap = yawgpu_tint::ExternalTextureRemap {
            group: 1,
            binding: 3,
            dst_group: 1,
            plane0_slot: 3,
            plane1_slot: 4,
            params_slot: 5,
        };
        let mut outputs = Vec::new();
        for plane1 in [4, 8, 4] {
            remap.plane1_slot = plane1;
            outputs.push(
                module
                    .generate_spirv(
                        "cs",
                        ShaderStage::Compute,
                        &PipelineConstants::default(),
                        false,
                        0,
                        &[],
                        None,
                        false,
                        0,
                        true,
                        false,
                        Default::default(),
                        &[remap],
                    )
                    .unwrap(),
            );
        }
        assert_eq!(outputs[0], outputs[2]);
        assert_ne!(outputs[0], outputs[1]);
        assert_eq!(module.codegen_miss_count(), 2);
    }

    /// Block 168: the multisampled input attachment list is part of the SPIR-V
    /// codegen key, and each listed input attachment is lowered on its own.
    #[cfg(feature = "tiled")]
    #[test]
    fn generate_spirv_multisampled_input_attachment_list_participates_in_cache_key() {
        let module = parse_and_validate_wgsl(
            r#"
enable chromium_internal_input_attachments;
@group(0) @binding(0) @input_attachment_index(0) var a: input_attachment<f32>;
@group(0) @binding(1) @input_attachment_index(1) var b: input_attachment<f32>;
@fragment fn fs() -> @location(0) vec4f {
  return inputAttachmentLoad(a) + inputAttachmentLoad(b);
}
"#,
        )
        .unwrap();
        let generate = |list: &[yawgpu_tint::BindingPoint]| {
            module.generate_spirv(
                "fs",
                ShaderStage::Fragment,
                &PipelineConstants::default(),
                false,
                0,
                list,
                None,
                false,
                0,
                true,
                false,
                Default::default(),
                &[],
            )
        };
        let single = generate(&[]).unwrap();
        // Listing `a` makes its one-argument load a mismatch: a different key,
        // so the cached single-sampled result is not reused.
        let listed = generate(&[yawgpu_tint::BindingPoint {
            group: 0,
            binding: 0,
        }]);
        let err = listed.expect_err("a listed input attachment needs a sample index");
        assert!(
            err.contains("requires an explicit sample index"),
            "unexpected error: {err}"
        );
        assert_eq!(generate(&[]).unwrap(), single);
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn generate_spirv_memoizes_identical_requests() {
        let module = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();

        let first = module
            .generate_spirv(
                "cs",
                ShaderStage::Compute,
                &constants,
                false,
                0,
                &[],
                None,
                false,
                0,
                true,
                false,
                Default::default(),
                &[],
            )
            .unwrap();
        let second = module
            .generate_spirv(
                "cs",
                ShaderStage::Compute,
                &constants,
                false,
                0,
                &[],
                None,
                false,
                0,
                true,
                false,
                Default::default(),
                &[],
            )
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);

        let _ = module
            .generate_spirv(
                "cs",
                ShaderStage::Compute,
                &constants,
                true,
                0,
                &[],
                None,
                false,
                0,
                true,
                false,
                Default::default(),
                &[],
            )
            .unwrap();
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn resolved_compute_workgroup_size_memoizes_per_constants() {
        let module = parse_and_validate_wgsl(
            r#"
override x: u32 = 4;

@compute @workgroup_size(x, 2, 1)
fn cs() {}
"#,
        )
        .unwrap();
        let eight = PipelineConstants::from_iter([("x".to_owned(), 8.0)]);
        let sixteen = PipelineConstants::from_iter([("x".to_owned(), 16.0)]);

        let first = module
            .resolved_compute_workgroup_size("cs", &eight)
            .unwrap();
        let second = module
            .resolved_compute_workgroup_size("cs", &eight)
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(first.literal_size, [8, 2, 1]);
        assert_eq!(module.codegen_miss_count(), 1);

        let changed = module
            .resolved_compute_workgroup_size("cs", &sixteen)
            .unwrap();
        assert_eq!(changed.literal_size, [16, 2, 1]);
        assert_eq!(module.codegen_miss_count(), 2);
    }

    /// Block 108 R4: the literal fast path declines an entry point that
    /// declares `@subgroup_size` (Tint's Inspector does not reflect it), so
    /// an override-free module still reports the size through the IR path.
    #[test]
    fn compute_workgroup_size_fast_path_declines_subgroup_size_entry_points() {
        let module = parse_and_validate_wgsl(
            r#"
enable subgroups;
enable subgroup_size_control;

@compute @workgroup_size(8) @subgroup_size(4)
fn with_size() {}

@compute @workgroup_size(8)
fn without_size() {}
"#,
        )
        .unwrap();
        assert!(module.overrides().is_empty());

        assert_eq!(module.compute_workgroup_size("with_size").unwrap(), None);
        let literal = module
            .compute_workgroup_size("without_size")
            .unwrap()
            .expect("literal fast path reflects a plain entry point");
        assert_eq!(literal.literal_size, [8, 1, 1]);
        assert_eq!(literal.subgroup_size, None);

        let constants = PipelineConstants::default();
        let resolved = module
            .resolved_compute_workgroup_size("with_size", &constants)
            .unwrap();
        assert_eq!(resolved.literal_size, [8, 1, 1]);
        assert_eq!(resolved.subgroup_size, Some(4));
    }

    #[test]
    fn resolved_compute_workgroup_size_memoizes_const_eval_errors() {
        let module = parse_and_validate_wgsl(
            r#"
override cu: u32 = 0u;
override cx: u32 = 1u / cu;

@compute @workgroup_size(1)
fn main_pipe_error() {
  _ = cx;
}

@compute @workgroup_size(8, 4, 1)
fn main_ok() {}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();

        let first = module
            .resolved_compute_workgroup_size("main_pipe_error", &constants)
            .unwrap_err();
        let second = module
            .resolved_compute_workgroup_size("main_pipe_error", &constants)
            .unwrap_err();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);

        let ok = module
            .resolved_compute_workgroup_size("main_ok", &constants)
            .unwrap();
        assert_eq!(ok.literal_size, [8, 4, 1]);
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_memoizes_identical_requests() {
        let module = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();

        let first = module
            .generate_glsl("cs", ShaderStage::Compute, &constants)
            .unwrap();
        let second = module
            .generate_glsl("cs", ShaderStage::Compute, &constants)
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.codegen_miss_count(), 1);

        let _ = module
            .generate_glsl("cs", ShaderStage::Vertex, &constants)
            .unwrap();
        assert_eq!(module.codegen_miss_count(), 2);
    }

    #[test]
    fn reflects_compute_workgroup_size_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
var<workgroup> data: array<u32, 8>;

@compute @workgroup_size(8, 4, 1)
fn cs() {
  data[0] = 1u;
}
"#,
        )
        .unwrap();

        let reflected = module.compute_workgroup_size("cs").unwrap().unwrap();
        assert_eq!(reflected.literal_size, [8, 4, 1]);
        assert_eq!(reflected.workgroup_storage_size, 32);

        let resolved = module
            .resolved_compute_workgroup_size("cs", &PipelineConstants::default())
            .unwrap();
        assert_eq!(resolved.literal_size, [8, 4, 1]);
        assert_eq!(resolved.workgroup_storage_size, 32);
    }

    #[test]
    fn resolves_override_driven_workgroup_size_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
override x: u32 = 4;

@compute @workgroup_size(x, 2, 1)
fn cs() {}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::from_iter([("x".to_owned(), 8.0)]);

        let resolved = module
            .resolved_compute_workgroup_size("cs", &constants)
            .unwrap();
        assert_eq!(resolved.literal_size, [8, 2, 1]);
    }

    #[test]
    fn resolves_workgroup_storage_size_from_overrides_with_literal_workgroup_size() {
        // @workgroup_size is fully literal, but the module declares an
        // override (driving the `var<workgroup>` array length), so this must
        // NOT take the literal fast path -- overrides have to be resolved
        // (entry-scoped) at resolve time. Regression guard for the bug the
        // old dead-code fast path had (it always resolved
        // `workgroup_storage_size` with an empty override set, independent
        // of what the caller actually passed).
        let module = parse_and_validate_wgsl(
            r#"
override n: u32 = 4;
var<workgroup> data: array<u32, n>;

@compute @workgroup_size(1)
fn cs() {
  data[0] = 1u;
}
"#,
        )
        .unwrap();

        let default_resolved = module
            .resolved_compute_workgroup_size("cs", &PipelineConstants::default())
            .unwrap();
        assert_eq!(default_resolved.literal_size, [1, 1, 1]);
        assert_eq!(default_resolved.workgroup_storage_size, 16);

        let constants = PipelineConstants::from_iter([("n".to_owned(), 8.0)]);
        let overridden = module
            .resolved_compute_workgroup_size("cs", &constants)
            .unwrap();
        assert_eq!(overridden.literal_size, [1, 1, 1]);
        assert_eq!(overridden.workgroup_storage_size, 32);
    }

    #[test]
    fn resolved_workgroup_size_surfaces_entry_scoped_override_const_eval_errors() {
        // Mirrors CTS
        // `compute_pipeline:overrides,entry_point,validation_error`: an
        // override whose initializer fails const-evaluation (1u / 0u after
        // substituting `cu`'s default) must fail
        // `resolved_compute_workgroup_size` -- and therefore
        // createComputePipeline, as a captured validation error -- for the
        // entry point that references it, while a sibling entry point that
        // does not reference it must still resolve. Both entry points have
        // fully literal @workgroup_size, so this also pins that the literal
        // fast path is NOT taken when the module declares overrides.
        let module = parse_and_validate_wgsl(
            r#"
override cu: u32 = 0u;
override cx: u32 = 1u / cu;

@compute @workgroup_size(1)
fn main_pipe_error() {
  _ = cx;
}

@compute @workgroup_size(8, 4, 1)
fn main_ok() {}
"#,
        )
        .unwrap();

        let err = module
            .resolved_compute_workgroup_size("main_pipe_error", &PipelineConstants::default())
            .unwrap_err();
        assert!(!err.is_empty());

        let ok = module
            .resolved_compute_workgroup_size("main_ok", &PipelineConstants::default())
            .unwrap();
        assert_eq!(ok.literal_size, [8, 4, 1]);
    }

    #[test]
    fn reflects_resource_bindings_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
struct U {
  x: vec4<f32>,
}

struct S {
  x: array<u32>,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> s: S;
@group(1) @binding(0) var<storage, read> ro: S;
@group(1) @binding(1) var tex: texture_2d<f32>;
@group(1) @binding(2) var samp: sampler;

@compute @workgroup_size(1)
fn cs() {
  let a = u.x.x;
  s.x[0] = ro.x[0] + u32(textureDimensions(tex).x) + u32(a);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
  return textureSample(tex, samp, vec2<f32>(0.5));
}
"#,
        )
        .unwrap();

        let compute = module.resource_bindings_for_entry("cs").unwrap();
        assert!(compute.iter().any(|binding| {
            binding.group == 0
                && binding.binding == 0
                && binding.kind
                    == ReflectedResourceBindingKind::Buffer(ReflectedBufferType::Uniform)
                && binding.min_binding_size > 0
        }));
        assert!(compute.iter().any(|binding| {
            binding.group == 0
                && binding.binding == 1
                && binding.kind
                    == ReflectedResourceBindingKind::Buffer(ReflectedBufferType::Storage)
        }));
        assert!(compute.iter().any(|binding| {
            binding.group == 1
                && binding.binding == 0
                && binding.kind
                    == ReflectedResourceBindingKind::Buffer(ReflectedBufferType::ReadOnlyStorage)
        }));
        assert!(compute.iter().any(|binding| {
            binding.group == 1
                && binding.binding == 1
                && binding.kind
                    == ReflectedResourceBindingKind::Texture {
                        sampled: true,
                        sample_kind: Some(ReflectedTypeScalarClass::Float),
                        sample_usage: ReflectedTextureSampleUsage::Load,
                        view_dimension: ReflectedTextureViewDimension::D2,
                        multisampled: false,
                    }
        }));

        let fragment = module.resource_bindings_for_entry("fs").unwrap();
        assert!(fragment.iter().any(|binding| {
            binding.group == 1
                && binding.binding == 2
                && binding.kind == ReflectedResourceBindingKind::Sampler { comparison: false }
        }));

        // A non-existent entry point errors rather than silently returning
        // an empty binding list; the error is memoized the same as a hit
        // (edge case for the per-entry cache added in the
        // tint-integration-refactor R3 slice).
        let err = module
            .resource_bindings_for_entry("does_not_exist")
            .expect_err("unknown entry point should error");
        assert_eq!(
            err,
            "shader entry point was not found for resource reflection"
        );
        let err_again = module
            .resource_bindings_for_entry("does_not_exist")
            .expect_err("unknown entry point should error on a cached lookup too");
        assert_eq!(err_again, err);
    }

    #[test]
    fn reflects_immediate_data_size() {
        let module = parse_and_validate_wgsl(
            r#"
requires immediate_address_space;

var<immediate> unused_imm : u32;
var<immediate> used_imm : vec4f;

@compute @workgroup_size(1)
fn uses_immediate() {
  let v = used_imm;
  _ = v;
}

@compute @workgroup_size(1)
fn no_immediate() {}
"#,
        )
        .unwrap();

        assert_eq!(module.immediate_data_size("uses_immediate").unwrap(), 16);
        assert_eq!(
            module.immediate_data_used_slots("uses_immediate").unwrap(),
            0b1111
        );
        assert_eq!(module.immediate_data_size("no_immediate").unwrap(), 0);
        assert_eq!(module.immediate_data_used_slots("no_immediate").unwrap(), 0);

        // A non-existent entry point errors rather than silently returning 0;
        // the error is memoized the same as a hit.
        let err = module
            .immediate_data_size("does_not_exist")
            .expect_err("unknown entry point should error");
        let err_again = module
            .immediate_data_size("does_not_exist")
            .expect_err("unknown entry point should error on a cached lookup too");
        assert_eq!(err_again, err);
        let err = module
            .immediate_data_used_slots("does_not_exist")
            .expect_err("unknown entry point should error");
        let err_again = module
            .immediate_data_used_slots("does_not_exist")
            .expect_err("unknown entry point should error on a cached lookup too");
        assert_eq!(err_again, err);
    }

    #[test]
    fn reflects_immediate_data_used_slots_excluding_padding() {
        let module = parse_and_validate_wgsl(
            r#"
requires immediate_address_space;

struct S {
  a : u32,
  b : vec3<f32>,
}

var<immediate> params : S;

@compute @workgroup_size(1)
fn main() {
  _ = params;
}
"#,
        )
        .unwrap();

        assert_eq!(module.immediate_data_size("main").unwrap(), 32);
        assert_eq!(
            module.immediate_data_used_slots("main").unwrap(),
            0b0111_0001
        );
    }

    #[test]
    fn reflects_texture_gather_usage_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

fn helper(t: texture_2d<f32>) -> vec4f {
  return textureGather(0, t, samp, vec2f(0.5));
}

@compute @workgroup_size(1)
fn cs() {
  _ = helper(tex);
}
"#,
        )
        .unwrap();

        let compute = module.resource_bindings_for_entry("cs").unwrap();
        assert!(compute.iter().any(|binding| {
            binding.group == 0
                && binding.binding == 0
                && binding.kind
                    == ReflectedResourceBindingKind::Texture {
                        sampled: true,
                        sample_kind: Some(ReflectedTypeScalarClass::Float),
                        sample_usage: ReflectedTextureSampleUsage::Gather,
                        view_dimension: ReflectedTextureViewDimension::D2,
                        multisampled: false,
                    }
        }));
    }

    #[cfg(feature = "tiled")]
    #[test]
    fn reflects_input_attachment_binding_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
enable chromium_internal_input_attachments;

@group(0) @binding(0) @input_attachment_index(0) var ia: input_attachment<f32>;

@fragment
fn fs() -> @location(0) vec4<f32> {
  return inputAttachmentLoad(ia);
}
"#,
        )
        .unwrap();

        let fragment = module.resource_bindings_for_entry("fs").unwrap();
        assert!(fragment.iter().any(|binding| {
            binding.group == 0
                && binding.binding == 0
                && binding.kind
                    == ReflectedResourceBindingKind::InputAttachment {
                        sample_kind: Some(ReflectedTypeScalarClass::Float),
                        multisampled: false,
                    }
        }));
    }

    #[cfg(feature = "tiled")]
    #[test]
    fn generate_render_fragment_msl_maps_input_attachment_to_non_identity_color_slot() {
        let module = parse_and_validate_wgsl(
            r#"
enable chromium_internal_input_attachments;

@group(0) @binding(0) @input_attachment_index(0) var ia: input_attachment<f32>;

@fragment
fn fs() -> @location(0) vec4<f32> {
  return inputAttachmentLoad(ia);
}
"#,
        )
        .unwrap();

        let generated = module
            .generate_render_fragment_msl(
                "fs",
                &MslBindingMap {
                    resources: Vec::new(),
                },
                &[((0, 0), 1)],
                &PipelineConstants::default(),
                0xFFFF_FFFF,
                0,
                Default::default(),
            )
            .unwrap();

        let source = &generated.source;
        let parameters = source
            .lines()
            .find_map(|line| line.strip_prefix("fragment "))
            .and_then(|signature| signature.split_once('('))
            .and_then(|(_, signature)| signature.split_once(") {"))
            .map(|(parameters, _)| parameters)
            .unwrap_or_else(|| panic!("missing fragment parameters in MSL:\n{source}"));
        let stage_in_type = parameters
            .split(',')
            .find_map(|parameter| {
                let (declaration, _) = parameter.split_once("[[stage_in]]")?;
                declaration.split_whitespace().next()
            })
            .unwrap_or_else(|| panic!("missing fragment stage_in parameter in MSL:\n{source}"));
        let stage_in_members = source
            .split_once(&format!("\nstruct {stage_in_type} {{"))
            .and_then(|(_, definition)| definition.split_once("};"))
            .map(|(members, _)| members)
            .unwrap_or_else(|| panic!("missing definition of {stage_in_type} in MSL:\n{source}"));
        assert!(stage_in_members.contains("[[color(1)]]"), "MSL:\n{source}");
        assert!(!stage_in_members.contains("[[color(0)]]"), "MSL:\n{source}");

        let err = module
            .generate_render_fragment_msl(
                "fs",
                &MslBindingMap {
                    resources: Vec::new(),
                },
                &[],
                &PipelineConstants::default(),
                0xFFFF_FFFF,
                0,
                Default::default(),
            )
            .expect_err("input attachment MSL generation should require a color-slot map");
        assert!(!err.is_empty());
    }

    #[test]
    fn reflects_vertex_fragment_io_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) value: f32,
  @location(1) @interpolate(flat) index: u32,
}

@vertex
fn vs(@location(0) value: f32, @location(1) @interpolate(flat) index: u32) -> VsOut {
  return VsOut(vec4f(0.0, 0.0, 0.0, 1.0), value, index);
}

@fragment
fn fs(
  @builtin(position) pos: vec4f,
  @builtin(front_facing) ff: bool,
  @builtin(sample_index) si: u32,
  @builtin(sample_mask) sm: u32,
  @location(0) value: f32,
  @location(1) @interpolate(flat) index: u32,
) -> @location(0) vec4f {
  _ = pos;
  _ = ff;
  _ = si;
  _ = sm;
  return vec4f(value + f32(index), 0.0, 0.0, 1.0);
}
"#,
        )
        .unwrap();

        let vs = module.entry_point_io("vs").unwrap();
        assert_eq!(vs.inputs.len(), 2);
        let vs_value = vs.inputs.iter().find(|input| input.location == 0).unwrap();
        assert_eq!(vs_value.ty.scalar, ReflectedTypeScalarClass::Float);
        assert_eq!(vs_value.ty.components, 1);
        assert_eq!(vs_value.ty.width, 4);
        let vs_index = vs.inputs.iter().find(|input| input.location == 1).unwrap();
        assert_eq!(vs_index.ty.scalar, ReflectedTypeScalarClass::Uint);
        assert_eq!(vs_index.interpolation, Some(ReflectedInterpolation::Flat));
        assert_eq!(vs_index.sampling, Some(ReflectedSampling::First));
        assert_eq!(vs.outputs.len(), 2);
        assert_eq!(vs.input_inter_stage_builtins, 0);

        let fs = module.entry_point_io("fs").unwrap();
        assert_eq!(fs.inputs.len(), 2);
        assert!(fs.outputs.iter().any(|output| {
            output.location == 0
                && output.ty.scalar == ReflectedTypeScalarClass::Float
                && output.ty.components == 4
        }));
        assert_eq!(fs.input_inter_stage_builtins, 3);

        // Missing entry point: `None`, memoized the same as a hit (edge case
        // for the per-entry cache added in the tint-integration-refactor R3
        // slice).
        assert_eq!(module.entry_point_io("does_not_exist"), None);
        assert_eq!(module.entry_point_io("does_not_exist"), None);
    }

    #[test]
    fn reflects_override_default_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
override x: f32 = 1.5;

@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap();

        let overrides = module.overrides();
        assert_eq!(overrides.len(), 1);
        assert_eq!(overrides[0].name.as_deref(), Some("x"));
        assert_eq!(overrides[0].ty.scalar, ReflectedTypeScalarClass::Float);
        assert_eq!(
            overrides[0].default_value,
            Some(ReflectedOverrideValue::Number(1.5))
        );
    }

    #[test]
    fn reflects_fragment_builtins_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
@fragment
fn fs() -> @builtin(frag_depth) f32 {
  return 0.5;
}
"#,
        )
        .unwrap();

        assert_eq!(
            module.fragment_builtins("fs"),
            Some(ReflectedFragmentBuiltins {
                entry_point: "fs".to_owned(),
                frag_depth: true,
                sample_mask: false,
            })
        );
        // Repeated lookup hits the memoized cache and a non-existent entry
        // point returns `None` rather than erroring.
        assert_eq!(
            module.fragment_builtins("fs"),
            Some(ReflectedFragmentBuiltins {
                entry_point: "fs".to_owned(),
                frag_depth: true,
                sample_mask: false,
            })
        );
        assert_eq!(module.fragment_builtins("does_not_exist"), None);
    }

    #[cfg(feature = "tiled")]
    #[test]
    fn reflects_fragment_color_inputs_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
enable chromium_experimental_framebuffer_fetch;

@fragment
fn fs(@color(1) prev1: vec4<f32>, @color(0) prev0: vec4<f32>) -> @location(0) vec4<f32> {
  return prev0 + prev1;
}
"#,
        )
        .unwrap();

        assert_eq!(module.fragment_color_inputs("fs"), vec![0, 1]);
    }

    #[test]
    fn reflects_fragment_blend_src_1_output_from_tint() {
        let module = parse_and_validate_wgsl_gated(
            r#"
enable dual_source_blending;

struct DualSourceOut {
  @location(0) @blend_src(0) a: vec4f,
  @location(0) @blend_src(1) b: vec4f,
}

@fragment
fn fs_dual() -> DualSourceOut {
  return DualSourceOut(vec4f(), vec4f());
}

@fragment
fn fs_plain() -> @location(0) vec4f {
  return vec4f();
}
"#,
            false,
            false,
            false,
            false,
            true,
            false,
            false,
            false,
        )
        .unwrap();

        assert!(module.fragment_writes_blend_src_1("fs_dual"));
        assert!(!module.fragment_writes_blend_src_1("fs_plain"));
    }

    #[test]
    fn parse_and_validate_wgsl_gates_clip_distances_extension() {
        let source = r#"
enable clip_distances;

struct Out {
  @builtin(position) pos: vec4f,
  @builtin(clip_distances) clip: array<f32, 1>,
}

@vertex
fn main() -> Out {
  return Out(vec4f(), array<f32, 1>(0.0));
}
"#;

        assert!(parse_and_validate_wgsl_gated(
            source, true, true, false, false, true, false, false, false
        )
        .is_err());
        let module = parse_and_validate_wgsl_gated(
            source, true, true, false, false, true, true, false, false,
        )
        .unwrap();
        assert_eq!(module.vertex_clip_distances_size("main"), 1);
    }

    #[test]
    fn parse_and_validate_wgsl_gates_primitive_index_extension() {
        let source = r#"
enable primitive_index;

@fragment
fn main(@builtin(primitive_index) idx: u32) -> @location(0) vec4f {
  return vec4f(f32(idx), 0.0, 0.0, 1.0);
}
"#;

        assert!(parse_and_validate_wgsl_gated(
            source, true, true, false, false, true, true, false, false
        )
        .is_err());
        assert!(parse_and_validate_wgsl_gated(
            source, true, true, false, false, true, true, true, false
        )
        .is_ok());
    }

    #[test]
    fn generate_compute_msl_from_tint() {
        let module = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn main() {}
"#,
        )
        .unwrap();

        let generated = module
            .generate_msl(
                "main",
                &MslBindingMap {
                    resources: Vec::new(),
                },
                &PipelineConstants::default(),
                0,
                Default::default(),
            )
            .unwrap();

        assert_eq!(generated.entry_point, "tint_main");
        assert!(generated.source.contains("kernel void tint_main"));
        assert_eq!(generated.immediate_slot, None);
        assert_eq!(generated.immediate_block_size, 0);
        assert_eq!(generated.frag_depth_clamp_offset, None);
        assert_eq!(generated.buffer_sizes_offset, None);
    }

    #[test]
    fn generate_msl_carries_buffer_sizes_for_runtime_storage_array() {
        let module = parse_and_validate_wgsl(
            r#"
struct Data {
  values: array<u32>,
}

@group(0) @binding(0) var<storage, read_write> data: Data;

@compute @workgroup_size(1)
fn cs() {
  if (arrayLength(&data.values) > 0u) {
    data.values[0] = arrayLength(&data.values);
  }
}
"#,
        )
        .unwrap();

        let generated = module
            .generate_msl(
                "cs",
                &MslBindingMap {
                    resources: vec![MslResourceBinding {
                        group: 0,
                        binding: 0,
                        metal_index: 3,
                        ext_params_buffer_slot: None,
                        kind: MslResourceBindingKind::Buffer,
                    }],
                },
                &PipelineConstants::default(),
                0,
                Default::default(),
            )
            .unwrap();

        assert_eq!(
            generated.buffer_size_bindings,
            vec![MslBufferSizeBinding {
                group: 0,
                binding: 0,
            }]
        );
        // The sizes travel in the immediate block: sizes-only stage, one size
        // after the non-constant-zero word, and the slot avoids the user
        // binding at 3.
        assert_eq!(generated.buffer_sizes_offset, Some(4));
        assert_eq!(generated.immediate_block_size, 16);
        let slot = generated.immediate_slot.expect("immediate slot");
        assert_ne!(slot, 3);
        let sizes = crate::test_helpers::msl_struct_member(
            &generated.source,
            "/* 0x0004 */ array<uint, 1> ",
        )
        .expect("immediate buffer size member");
        assert!(generated
            .source
            .contains(&format!(".{sizes}[0u] - 0u) / 4u")));
        assert!(generated.source.contains(&format!("[[buffer({slot})]]")));
    }

    #[test]
    fn generate_render_vertex_msl_reports_buffer_sizes_for_vertex_pulling() {
        let module = parse_and_validate_wgsl(
            r#"
struct VIn {
  @location(0) p: vec4<f32>,
}

@vertex
fn vs(i: VIn) -> @builtin(position) vec4<f32> {
  return i.p;
}
"#,
        )
        .unwrap();

        let vertex_metal_index = 3;
        let generated = module
            .generate_render_vertex_msl(
                "vs",
                &MslBindingMap {
                    resources: Vec::new(),
                },
                &[MslVertexBufferBinding {
                    slot: 0,
                    metal_index: vertex_metal_index,
                    array_stride: 16,
                    step_mode: MslVertexStepMode::Vertex,
                    attributes: vec![MslVertexAttribute {
                        shader_location: 0,
                        offset: 0,
                        format: MslVertexFormat::Float32x4,
                    }],
                }],
                false,
                &PipelineConstants::default(),
                0,
                Default::default(),
            )
            .unwrap();

        assert_eq!(generated.buffer_sizes_offset, Some(4));
        let slot = generated.immediate_slot.expect("immediate slot");
        assert_ne!(
            slot, vertex_metal_index,
            "the block must not share a slot with a vertex-pulling buffer"
        );
    }

    #[test]
    fn generate_spirv_from_tint_for_compute_and_render_entries() {
        let compute = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap()
        .generate_spirv(
            "cs",
            ShaderStage::Compute,
            &PipelineConstants::default(),
            false,
            0,
            &[],
            None,
            false,
            0,
            true,
            false,
            Default::default(),
            &[],
        )
        .unwrap();
        assert_eq!(compute.first().copied(), Some(0x0723_0203));

        let render = parse_and_validate_wgsl(
            r#"
struct VOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs() -> VOut {
  var out: VOut;
  out.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out;
}

@fragment
fn fs() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0);
}
"#,
        )
        .unwrap();

        let vertex = render
            .generate_spirv(
                "vs",
                ShaderStage::Vertex,
                &PipelineConstants::default(),
                false,
                0,
                &[],
                None,
                false,
                0,
                true,
                false,
                Default::default(),
                &[],
            )
            .unwrap();
        let fragment = render
            .generate_spirv(
                "fs",
                ShaderStage::Fragment,
                &PipelineConstants::default(),
                false,
                0,
                &[],
                None,
                false,
                0,
                true,
                false,
                Default::default(),
                &[],
            )
            .unwrap();
        assert_eq!(vertex.first().copied(), Some(0x0723_0203));
        assert_eq!(fragment.first().copied(), Some(0x0723_0203));
    }

    #[test]
    fn fragment_pixel_center_polyfill_decision_and_free_location() {
        let module = parse_and_validate_wgsl(
            r#"
struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(perspective, sample) uv: vec2<f32>,
};

@vertex
fn vs() -> VOut {
  var o: VOut;
  o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  o.uv = vec2<f32>(0.0, 0.0);
  return o;
}

// Reads @builtin(position) with a sample-interpolated input -> needs polyfill.
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> {
  return vec4<f32>(v.pos.xy, v.uv);
}

// Reads @builtin(position) but only a center-interpolated input -> no
// sample-rate shading, so no polyfill.
@fragment
fn fs_center(@builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>)
    -> @location(0) vec4<f32> {
  return vec4<f32>(pos.xy, uv);
}

// Sample-rate shading but does not read @builtin(position) -> no polyfill.
@fragment
fn fs_no_pos(@location(0) @interpolate(perspective, sample) uv: vec2<f32>)
    -> @location(0) vec4<f32> {
  return vec4<f32>(uv, 0.0, 1.0);
}
"#,
        )
        .unwrap();

        // Position + sample interpolant + multisample -> polyfill needed.
        assert!(module.fragment_needs_pixel_center_polyfill("fs", 4));
        // Single-sampled: never per-sample, so no polyfill regardless.
        assert!(!module.fragment_needs_pixel_center_polyfill("fs", 1));
        // Position but no sample-rate trigger -> no polyfill.
        assert!(!module.fragment_needs_pixel_center_polyfill("fs_center", 4));
        // Sample-rate shading but no @builtin(position) read -> no polyfill.
        assert!(!module.fragment_needs_pixel_center_polyfill("fs_no_pos", 4));

        // Vertex outputs occupy location 0, so location 1 is the first free
        // inter-stage location for the center_pos varying.
        assert_eq!(module.free_inter_stage_location("vs"), 1);
    }

    #[test]
    fn spirv_version_partitions_keys_and_reaches_writer_for_all_stages() {
        let module = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1) fn cs() {}
@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(1); }
"#,
        )
        .unwrap();
        for _ in 0..2 {
            for enabled in [false, true] {
                let mut flags = yawgpu_hal::HalShaderWorkarounds::default();
                flags.use_spirv_1_4 = enabled;
                for (entry, stage) in [
                    ("cs", ShaderStage::Compute),
                    ("vs", ShaderStage::Vertex),
                    ("fs", ShaderStage::Fragment),
                ] {
                    let words = module
                        .generate_spirv(
                            entry,
                            stage,
                            &PipelineConstants::default(),
                            false,
                            0,
                            &[],
                            None,
                            false,
                            0,
                            false,
                            false,
                            flags,
                            &[],
                        )
                        .unwrap();
                    assert_eq!(words[1], if enabled { 0x00010400 } else { 0x00010300 });
                }
            }
            let cache = module.spirv_codegen_cache.lock().unwrap();
            assert_eq!(cache.len(), 6);
            for entry in ["cs", "vs", "fs"] {
                let keys: Vec<_> = cache
                    .keys()
                    .filter(|key| key.entry_point == entry)
                    .collect();
                assert_eq!(keys.len(), 2);
                assert_ne!(keys[0], keys[1]);
                assert_ne!(
                    keys[0].workarounds.use_spirv_1_4,
                    keys[1].workarounds.use_spirv_1_4
                );
            }
            assert_eq!(module.codegen_miss_count(), 6);
        }
    }

    #[test]
    fn writer_feature_flags_partition_codegen_caches() {
        let module = parse_and_validate_wgsl(
            r#"
@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
"#,
        )
        .unwrap();
        let mut variants = vec![(false, false, yawgpu_hal::HalShaderWorkarounds::default())];
        variants.push((true, false, Default::default()));
        variants.push((false, true, Default::default()));
        for index in 0..6 {
            let mut flags = yawgpu_hal::HalShaderWorkarounds::default();
            match index {
                0 => flags.use_demote_to_helper_invocation = true,
                1 => flags.native_dot_4x8_packed = true,
                2 => flags.use_zero_initialize_workgroup_memory = true,
                3 => flags.use_maximal_reconvergence = true,
                4 => flags.use_subgroup_uniform_control_flow = true,
                _ => flags.use_spirv_1_4 = true,
            }
            variants.push((false, false, flags));
        }
        for _ in 0..2 {
            for &(point_size, memory_model, flags) in &variants {
                module
                    .generate_spirv(
                        "vs",
                        ShaderStage::Vertex,
                        &PipelineConstants::default(),
                        memory_model,
                        0,
                        &[],
                        None,
                        false,
                        0,
                        true,
                        point_size,
                        flags,
                        &[],
                    )
                    .unwrap();
            }
            assert_eq!(module.codegen_miss_count(), variants.len());
        }
        for _ in 0..2 {
            for disabled in [false, true] {
                let mut flags = yawgpu_hal::HalShaderWorkarounds::default();
                flags.disable_demote_to_helper = disabled;
                module
                    .generate_render_vertex_msl(
                        "vs",
                        &MslBindingMap {
                            resources: Vec::new(),
                        },
                        &[],
                        false,
                        &PipelineConstants::default(),
                        0,
                        flags,
                    )
                    .unwrap();
            }
            assert_eq!(module.codegen_miss_count(), variants.len() + 2);
        }
    }

    #[test]
    fn fragment_depth_range_trigger_and_spirv_codegen_cache() {
        let module = parse_and_validate_wgsl(
            r#"
@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0, 0, 0, 1); }
@fragment fn depth() -> @builtin(frag_depth) f32 { return 0.9; }
struct Out { @builtin(frag_depth) depth: f32 }
@fragment fn struct_depth() -> Out { return Out(0.9); }
@fragment fn color() -> @location(0) vec4f { return vec4f(1); }
@fragment fn pixel_center(@location(0) @interpolate(perspective, sample) uv: vec2f,
    @builtin(position) p: vec4f)
    -> @location(0) vec4f { return p + vec4f(uv, 0, 0); }
@fragment fn pixel_depth(@location(0) @interpolate(perspective, sample) uv: vec2f,
    @builtin(position) p: vec4f) -> Out { return Out(p.z + uv.x); }
"#,
        )
        .unwrap();
        for (entry, uses_pixel_center, writes_depth) in [
            ("depth", false, true),
            ("struct_depth", false, true),
            ("color", false, false),
            ("pixel_center", true, false),
            ("pixel_depth", true, true),
            ("vs", false, false),
            ("missing", false, false),
        ] {
            for sample_count in [1, 4] {
                let pixel_center = uses_pixel_center && sample_count > 1;
                // Pixel-center remains enabled even when depth-range is disabled.
                assert_eq!(
                    module.fragment_needs_pixel_center_polyfill(entry, sample_count),
                    pixel_center
                );
                for unclipped in [false, true] {
                    assert_eq!(
                        module.fragment_needs_depth_range(entry, sample_count, unclipped),
                        (pixel_center || writes_depth) && !unclipped,
                        "entry={entry}, sample_count={sample_count}, unclipped={unclipped}",
                    );
                }
            }
        }
        assert!(!module.fragment_needs_depth_range("pixel_center", 4, true));

        for (index, entry) in ["depth", "pixel_center", "pixel_depth"]
            .into_iter()
            .enumerate()
        {
            let generate = |unclipped| {
                module
                    .generate_spirv(
                        entry,
                        ShaderStage::Fragment,
                        &PipelineConstants::default(),
                        false,
                        0,
                        &[],
                        module
                            .fragment_needs_pixel_center_polyfill(entry, 4)
                            .then_some(1),
                        module.fragment_needs_depth_range(entry, 4, unclipped),
                        16,
                        true,
                        false,
                        Default::default(),
                        &[],
                    )
                    .unwrap()
            };
            let clipped = generate(false);
            let unclipped = generate(true);
            assert_ne!(clipped, unclipped);
            assert_eq!(module.codegen_miss_count(), (index + 1) * 2);
            assert_eq!(generate(false), clipped);
            assert_eq!(generate(true), unclipped);
            assert_eq!(module.codegen_miss_count(), (index + 1) * 2);
        }
    }

    #[test]
    fn generate_spirv_keeps_robustness_with_vulkan_memory_model_toggle() {
        let module = parse_and_validate_wgsl(
            r#"
struct Data {
  values: array<u32>,
}

@group(0) @binding(0) var<storage, read_write> data: Data;

@compute @workgroup_size(1)
fn cs() {
  data.values[0] = data.values[0] + 1u;
}
"#,
        )
        .unwrap();

        for vulkan_memory_model in [false, true] {
            let spirv = module
                .generate_spirv(
                    "cs",
                    ShaderStage::Compute,
                    &PipelineConstants::default(),
                    vulkan_memory_model,
                    0,
                    &[],
                    None,
                    false,
                    0,
                    true,
                    false,
                    Default::default(),
                    &[],
                )
                .unwrap();
            assert_eq!(spirv.first().copied(), Some(0x0723_0203));
        }
    }

    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_from_tint() {
        let generated = parse_and_validate_wgsl(
            r#"
@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .unwrap()
        .generate_glsl("cs", ShaderStage::Compute, &PipelineConstants::default())
        .unwrap();

        assert_eq!(generated.entry_point, "cs");
        assert!(generated.source.contains("#version 310 es"));
    }

    /// F2 (specs/tracking/tint-integration-refactor.md, slice R6): only the
    /// vertex stage requests Tint's `first_instance_offset`, since only
    /// vertex shaders read `@builtin(instance_index)`.
    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_requests_first_instance_offset_for_vertex_stage_only() {
        let vertex_glsl = parse_and_validate_wgsl(
            r#"
@vertex
fn vs(@builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  return vec4f(f32(ii), 0.0, 0.0, 1.0);
}
"#,
        )
        .unwrap()
        .generate_glsl("vs", ShaderStage::Vertex, &PipelineConstants::default())
        .unwrap();
        // Tint's internal `tint_first_instance` symbol never reaches the
        // printed GLSL text (see yawgpu-tint's
        // `generate_glsl_first_instance_offset_only_applied_when_requested`)
        // -- the offset shows up as a `tint_immediates` array read instead.
        assert!(
            vertex_glsl.source.contains("tint_immediates"),
            "GLSL:\n{}",
            vertex_glsl.source
        );

        let fragment_glsl = parse_and_validate_wgsl(
            r#"
@fragment
fn fs() -> @location(0) vec4f {
  return vec4f(0.0);
}
"#,
        )
        .unwrap()
        .generate_glsl("fs", ShaderStage::Fragment, &PipelineConstants::default())
        .unwrap();
        assert!(
            !fragment_glsl.source.contains("tint_immediates"),
            "GLSL:\n{}",
            fragment_glsl.source
        );
    }

    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_clamps_only_selected_fragment_depth_entry() {
        let module = parse_and_validate_wgsl(
            r#"
@fragment fn depth() -> @builtin(frag_depth) f32 { return 1.5; }
@fragment fn color() -> @location(0) vec4f { return vec4f(1.0); }
@vertex fn vertex(@builtin(instance_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i), 0.0, 0.0, 1.0);
}
"#,
        )
        .unwrap();
        let constants = PipelineConstants::default();
        let depth = module
            .generate_glsl("depth", ShaderStage::Fragment, &constants)
            .unwrap();
        assert!(depth.source.contains("clamp("), "{}", depth.source);
        assert!(
            depth.source.contains("uintBitsToFloat(tint_immediates[1"),
            "{}",
            depth.source
        );
        assert!(
            depth.source.contains("uintBitsToFloat(tint_immediates[2"),
            "{}",
            depth.source
        );
        let color = module
            .generate_glsl("color", ShaderStage::Fragment, &constants)
            .unwrap();
        assert!(!color.source.contains("clamp("), "{}", color.source);
        assert!(
            !color.source.contains("tint_immediates"),
            "{}",
            color.source
        );
        let vertex = module
            .generate_glsl("vertex", ShaderStage::Vertex, &constants)
            .unwrap();
        for source in [&depth.source, &vertex.source] {
            assert!(
                source.contains("uniform uint tint_immediates[4]"),
                "{source}"
            );
        }
        assert_eq!(
            depth.source,
            module
                .generate_glsl("depth", ShaderStage::Fragment, &constants)
                .unwrap()
                .source
        );
    }

    /// F2 (specs/tracking/tint-integration-refactor.md, slice R6): pins
    /// `tint_bindings_for_glsl`'s identity remap end-to-end through
    /// `ReflectedModule::generate_glsl`. Without the remap, Tint's default
    /// `GenerateBindings` would renumber the non-sequential `@binding(3)`
    /// storage buffer/storage texture to the next dense binding (see yawgpu-tint's
    /// `generate_glsl_default_bindings_renumber_sequentially_not_identity`),
    /// which would desync from `yawgpu-hal`'s GLES backend -- it always
    /// binds GLES buffer/image units at the raw WGSL binding number.
    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_flattens_non_sequential_wgsl_binding_numbers() {
        let generated = parse_and_validate_wgsl(
            r#"
struct Uniforms {
  scale: f32,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(3) var<storage, read_write> data: array<u32>;
@group(0) @binding(7) var tex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1)
fn cs() {
  data[0] = u32(u.scale);
  textureStore(tex, vec2i(0, 0), vec4f(1.0));
}
"#,
        )
        .unwrap()
        .generate_glsl("cs", ShaderStage::Compute, &PipelineConstants::default())
        .unwrap();
        assert!(
            generated
                .source
                .contains("layout(binding = 0, std140)\nuniform"),
            "GLSL:\n{}",
            generated.source
        );
        assert!(
            generated
                .source
                .contains("layout(binding = 0, std430)\nbuffer"),
            "GLSL:\n{}",
            generated.source
        );
        assert!(
            generated
                .source
                .contains("layout(binding = 0, rgba8) uniform highp writeonly image2D"),
            "GLSL:\n{}",
            generated.source
        );
        assert_eq!(
            generated.binding_remaps,
            vec![
                yawgpu_hal::HalGlesBindingRemap::new(
                    0,
                    0,
                    yawgpu_hal::HalGlesBindingClass::UniformBuffer,
                    0,
                ),
                yawgpu_hal::HalGlesBindingRemap::new(
                    0,
                    3,
                    yawgpu_hal::HalGlesBindingClass::StorageBuffer,
                    0,
                ),
                yawgpu_hal::HalGlesBindingRemap::new(
                    0,
                    7,
                    yawgpu_hal::HalGlesBindingClass::StorageTexture,
                    0,
                ),
            ]
        );
    }

    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_texture_num_levels_without_sampler_keeps_metadata_slot() {
        let generated = parse_and_validate_wgsl(
            r#"
@group(2) @binding(7) var tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(1)
fn cs() {
  dst[0] = textureNumLevels(tex);
}
"#,
        )
        .unwrap()
        .generate_glsl("cs", ShaderStage::Compute, &PipelineConstants::default())
        .unwrap();

        assert!(
            generated.source.contains("TintTextureUniformData"),
            "GLSL:\n{}",
            generated.source
        );
        assert_eq!(generated.texture_metadata_ubo_binding, Some(0));
        assert_eq!(
            generated.texture_metadata_slots,
            vec![yawgpu_hal::HalTextureMetadataSlot {
                offset: 0,
                texture_group: 2,
                texture_binding: 7,
            }]
        );
    }

    #[cfg(feature = "gles")]
    #[test]
    fn generate_glsl_flattens_colliding_bindings_across_groups() {
        let generated = parse_and_validate_wgsl(
            r#"
struct U {
  x: u32,
}
@group(0) @binding(0) var<uniform> u0: U;
@group(1) @binding(0) var<uniform> u1: U;
@group(0) @binding(1) var<storage, read_write> s0: array<u32>;
@group(1) @binding(1) var<storage, read_write> s1: array<u32>;

@compute @workgroup_size(1)
fn cs() {
  s0[0] = u0.x;
  s1[0] = u1.x;
}
"#,
        )
        .unwrap()
        .generate_glsl("cs", ShaderStage::Compute, &PipelineConstants::default())
        .unwrap();

        assert!(
            generated
                .source
                .contains("layout(binding = 0, std140)\nuniform"),
            "GLSL:\n{}",
            generated.source
        );
        assert!(
            generated
                .source
                .contains("layout(binding = 1, std140)\nuniform"),
            "GLSL:\n{}",
            generated.source
        );
        assert_eq!(
            generated.binding_remaps,
            vec![
                yawgpu_hal::HalGlesBindingRemap::new(
                    0,
                    0,
                    yawgpu_hal::HalGlesBindingClass::UniformBuffer,
                    0,
                ),
                yawgpu_hal::HalGlesBindingRemap::new(
                    1,
                    0,
                    yawgpu_hal::HalGlesBindingClass::UniformBuffer,
                    1,
                ),
                yawgpu_hal::HalGlesBindingRemap::new(
                    0,
                    1,
                    yawgpu_hal::HalGlesBindingClass::StorageBuffer,
                    0,
                ),
                yawgpu_hal::HalGlesBindingRemap::new(
                    1,
                    1,
                    yawgpu_hal::HalGlesBindingClass::StorageBuffer,
                    1,
                ),
            ]
        );
    }

    #[test]
    fn generate_msl_uses_metal_binding_indices_from_remap() {
        let module = parse_and_validate_wgsl(
            r#"
struct U {
  x: vec4<f32>,
}

struct S {
  x: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> s: S;
@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

@compute @workgroup_size(1)
fn cs() {
  let dims = textureDimensions(tex);
  let sampled = textureSampleLevel(tex, samp, vec2<f32>(0.5), 0.0);
  s.x = u32(u.x.x + sampled.x) + u32(dims.x);
}
"#,
        )
        .unwrap();

        let generated = module
            .generate_msl(
                "cs",
                &MslBindingMap {
                    resources: vec![
                        MslResourceBinding {
                            group: 0,
                            binding: 0,
                            metal_index: 4,
                            ext_params_buffer_slot: None,
                            kind: MslResourceBindingKind::Buffer,
                        },
                        MslResourceBinding {
                            group: 0,
                            binding: 1,
                            metal_index: 7,
                            ext_params_buffer_slot: None,
                            kind: MslResourceBindingKind::Buffer,
                        },
                        MslResourceBinding {
                            group: 0,
                            binding: 2,
                            metal_index: 5,
                            ext_params_buffer_slot: None,
                            kind: MslResourceBindingKind::Texture,
                        },
                        MslResourceBinding {
                            group: 0,
                            binding: 3,
                            metal_index: 6,
                            ext_params_buffer_slot: None,
                            kind: MslResourceBindingKind::Sampler,
                        },
                    ],
                },
                &PipelineConstants::default(),
                0,
                Default::default(),
            )
            .unwrap();

        assert!(generated.source.contains("[[buffer(4)]]"));
        assert!(generated.source.contains("[[buffer(7)]]"));
        assert!(generated.source.contains("[[texture(5)]]"));
        assert!(generated.source.contains("[[sampler(6)]]"));
    }

    #[test]
    fn generate_msl_skips_unused_layout_bindings() {
        let module = parse_and_validate_wgsl(
            r#"
struct U {
  x: u32,
}

struct Unused {
  x: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> unused: Unused;

@compute @workgroup_size(1)
fn cs() {
  _ = u.x;
}
"#,
        )
        .unwrap();

        let generated = module
            .generate_msl(
                "cs",
                &MslBindingMap {
                    resources: vec![
                        MslResourceBinding {
                            group: 0,
                            binding: 0,
                            metal_index: 4,
                            ext_params_buffer_slot: None,
                            kind: MslResourceBindingKind::Buffer,
                        },
                        MslResourceBinding {
                            group: 0,
                            binding: 1,
                            metal_index: 7,
                            ext_params_buffer_slot: None,
                            kind: MslResourceBindingKind::Buffer,
                        },
                    ],
                },
                &PipelineConstants::default(),
                0,
                Default::default(),
            )
            .unwrap();

        assert!(generated.source.contains("[[buffer(4)]]"));
        assert!(!generated.source.contains("[[buffer(7)]]"));
    }

    #[test]
    fn supported_wgsl_language_features_allow_packed_4x8_and_linear_indexing() {
        if !yawgpu_tint::HAVE_TINT {
            return;
        }

        parse_and_validate_wgsl(
            r#"
requires packed_4x8_integer_dot_product;
requires linear_indexing;

@compute @workgroup_size(1)
fn cs(@builtin(global_invocation_index) index: u32) {
  let packed = dot4I8Packed(1u, 2u);
  _ = packed;
  _ = index;
}
"#,
        )
        .expect("packed_4x8 and linear_indexing are in yawgpu's supported WGSL set");
    }

    /// Block 119 R3: both builtins reflect independently, including through a
    /// struct parameter, and a name that is not a compute entry uses neither.
    #[test]
    fn compute_linear_indexing_reflects_each_builtin() {
        if !yawgpu_tint::HAVE_TINT {
            return;
        }

        let module = parse_and_validate_wgsl(
            r#"
requires linear_indexing;

struct Input {
  @builtin(global_invocation_index) index: u32,
}

@compute @workgroup_size(1)
fn neither() {}

@compute @workgroup_size(1)
fn global(input: Input) { _ = input.index; }

@compute @workgroup_size(1)
fn workgroup(@builtin(workgroup_index) index: u32) { _ = index; }

@compute @workgroup_size(1)
fn both(input: Input, @builtin(workgroup_index) index: u32) { _ = input.index; _ = index; }
"#,
        )
        .unwrap();

        let reflected = |global_invocation_index, workgroup_index| ReflectedLinearIndexing {
            global_invocation_index,
            workgroup_index,
        };
        assert_eq!(
            module.compute_linear_indexing("neither"),
            reflected(false, false)
        );
        assert_eq!(
            module.compute_linear_indexing("global"),
            reflected(true, false)
        );
        assert_eq!(
            module.compute_linear_indexing("workgroup"),
            reflected(false, true)
        );
        assert_eq!(
            module.compute_linear_indexing("both"),
            reflected(true, true)
        );
        assert_eq!(
            module.compute_linear_indexing("missing"),
            reflected(false, false)
        );
    }

    /// Block 119 R8: both newly reported language features compile on all three
    /// backends with the default supported set.
    #[test]
    fn supported_wgsl_language_features_allow_buffer_view_and_swizzle_assignment() {
        if !yawgpu_tint::HAVE_TINT {
            return;
        }

        let module = parse_and_validate_wgsl(
            r#"
requires buffer_view;
requires swizzle_assignment;

@group(0) @binding(0) var<storage, read_write> data: buffer<32>;

@compute @workgroup_size(1)
fn cs() {
  let view = bufferView<array<u32, 4>>(&data, 16);
  view[0] = 1u;

  var value = vec4u(0u);
  value.zx = vec2u(1u, 2u);
  view[1] = value.x;
}
"#,
        )
        .expect("buffer_view and swizzle_assignment are in yawgpu's supported WGSL set");

        let bindings = module.resource_bindings_for_entry("cs").unwrap();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].min_binding_size, 32);
    }

    /// Block 119 R5a: core's real GLES path, with its flat binding remap, keeps the
    /// `tint_immediates` array the HAL's compute upload writes.
    #[cfg(feature = "gles")]
    #[test]
    fn dispatch_indirect_validation_glsl_declares_compute_immediates() {
        if !yawgpu_tint::HAVE_TINT {
            return;
        }
        let module =
            parse_and_validate_wgsl(crate::device::DISPATCH_INDIRECT_VALIDATION_WGSL).unwrap();

        let generated = module
            .generate_glsl("main", ShaderStage::Compute, &PipelineConstants::default())
            .unwrap();

        assert!(
            generated
                .source
                .contains("layout(location = 0) uniform uint tint_immediates[4];"),
            "GLSL:\n{}",
            generated.source
        );
        assert!(generated.source.contains("layout(binding = 0, std430)"));
        assert!(generated.source.contains("layout(binding = 1, std430)"));
    }

    /// Block 119 R9: the shim rejects a `requires` for `fragment_depth`, which
    /// stays out of yawgpu's supported set.
    #[test]
    fn supported_wgsl_language_features_reject_fragment_depth() {
        if !yawgpu_tint::HAVE_TINT {
            return;
        }

        assert!(parse_and_validate_wgsl("requires fragment_depth;\n").is_err());
    }

    #[test]
    fn supported_wgsl_language_features_allow_subgroup_language_features() {
        if !yawgpu_tint::HAVE_TINT {
            return;
        }

        parse_and_validate_wgsl(
            r#"
requires subgroup_id;
requires subgroup_uniformity;

@compute @workgroup_size(1)
fn cs() {}
"#,
        )
        .expect("subgroup_id and subgroup_uniformity are in yawgpu's supported WGSL set");
    }
}
