use std::sync::Arc;

#[cfg(feature = "tiled")]
use parking_lot::Mutex;
#[cfg(feature = "tiled")]
use yawgpu_hal::{
    HalSubpassAttachmentLayout, HalSubpassDependency, HalSubpassDependencyType,
    HalSubpassInputAttachment, HalSubpassLayout, HalSubpassPassLayout, HalSubpassRenderPass,
};

use crate::adapter::{tiled_capabilities_for_backend, tiled_features_supported, TiledCapabilities};
#[cfg(feature = "tiled")]
use crate::bind_group::*;
#[cfg(feature = "tiled")]
use crate::buffer::*;
#[cfg(feature = "tiled")]
use crate::command_encoder::*;
#[cfg(feature = "tiled")]
use crate::copy::*;
use crate::device::Device;
use crate::error::ErrorKind;
#[cfg(feature = "tiled")]
use crate::extent::Extent3d;
use crate::format::TextureFormat;
#[cfg(feature = "tiled")]
use crate::limits::Limits;
#[cfg(feature = "tiled")]
use crate::pass::*;
#[cfg(feature = "tiled")]
use crate::render_pipeline::*;
#[cfg(feature = "tiled")]
use crate::texture::{hal_texture_format, InitAspect, TextureDimension, TextureUsage};
#[cfg(feature = "tiled")]
use crate::texture_view::{TextureView, TextureViewDimension};

/// Sentinel source attachment index for the depth-stencil attachment.
pub const DEPTH_STENCIL_ATTACHMENT_INDEX: u32 = u32::MAX;

/// Describes one subpass attachment slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttachmentLayout {
    /// Format.
    pub format: TextureFormat,
    /// Sample count.
    pub sample_count: u32,
}

/// Describes one input attachment source mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubpassInputAttachment {
    /// Bind group.
    pub group: u32,
    /// Binding.
    pub binding: u32,
    /// Source subpass.
    pub source_subpass: u32,
    /// Source attachment index, or `DEPTH_STENCIL_ATTACHMENT_INDEX`.
    pub source_attachment: u32,
}

/// Enumerates subpass dependency kind values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubpassDependencyType {
    /// Color to input variant.
    ColorToInput,
    /// Depth to input variant.
    DepthToInput,
    /// Color and depth to input variant.
    ColorDepthToInput,
}

/// Describes one subpass dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubpassDependency {
    /// Source subpass.
    pub src_subpass: u32,
    /// Destination subpass.
    pub dst_subpass: u32,
    /// Dependency kind.
    pub dependency_type: SubpassDependencyType,
    /// Whether dependency is region-local.
    pub by_region: bool,
}

/// Describes one subpass in a pass layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubpassLayoutDesc {
    /// Color attachment slot indices used by this subpass.
    pub color_attachment_indices: Vec<u32>,
    /// Whether this subpass uses the depth-stencil slot.
    pub uses_depth_stencil: bool,
    /// Input attachment mappings for this subpass.
    pub input_attachments: Vec<SubpassInputAttachment>,
}

/// Describes a subpass pass layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubpassPassLayoutDescriptor {
    /// Color attachment slot layouts.
    pub color_attachments: Vec<AttachmentLayout>,
    /// Optional depth-stencil attachment layout.
    pub depth_stencil_attachment: Option<AttachmentLayout>,
    /// Subpasses.
    pub subpasses: Vec<SubpassLayoutDesc>,
    /// Dependencies.
    pub dependencies: Vec<SubpassDependency>,
    /// Descriptor error from FFI conversion.
    pub error: Option<String>,
}

impl SubpassPassLayoutDescriptor {
    /// Returns the sample counts of the defined color slots and the depth-stencil attachment.
    pub(crate) fn attachment_sample_counts(&self) -> impl Iterator<Item = u32> + '_ {
        self.color_attachments
            .iter()
            .filter(|attachment| !attachment.format.is_undefined())
            .chain(self.depth_stencil_attachment.iter())
            .map(|attachment| attachment.sample_count)
    }
}

/// Maps each input attachment of `subpass_index` to its Metal `[[color(N)]]`
/// slot: key = the input's `(group, binding)`, value = the source color
/// attachment index it reads (`SubpassInputAttachment::source_attachment`).
pub(crate) fn compute_subpass_color_slots(
    layout: &SubpassPassLayoutDescriptor,
    subpass_index: u32,
) -> Vec<((u32, u32), u32)> {
    layout
        .subpasses
        .get(subpass_index as usize)
        .map(|subpass| {
            subpass
                .input_attachments
                .iter()
                .map(|input| ((input.group, input.binding), input.source_attachment))
                .collect()
        })
        .unwrap_or_default()
}

/// Stores a reusable subpass pass layout.
#[derive(Debug, Clone)]
pub struct SubpassPassLayout {
    inner: Arc<SubpassPassLayoutInner>,
}

/// Holds shared subpass pass layout state.
#[derive(Debug)]
pub(crate) struct SubpassPassLayoutInner {
    pub(crate) descriptor: SubpassPassLayoutDescriptor,
    pub(crate) is_error: bool,
}

impl SubpassPassLayout {
    /// Creates a new layout.
    #[must_use]
    pub(crate) fn new(descriptor: SubpassPassLayoutDescriptor, is_error: bool) -> Self {
        Self {
            inner: Arc::new(SubpassPassLayoutInner {
                descriptor,
                is_error,
            }),
        }
    }

    /// Returns the descriptor.
    #[must_use]
    pub fn descriptor(&self) -> &SubpassPassLayoutDescriptor {
        &self.inner.descriptor
    }

    /// Returns true when this object is error.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.inner.is_error
    }

    /// Returns true when both handles share the same backing object.
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Returns whether the layouts share a backing object or are both valid and
    /// have equal attachments, subpasses, and dependencies in descriptor order.
    #[must_use]
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        if self.same(other) {
            return true;
        }
        if self.is_error() || other.is_error() {
            return false;
        }

        let left = self.descriptor();
        let right = other.descriptor();
        left.color_attachments == right.color_attachments
            && left.depth_stencil_attachment == right.depth_stencil_attachment
            && left.subpasses == right.subpasses
            && left.dependencies == right.dependencies
    }
}

/// Converts a subpass pass layout descriptor to the HAL representation.
#[cfg(feature = "tiled")]
pub(crate) fn hal_subpass_pass_layout(
    layout: &SubpassPassLayoutDescriptor,
) -> HalSubpassPassLayout {
    HalSubpassPassLayout {
        color_attachments: layout
            .color_attachments
            .iter()
            .map(|attachment| HalSubpassAttachmentLayout {
                format: hal_texture_format(attachment.format),
                sample_count: attachment.sample_count,
            })
            .collect(),
        depth_stencil_attachment: layout.depth_stencil_attachment.map(|attachment| {
            HalSubpassAttachmentLayout {
                format: hal_texture_format(attachment.format),
                sample_count: attachment.sample_count,
            }
        }),
        subpasses: layout
            .subpasses
            .iter()
            .map(|subpass| HalSubpassLayout {
                color_attachment_indices: subpass.color_attachment_indices.clone(),
                uses_depth_stencil: subpass.uses_depth_stencil,
                input_attachments: subpass
                    .input_attachments
                    .iter()
                    .map(|input| HalSubpassInputAttachment {
                        group: input.group,
                        binding: input.binding,
                        source_subpass: input.source_subpass,
                        source_attachment: input.source_attachment,
                    })
                    .collect(),
            })
            .collect(),
        dependencies: layout
            .dependencies
            .iter()
            .map(|dependency| HalSubpassDependency {
                src_subpass: dependency.src_subpass,
                dst_subpass: dependency.dst_subpass,
                dependency_type: match dependency.dependency_type {
                    SubpassDependencyType::ColorToInput => HalSubpassDependencyType::ColorToInput,
                    SubpassDependencyType::DepthToInput => HalSubpassDependencyType::DepthToInput,
                    SubpassDependencyType::ColorDepthToInput => {
                        HalSubpassDependencyType::ColorDepthToInput
                    }
                },
                by_region: dependency.by_region,
            })
            .collect(),
    }
}

/// Enumerates subpass attachment resources.
#[cfg(feature = "tiled")]
#[derive(Debug, Clone)]
pub enum SubpassAttachmentResource {
    /// Persistent texture view.
    Persistent {
        /// View.
        view: Arc<TextureView>,
        /// Resolve target.
        resolve_target: Option<Arc<TextureView>>,
    },
    // TODO(tiled 2.4): Transient arm
}

/// Describes one color attachment binding.
#[cfg(feature = "tiled")]
#[derive(Debug, Clone)]
pub struct SubpassColorAttachmentBinding {
    /// Resource.
    pub resource: SubpassAttachmentResource,
    /// Load op.
    pub load_op: LoadOp,
    /// Store op.
    pub store_op: StoreOp,
    /// Clear value.
    pub clear_value: Color,
}

/// Describes one depth-stencil attachment binding.
#[cfg(feature = "tiled")]
#[derive(Debug, Clone)]
pub struct SubpassDepthStencilAttachmentBinding {
    /// Resource.
    pub resource: SubpassAttachmentResource,
    /// Depth load op.
    pub depth_load_op: LoadOp,
    /// Depth store op.
    pub depth_store_op: StoreOp,
    /// Depth clear value.
    pub depth_clear_value: f32,
    /// Stencil load op.
    pub stencil_load_op: LoadOp,
    /// Stencil store op.
    pub stencil_store_op: StoreOp,
    /// Stencil clear value.
    pub stencil_clear_value: u32,
}

/// Describes a subpass render pass begin operation.
#[cfg(feature = "tiled")]
#[derive(Debug, Clone)]
pub struct SubpassRenderPassDescriptor {
    /// Pass layout.
    pub pass_layout: Arc<SubpassPassLayout>,
    /// Pass extent.
    pub extent: Extent3d,
    /// Color attachments by slot.
    pub color_attachments: Vec<SubpassColorAttachmentBinding>,
    /// Depth-stencil attachment.
    pub depth_stencil_attachment: Option<SubpassDepthStencilAttachmentBinding>,
    /// Descriptor error from FFI conversion.
    pub error: Option<String>,
}

/// Builds the attachment writes that seed the whole subpass pass's scope.
#[cfg(feature = "tiled")]
pub(crate) fn subpass_attachment_scope_uses(
    descriptor: &SubpassRenderPassDescriptor,
) -> Vec<TextureScopeUse> {
    let mut uses = Vec::new();
    for attachment in &descriptor.color_attachments {
        let SubpassAttachmentResource::Persistent {
            view,
            resolve_target,
        } = &attachment.resource;
        uses.push(texture_attachment_scope_use(
            view,
            TextureAccess::AttachmentWrite,
            TextureAspectMask::COLOR,
            None,
        ));
        if let Some(resolve_target) = resolve_target {
            uses.push(texture_attachment_scope_use(
                resolve_target,
                TextureAccess::AttachmentWrite,
                TextureAspectMask::COLOR,
                None,
            ));
        }
    }
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        let SubpassAttachmentResource::Persistent { view, .. } = &attachment.resource;
        if let Some(caps) = view.texture().view_format_caps(view.format()) {
            for (present, aspect) in [
                (caps.aspects.depth, TextureAspectMask::DEPTH),
                (caps.aspects.stencil, TextureAspectMask::STENCIL),
            ] {
                if present {
                    uses.push(texture_attachment_scope_use(
                        view,
                        TextureAccess::AttachmentWrite,
                        aspect,
                        None,
                    ));
                }
            }
        }
    }
    uses
}

/// Stores the data needed to replay one subpass draw.
#[cfg(feature = "tiled")]
#[derive(Debug, Clone)]
pub(crate) struct SubpassDrawExecution {
    pub(crate) subpass_index: u32,
    pub(crate) pipeline: Arc<RenderPipeline>,
    pub(crate) bind_groups: std::collections::BTreeMap<u32, BoundBindGroup>,
    pub(crate) vertex_buffers: std::collections::BTreeMap<u32, BoundVertexBuffer>,
    #[allow(dead_code)]
    pub(crate) index_buffer: Option<BoundIndexBuffer>,
    pub(crate) viewport: Option<Viewport>,
    pub(crate) scissor_rect: Option<ScissorRect>,
    pub(crate) draw: RenderDrawExecution,
}

#[cfg(feature = "tiled")]
#[derive(Debug, Default)]
struct SubpassDrawState {
    usage_scope: RenderUsageScope,
    render_pipeline: Option<Arc<RenderPipeline>>,
    bind_groups: std::collections::BTreeMap<u32, BoundBindGroup>,
    vertex_buffers: std::collections::BTreeMap<u32, BoundVertexBuffer>,
    index_buffer: Option<BoundIndexBuffer>,
    viewport: Option<Viewport>,
    scissor_rect: Option<ScissorRect>,
    draws: Vec<SubpassDrawExecution>,
}

/// Stores subpass render pass state.
#[cfg(feature = "tiled")]
#[derive(Debug, Clone)]
pub struct SubpassRenderPass {
    inner: Arc<SubpassRenderPassInner>,
}

/// Holds subpass render pass shared state.
#[cfg(feature = "tiled")]
#[derive(Debug)]
pub(crate) struct SubpassRenderPassInner {
    encoder: CommandEncoder,
    token: PassToken,
    layout: Arc<SubpassPassLayout>,
    extent: Extent3d,
    color_attachments: Mutex<Vec<SubpassColorAttachmentBinding>>,
    depth_stencil_attachment: Mutex<Option<SubpassDepthStencilAttachmentBinding>>,
    color_attachment_count: usize,
    has_depth_stencil_attachment: bool,
    hal: Mutex<Option<HalSubpassRenderPass>>,
    active_subpass: Mutex<u32>,
    draw_state: Mutex<SubpassDrawState>,
    ended: Mutex<bool>,
    is_error: bool,
}

#[cfg(feature = "tiled")]
impl SubpassRenderPass {
    /// Creates a new subpass render pass.
    pub(crate) fn new(
        encoder: CommandEncoder,
        token: PassToken,
        descriptor: SubpassRenderPassDescriptor,
        hal: Option<HalSubpassRenderPass>,
        is_error: bool,
        usage_scope: RenderUsageScope,
    ) -> Self {
        Self {
            inner: Arc::new(SubpassRenderPassInner {
                encoder,
                token,
                layout: Arc::clone(&descriptor.pass_layout),
                extent: descriptor.extent,
                color_attachment_count: descriptor.color_attachments.len(),
                has_depth_stencil_attachment: descriptor.depth_stencil_attachment.is_some(),
                color_attachments: Mutex::new(descriptor.color_attachments),
                depth_stencil_attachment: Mutex::new(descriptor.depth_stencil_attachment),
                hal: Mutex::new(hal),
                active_subpass: Mutex::new(0),
                draw_state: Mutex::new(SubpassDrawState {
                    usage_scope,
                    ..SubpassDrawState::default()
                }),
                ended: Mutex::new(false),
                is_error,
            }),
        }
    }

    /// Returns true when this object is error.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.inner.is_error
    }

    /// Returns the active subpass index.
    #[must_use]
    pub fn active_subpass(&self) -> u32 {
        *self.inner.active_subpass.lock()
    }

    /// Returns the color attachment count at begin, including after the pass ends.
    #[must_use]
    pub fn color_attachment_count(&self) -> usize {
        self.inner.color_attachment_count
    }

    /// Returns whether the pass began with a depth-stencil attachment, even after end.
    #[must_use]
    pub fn has_depth_stencil_attachment(&self) -> bool {
        self.inner.has_depth_stencil_attachment
    }

    /// Advances to the next subpass.
    pub fn next_subpass(&self) -> Option<String> {
        if *self.inner.ended.lock() {
            return Some("subpass render pass has already ended".to_owned());
        }
        if self.is_error() {
            return None;
        }
        let subpass_count = self.inner.layout.descriptor().subpasses.len() as u32;
        let mut active = self.inner.active_subpass.lock();
        if active.saturating_add(1) >= subpass_count {
            self.inner
                .encoder
                .record_first_error("subpass render pass cannot advance past the last subpass");
            return None;
        }
        if let Some(pass) = self.inner.hal.lock().as_mut() {
            if let Err(error) = pass.next_subpass() {
                let message = error.to_string();
                self.inner.encoder.record_first_error(message.clone());
                return Some(message);
            }
        }
        *active += 1;
        let mut draw_state = self.inner.draw_state.lock();
        draw_state.render_pipeline = None;
        draw_state.bind_groups.clear();
        draw_state.vertex_buffers.clear();
        draw_state.index_buffer = None;
        // All subpasses share one scope, including resources no longer bound.
        None
    }

    /// Ends the subpass render pass.
    pub fn end(&self) -> Option<String> {
        self.finish_pass(false)
    }

    /// Sets pipeline on this subpass render pass.
    pub fn set_pipeline(&self, pipeline: Arc<RenderPipeline>) -> Option<String> {
        self.record_draw_command(|state, active_subpass| {
            validate_subpass_pipeline_compatible(&self.inner.layout, active_subpass, &pipeline)?;
            state.render_pipeline = Some(pipeline);
            Ok(())
        })
    }

    /// Records a validation error against the subpass render pass.
    pub fn record_validation_error(&self, message: impl Into<String>) -> Option<String> {
        self.record_draw_command(|_, _| Err(message.into()))
    }

    /// Sets or clears a bind group.
    pub fn set_bind_group(
        &self,
        index: u32,
        group: Option<Arc<BindGroup>>,
        dynamic_offsets: Vec<u32>,
        limits: Limits,
    ) -> Option<String> {
        self.record_draw_command(|state, _| {
            validate_set_bind_group(index, group.as_deref(), &dynamic_offsets, limits)?;
            if let Some(group) = group {
                self.inner
                    .encoder
                    .record_referenced_buffers(bind_group_buffer_resources(&group));
                self.inner
                    .encoder
                    .record_referenced_textures(bind_group_texture_resources(&group));
                let bound = BoundBindGroup {
                    group,
                    dynamic_offsets,
                };
                state.usage_scope.record_bind_group(&bound)?;
                state.bind_groups.insert(index, bound);
            } else {
                state.bind_groups.remove(&index);
            }
            Ok(())
        })
    }

    /// Sets or clears a vertex buffer.
    pub fn set_vertex_buffer(
        &self,
        slot: u32,
        buffer: Option<Arc<Buffer>>,
        offset: u64,
        size: u64,
        limits: Limits,
    ) -> Option<String> {
        self.record_draw_command(|state, _| {
            validate_vertex_buffer_slot(slot, limits)?;
            if let Some(buffer) = buffer {
                let size = validate_set_vertex_buffer(&buffer, offset, size)?;
                self.inner
                    .encoder
                    .record_referenced_buffer(Arc::clone(&buffer));
                state.usage_scope.record_uses(
                    [BufferScopeUse {
                        buffer: Arc::clone(&buffer),
                        offset,
                        size,
                        access: ResourceAccess::Read,
                    }],
                    [],
                )?;
                state.vertex_buffers.insert(
                    slot,
                    BoundVertexBuffer {
                        buffer,
                        offset,
                        size,
                    },
                );
            } else {
                validate_clear_vertex_buffer(offset, size)?;
                state.vertex_buffers.remove(&slot);
            }
            Ok(())
        })
    }

    /// Sets the index buffer.
    pub fn set_index_buffer(
        &self,
        buffer: Arc<Buffer>,
        format: Option<IndexFormat>,
        offset: u64,
        size: u64,
    ) -> Option<String> {
        self.record_draw_command(|state, _| {
            let format =
                format.ok_or_else(|| "subpass render pass index format is invalid".to_owned())?;
            let size = validate_set_index_buffer(&buffer, format, offset, size)?;
            self.inner
                .encoder
                .record_referenced_buffer(Arc::clone(&buffer));
            state.usage_scope.record_uses(
                [BufferScopeUse {
                    buffer: Arc::clone(&buffer),
                    offset,
                    size,
                    access: ResourceAccess::Read,
                }],
                [],
            )?;
            state.index_buffer = Some(BoundIndexBuffer {
                buffer,
                format,
                offset,
                size,
            });
            Ok(())
        })
    }

    /// Records a non-indexed draw.
    pub fn draw(
        &self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
        limits: Limits,
    ) -> Option<String> {
        self.record_subpass_draw(
            RenderDrawKind::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
            RenderDrawExecution::Direct {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
            limits,
        )
    }

    /// Records an indexed draw.
    pub fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
        limits: Limits,
    ) -> Option<String> {
        self.record_subpass_draw(
            RenderDrawKind::IndexedDirect {
                index_count,
                instance_count,
                first_index,
                first_instance,
            },
            RenderDrawExecution::Indexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            },
            limits,
        )
    }

    /// Sets viewport on this subpass render pass.
    pub fn set_viewport(
        &self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) -> Option<String> {
        self.record_draw_command(|state, _| {
            validate_viewport(x, y, width, height, min_depth, max_depth)?;
            validate_viewport_bounds(x, y, width, height, self.inner.encoder.inner.limits)?;
            state.viewport = Some(Viewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            });
            Ok(())
        })
    }

    /// Sets scissor rect on this subpass render pass.
    pub fn set_scissor_rect(&self, x: u32, y: u32, width: u32, height: u32) -> Option<String> {
        self.record_draw_command(|state, _| {
            x.checked_add(width).ok_or_else(|| {
                "subpass render pass scissor rectangle width overflows".to_owned()
            })?;
            y.checked_add(height).ok_or_else(|| {
                "subpass render pass scissor rectangle height overflows".to_owned()
            })?;
            validate_scissor_rect(Some(self.inner.extent), x, y, width, height)?;
            state.scissor_rect = Some(ScissorRect {
                x,
                y,
                width,
                height,
            });
            Ok(())
        })
    }

    fn finish_pass(&self, from_drop: bool) -> Option<String> {
        let mut ended = self.inner.ended.lock();
        if *ended {
            return None;
        }
        *ended = true;
        // Release attachments, encoding-time bindings and the scope even if HAL end fails.
        // Draws move into the parent command; a retained ended handle owns no
        // scope history or index buckets.
        let draw_state = std::mem::take(&mut *self.inner.draw_state.lock());
        let color_attachments = std::mem::take(&mut *self.inner.color_attachments.lock());
        let depth_stencil_attachment = self.inner.depth_stencil_attachment.lock().take();
        if let Some(pass) = self.inner.hal.lock().take() {
            if let Err(error) = pass.end() {
                let message = error.to_string();
                self.inner.encoder.record_first_error(message.clone());
                self.inner.encoder.end_pass(self.inner.token);
                return (!from_drop).then_some(message);
            }
        }
        if !self.is_error() {
            self.inner
                .encoder
                .record_subpass_render_pass(SubpassRenderPassCommand {
                    layout: Arc::clone(&self.inner.layout),
                    extent: self.inner.extent,
                    color_attachments,
                    depth_stencil_attachment,
                    draws: draw_state.draws,
                });
        }
        self.inner.encoder.end_pass(self.inner.token);
        None
    }

    fn record_subpass_draw(
        &self,
        kind: RenderDrawKind,
        draw: RenderDrawExecution,
        limits: Limits,
    ) -> Option<String> {
        self.record_draw_command(|state, active_subpass| {
            let pipeline =
                Arc::clone(state.render_pipeline.as_ref().ok_or_else(|| {
                    "subpass render pass draw requires a render pipeline".to_owned()
                })?);
            validate_subpass_pipeline_compatible(&self.inner.layout, active_subpass, &pipeline)?;
            validate_subpass_draw_state(&pipeline, state, kind, limits)?;
            state.draws.push(SubpassDrawExecution {
                subpass_index: active_subpass,
                pipeline,
                bind_groups: state.bind_groups.clone(),
                vertex_buffers: state.vertex_buffers.clone(),
                index_buffer: state.index_buffer.clone(),
                viewport: state.viewport,
                scissor_rect: state.scissor_rect,
                draw,
            });
            Ok(())
        })
    }

    fn record_draw_command<F>(&self, command: F) -> Option<String>
    where
        F: FnOnce(&mut SubpassDrawState, u32) -> Result<(), String>,
    {
        if *self.inner.ended.lock() {
            let message = "subpass render pass has already ended".to_owned();
            self.inner.encoder.record_first_error(message.clone());
            return Some(message);
        }
        if self.inner.encoder.is_finished() {
            let message =
                "subpass render pass cannot be used after parent encoder finish".to_owned();
            self.inner.encoder.record_first_error(message.clone());
            return Some(message);
        }
        if !self.inner.encoder.is_open_pass(self.inner.token) {
            let message = "subpass render pass is not the active pass".to_owned();
            self.inner.encoder.record_first_error(message.clone());
            return Some(message);
        }
        if self.is_error() {
            return None;
        }
        let active_subpass = self.active_subpass();
        let mut state = self.inner.draw_state.lock();
        if let Err(message) = command(&mut state, active_subpass) {
            self.inner.encoder.record_first_error(message);
        }
        None
    }
}

#[cfg(feature = "tiled")]
impl Drop for SubpassRenderPassInner {
    fn drop(&mut self) {
        if !*self.ended.lock() {
            let pass = SubpassRenderPass {
                inner: Arc::new(Self {
                    encoder: self.encoder.clone(),
                    token: self.token,
                    layout: Arc::clone(&self.layout),
                    extent: self.extent,
                    color_attachments: Mutex::new(std::mem::take(self.color_attachments.get_mut())),
                    depth_stencil_attachment: Mutex::new(
                        self.depth_stencil_attachment.get_mut().take(),
                    ),
                    color_attachment_count: self.color_attachment_count,
                    has_depth_stencil_attachment: self.has_depth_stencil_attachment,
                    hal: Mutex::new(self.hal.lock().take()),
                    active_subpass: Mutex::new(*self.active_subpass.lock()),
                    draw_state: Mutex::new(std::mem::take(&mut *self.draw_state.lock())),
                    ended: Mutex::new(false),
                    is_error: self.is_error,
                }),
            };
            let _ = pass.finish_pass(true);
        }
    }
}

#[cfg(feature = "tiled")]
fn validate_subpass_draw_state(
    pipeline: &RenderPipeline,
    state: &SubpassDrawState,
    kind: RenderDrawKind,
    limits: Limits,
) -> Result<(), String> {
    validate_subpass_bind_group_and_vertex_limits(state, limits)?;
    validate_pipeline_bind_groups(pipeline.bind_group_layouts(), &state.bind_groups, limits)?;
    validate_required_buffer_sizes(pipeline.required_buffer_sizes(), &state.bind_groups)?;
    for (slot, layout) in pipeline.vertex_buffer_layouts().iter().enumerate() {
        if !layout.used {
            continue;
        }
        let slot = u32::try_from(slot)
            .map_err(|_| "render pipeline vertex buffer slot is too large".to_owned())?;
        if !state.vertex_buffers.contains_key(&slot) {
            return Err(
                "subpass render pass draw requires all declared vertex buffers to be set"
                    .to_owned(),
            );
        }
    }
    if kind.is_indexed() && state.index_buffer.is_none() {
        return Err("subpass render pass indexed draw requires an index buffer".to_owned());
    }
    validate_render_draw_ranges(
        pipeline,
        DrawBufferBindings {
            vertex_buffers: &state.vertex_buffers,
            index_buffer: state.index_buffer.as_ref(),
        },
        kind,
    )
}

#[cfg(feature = "tiled")]
fn validate_subpass_bind_group_and_vertex_limits(
    state: &SubpassDrawState,
    limits: Limits,
) -> Result<(), String> {
    let bind_group_count = state
        .bind_groups
        .keys()
        .next_back()
        .copied()
        .map_or(0, |index| index + 1);
    let vertex_buffer_count = state
        .vertex_buffers
        .keys()
        .next_back()
        .copied()
        .map_or(0, |slot| slot + 1);
    validate_bind_groups_plus_vertex_buffers_count(
        bind_group_count,
        vertex_buffer_count,
        limits,
        "subpass render pass draw",
    )
}

/// Validates subpass pipeline compatibility.
#[cfg(feature = "tiled")]
pub(crate) fn validate_subpass_pipeline_compatible(
    pass_layout: &Arc<SubpassPassLayout>,
    subpass_index: u32,
    pipeline: &RenderPipeline,
) -> Result<(), String> {
    if pipeline.is_error() {
        return Err("subpass render pass requires a valid render pipeline".to_owned());
    }
    let Some(compatibility) = pipeline.subpass_compatibility() else {
        return Err("subpass render pass requires a subpass render pipeline".to_owned());
    };
    if compatibility.subpass_index != subpass_index
        || !compatibility.pass_layout.is_compatible_with(pass_layout)
    {
        return Err("subpass render pipeline is not compatible with the active subpass".to_owned());
    }
    Ok(())
}

/// Validates a subpass pass layout descriptor.
pub(crate) fn validate_subpass_pass_layout_descriptor(
    device: &Device,
    descriptor: &SubpassPassLayoutDescriptor,
) -> Option<String> {
    if let Some(error) = &descriptor.error {
        return Some(error.clone());
    }
    let caps = tiled_capabilities_for_device(device);
    validate_subpass_pass_layout_descriptor_with_caps(descriptor, caps).or_else(|| {
        validate_subpass_pass_layout_color_bytes(
            &descriptor.color_attachments,
            device.limits().max_color_attachment_bytes_per_sample,
        )
    })
}

fn validate_subpass_pass_layout_color_bytes(
    color_attachments: &[AttachmentLayout],
    limit: u32,
) -> Option<String> {
    let formats = color_attachments.iter().map(|attachment| attachment.format);
    match crate::render_pipeline::color_attachment_bytes_per_sample(formats) {
        None => Some("subpass pass layout color attachment byte count overflows".to_owned()),
        Some(bytes) if bytes > limit => Some(
            "subpass pass layout color attachment bytes per sample exceed the device limit"
                .to_owned(),
        ),
        Some(_) => None,
    }
}

/// Returns the tiled capabilities used for validation on this device.
pub(crate) fn tiled_capabilities_for_device(device: &Device) -> TiledCapabilities {
    tiled_capabilities_for_backend(
        device.hal().backend(),
        device.limits().max_color_attachments,
    )
}

fn validate_subpass_pass_layout_descriptor_with_caps(
    descriptor: &SubpassPassLayoutDescriptor,
    caps: TiledCapabilities,
) -> Option<String> {
    let enforce_caps = caps.max_subpasses != 0
        || caps.max_subpass_color_attachments != 0
        || caps.max_input_attachments != 0;
    if descriptor.subpasses.is_empty() {
        return Some("subpass pass layout requires at least one subpass".to_owned());
    }
    // Noop advertises zero tiled capabilities but still accepts subpass objects
    // so validation and lifecycle tests remain GPU-independent.
    if enforce_caps && descriptor.subpasses.len() > caps.max_subpasses as usize {
        return Some("subpass count exceeds tiled capabilities".to_owned());
    }
    if caps.uniform_sample_count {
        let mut sample_counts = descriptor.attachment_sample_counts();
        if let Some(first) = sample_counts.next() {
            if sample_counts.any(|count| count != first) {
                return Some(
                    "subpass pass layout attachments must share one sample count on this backend"
                        .to_owned(),
                );
            }
        }
    }
    for (subpass_index, subpass) in descriptor.subpasses.iter().enumerate() {
        if enforce_caps
            && subpass.color_attachment_indices.len() > caps.max_subpass_color_attachments as usize
        {
            return Some("subpass color attachment count exceeds tiled capabilities".to_owned());
        }
        if enforce_caps && subpass.input_attachments.len() > caps.max_input_attachments as usize {
            return Some("subpass input attachment count exceeds tiled capabilities".to_owned());
        }
        for &color_index in &subpass.color_attachment_indices {
            if color_index as usize >= descriptor.color_attachments.len() {
                return Some("subpass color attachment index is out of range".to_owned());
            }
        }
        // C-3 — every attachment written by a subpass (its color attachments plus
        // the depth-stencil, when used) must share a single sample count.
        let mut written_sample_counts = subpass
            .color_attachment_indices
            .iter()
            .filter_map(|&color_index| descriptor.color_attachments.get(color_index as usize))
            .map(|attachment| attachment.sample_count)
            .chain(
                subpass
                    .uses_depth_stencil
                    .then_some(descriptor.depth_stencil_attachment.as_ref())
                    .flatten()
                    .map(|attachment| attachment.sample_count),
            );
        if let Some(first) = written_sample_counts.next() {
            if written_sample_counts.any(|count| count != first) {
                return Some("subpass attachments must share a single sample count".to_owned());
            }
        }
        for input in &subpass.input_attachments {
            if input.source_subpass >= subpass_index as u32 {
                return Some(
                    "subpass input sourceSubpass must refer to a prior subpass".to_owned(),
                );
            }
            let producer = &descriptor.subpasses[input.source_subpass as usize];
            let writes_source = if input.source_attachment == DEPTH_STENCIL_ATTACHMENT_INDEX {
                if descriptor.depth_stencil_attachment.is_none() {
                    return Some(
                        "subpass input depth source requires a depth-stencil attachment".to_owned(),
                    );
                }
                producer.uses_depth_stencil
            } else {
                if input.source_attachment as usize >= descriptor.color_attachments.len() {
                    return Some("subpass input sourceAttachment is out of range".to_owned());
                }
                producer
                    .color_attachment_indices
                    .contains(&input.source_attachment)
            };
            if !writes_source {
                return Some(
                    "subpass input sourceSubpass must write the sourceAttachment".to_owned(),
                );
            }
        }
    }
    for dependency in &descriptor.dependencies {
        if dependency.src_subpass as usize >= descriptor.subpasses.len()
            || dependency.dst_subpass as usize >= descriptor.subpasses.len()
        {
            return Some("subpass dependency index is out of range".to_owned());
        }
    }
    None
}

/// Validates a subpass render pass descriptor.
#[cfg(feature = "tiled")]
pub(crate) fn validate_subpass_render_pass_descriptor(
    descriptor: &SubpassRenderPassDescriptor,
    features: &crate::device::FeatureSet,
) -> Option<String> {
    if let Some(error) = &descriptor.error {
        return Some(error.clone());
    }
    if descriptor.pass_layout.is_error() {
        return Some("subpass render pass layout must not be an error layout".to_owned());
    }
    let layout = descriptor.pass_layout.descriptor();
    if descriptor.extent.width == 0
        || descriptor.extent.height == 0
        || descriptor.extent.depth_or_array_layers != 1
    {
        return Some("subpass render pass extent must be non-zero 2D".to_owned());
    }
    if descriptor.color_attachments.len() != layout.color_attachments.len() {
        return Some("subpass render pass color attachment count must match layout".to_owned());
    }
    if descriptor.depth_stencil_attachment.is_some() != layout.depth_stencil_attachment.is_some() {
        return Some("subpass render pass depth-stencil attachment must match layout".to_owned());
    }
    for subpass in &layout.subpasses {
        for &index in &subpass.color_attachment_indices {
            if descriptor.color_attachments.get(index as usize).is_none() {
                return Some("subpass render pass missing used color attachment".to_owned());
            }
        }
    }
    for (index, attachment) in descriptor.color_attachments.iter().enumerate() {
        if let Err(message) = validate_subpass_color_attachment(
            attachment,
            layout.color_attachments.get(index),
            descriptor.extent,
            features,
        ) {
            return Some(message);
        }
    }
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        if let Err(message) = validate_subpass_depth_stencil_attachment(
            attachment,
            layout.depth_stencil_attachment.as_ref(),
            descriptor.extent,
            features,
        ) {
            return Some(message);
        }
    }
    None
}

/// Resolves retained attachment resources for a subpass render pass.
#[cfg(feature = "tiled")]
pub(crate) fn resolve_subpass_render_pass_resources(
    device: &Device,
    descriptor: &SubpassRenderPassDescriptor,
) -> Result<(), String> {
    if !tiled_features_supported(device.hal().backend())
        && !matches!(device.hal().backend(), yawgpu_hal::HalBackend::Noop)
    {
        return Err("subpass render pass backend is unsupported".to_owned());
    }
    for attachment in &descriptor.color_attachments {
        validate_subpass_resource(&attachment.resource)?;
    }
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        validate_subpass_resource(&attachment.resource)?;
    }
    Ok(())
}

#[cfg(feature = "tiled")]
fn validate_subpass_color_attachment(
    attachment: &SubpassColorAttachmentBinding,
    layout: Option<&AttachmentLayout>,
    extent: Extent3d,
    features: &crate::device::FeatureSet,
) -> Result<(), String> {
    let Some(layout) = layout else {
        return Err("subpass render pass color attachment count must match layout".to_owned());
    };
    let SubpassAttachmentResource::Persistent {
        view,
        resolve_target,
    } = &attachment.resource;
    let Some(format_caps) = view.format().caps(features) else {
        return Err("subpass render pass color attachment format must be supported".to_owned());
    };
    if !view.usage().contains(TextureUsage::RENDER_ATTACHMENT) {
        return Err(
            "subpass render pass color attachment requires RenderAttachment usage".to_owned(),
        );
    }
    if !format_caps.aspects.color || !format_caps.renderable {
        return Err(
            "subpass render pass color attachment format must be color-renderable".to_owned(),
        );
    }
    if view.format() != layout.format || view.texture().sample_count() != layout.sample_count {
        return Err("subpass render pass color attachment must match layout".to_owned());
    }
    validate_subpass_attachment_view(view, extent, "subpass render pass color attachment")?;
    if attachment.load_op == LoadOp::Undefined {
        return Err("subpass render pass color attachment loadOp must be set".to_owned());
    }
    if attachment.store_op == StoreOp::Undefined {
        return Err("subpass render pass color attachment storeOp must be set".to_owned());
    }
    validate_transient_attachment_ops(
        view,
        InitAspect::Color,
        attachment.load_op,
        attachment.store_op,
        "subpass render pass",
    )?;
    if attachment.load_op == LoadOp::Clear
        && ![
            attachment.clear_value.r,
            attachment.clear_value.g,
            attachment.clear_value.b,
            attachment.clear_value.a,
        ]
        .into_iter()
        .all(f64::is_finite)
    {
        return Err("subpass render pass color clearValue components must be finite".to_owned());
    }
    if let Some(resolve_target) = resolve_target {
        validate_resolve_target(view, resolve_target)
            .map_err(|message| message.replace("render pass", "subpass render pass"))?;
    }
    Ok(())
}

#[cfg(feature = "tiled")]
fn validate_subpass_depth_stencil_attachment(
    attachment: &SubpassDepthStencilAttachmentBinding,
    layout: Option<&AttachmentLayout>,
    extent: Extent3d,
    features: &crate::device::FeatureSet,
) -> Result<(), String> {
    let Some(layout) = layout else {
        return Err("subpass render pass depth-stencil attachment must match layout".to_owned());
    };
    let SubpassAttachmentResource::Persistent { view, .. } = &attachment.resource;
    let Some(format_caps) = view.format().caps(features) else {
        return Err(
            "subpass render pass depth-stencil attachment format must be supported".to_owned(),
        );
    };
    if !view.usage().contains(TextureUsage::RENDER_ATTACHMENT) {
        return Err(
            "subpass render pass depth-stencil attachment requires RenderAttachment usage"
                .to_owned(),
        );
    }
    validate_depth_stencil_attachment_aspects(
        view,
        "subpass render pass depth-stencil attachment",
    )?;
    if !format_caps.aspects.depth && !format_caps.aspects.stencil {
        return Err(
            "subpass render pass depth-stencil attachment format must have depth or stencil aspect"
                .to_owned(),
        );
    }
    if view.format() != layout.format || view.texture().sample_count() != layout.sample_count {
        return Err("subpass render pass depth-stencil attachment must match layout".to_owned());
    }
    validate_subpass_attachment_view(view, extent, "subpass render pass depth-stencil attachment")?;
    if format_caps.aspects.depth {
        if attachment.depth_load_op == LoadOp::Undefined {
            return Err("subpass render pass depth loadOp must be set".to_owned());
        }
        if attachment.depth_store_op == StoreOp::Undefined {
            return Err("subpass render pass depth storeOp must be set".to_owned());
        }
        validate_transient_attachment_ops(
            view,
            InitAspect::Depth,
            attachment.depth_load_op,
            attachment.depth_store_op,
            "subpass render pass",
        )?;
        if attachment.depth_load_op == LoadOp::Clear
            && (!attachment.depth_clear_value.is_finite()
                || !(0.0..=1.0).contains(&attachment.depth_clear_value))
        {
            return Err(
                "subpass render pass depth clear value must be finite and in [0, 1]".to_owned(),
            );
        }
    } else if attachment.depth_load_op != LoadOp::Undefined
        || attachment.depth_store_op != StoreOp::Undefined
    {
        return Err(
            "subpass render pass non-depth attachment must not set depth load/store ops".to_owned(),
        );
    }
    if format_caps.aspects.stencil {
        if attachment.stencil_load_op == LoadOp::Undefined {
            return Err("subpass render pass stencil loadOp must be set".to_owned());
        }
        if attachment.stencil_store_op == StoreOp::Undefined {
            return Err("subpass render pass stencil storeOp must be set".to_owned());
        }
        validate_transient_attachment_ops(
            view,
            InitAspect::Stencil,
            attachment.stencil_load_op,
            attachment.stencil_store_op,
            "subpass render pass",
        )?;
    } else if attachment.stencil_load_op != LoadOp::Undefined
        || attachment.stencil_store_op != StoreOp::Undefined
    {
        return Err(
            "subpass render pass non-stencil attachment must not set stencil load/store ops"
                .to_owned(),
        );
    }
    Ok(())
}

#[cfg(feature = "tiled")]
fn validate_subpass_attachment_view(
    view: &TextureView,
    extent: Extent3d,
    label: &str,
) -> Result<(), String> {
    if view.is_error() {
        return Err(format!("{label} view must not be an error view"));
    }
    validate_attachment_view_swizzle(view, label)?;
    if view.dimension() != TextureViewDimension::D2 {
        return Err(format!("{label} view dimension must be 2D"));
    }
    if view.texture().dimension() != TextureDimension::D2 {
        return Err(format!("{label} texture dimension must be 2D"));
    }
    if view.array_layer_count() != 1 {
        return Err(format!("{label} view arrayLayerCount must be one"));
    }
    if view.mip_level_count() != 1 {
        return Err(format!("{label} view mipLevelCount must be one"));
    }
    let view_extent = view.render_extent();
    if view_extent.width != extent.width || view_extent.height != extent.height {
        return Err("subpass render pass attachments must match extent".to_owned());
    }
    Ok(())
}

#[cfg(feature = "tiled")]
fn validate_subpass_resource(resource: &SubpassAttachmentResource) -> Result<(), String> {
    let SubpassAttachmentResource::Persistent {
        view,
        resolve_target,
    } = resource;
    if view.is_error() {
        return Err("subpass render pass cannot use an error texture view".to_owned());
    }
    if let Some(resolve_target) = resolve_target {
        if resolve_target.is_error() {
            return Err("subpass render pass cannot use an error resolve target".to_owned());
        }
    }
    Ok(())
}

impl Device {
    /// Creates a subpass pass layout.
    #[must_use]
    pub fn create_subpass_pass_layout(
        &self,
        descriptor: SubpassPassLayoutDescriptor,
    ) -> SubpassPassLayout {
        if self.is_lost() {
            return SubpassPassLayout::new(descriptor, true);
        }
        let error = validate_subpass_pass_layout_descriptor(self, &descriptor);
        let is_error = error.is_some();
        if let Some(message) = error {
            self.dispatch_error(ErrorKind::Validation, message);
        }
        SubpassPassLayout::new(descriptor, is_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{
        noop_adapter, noop_device, noop_device_with_limits, noop_render_pass_descriptor,
        render_pipeline_descriptor, render_shader_module, rgba8_unorm, texture_descriptor_4x4,
    };
    use crate::*;

    fn attachment_layout() -> AttachmentLayout {
        AttachmentLayout {
            format: rgba8_unorm(),
            sample_count: 1,
        }
    }

    fn depth_attachment_layout() -> AttachmentLayout {
        AttachmentLayout {
            format: TextureFormat::from_raw(TextureFormat::DEPTH24_PLUS),
            sample_count: 1,
        }
    }

    fn caps() -> TiledCapabilities {
        TiledCapabilities {
            max_subpasses: 4,
            max_subpass_color_attachments: 4,
            max_input_attachments: 4,
            estimated_tile_memory_bytes: 256 * 1024,
            uniform_sample_count: false,
        }
    }

    fn zero_caps() -> TiledCapabilities {
        TiledCapabilities {
            max_subpasses: 0,
            max_subpass_color_attachments: 0,
            max_input_attachments: 0,
            estimated_tile_memory_bytes: 0,
            uniform_sample_count: false,
        }
    }

    fn valid_two_subpass_deferred_layout() -> SubpassPassLayoutDescriptor {
        SubpassPassLayoutDescriptor {
            color_attachments: vec![attachment_layout(), attachment_layout()],
            depth_stencil_attachment: None,
            subpasses: vec![
                SubpassLayoutDesc {
                    color_attachment_indices: vec![0],
                    uses_depth_stencil: false,
                    input_attachments: Vec::new(),
                },
                SubpassLayoutDesc {
                    color_attachment_indices: vec![1],
                    uses_depth_stencil: false,
                    input_attachments: vec![SubpassInputAttachment {
                        group: 0,
                        binding: 0,
                        source_subpass: 0,
                        source_attachment: 0,
                    }],
                },
            ],
            dependencies: vec![SubpassDependency {
                src_subpass: 0,
                dst_subpass: 1,
                dependency_type: SubpassDependencyType::ColorToInput,
                by_region: true,
            }],
            error: None,
        }
    }

    fn two_subpass_layout_with_depth_and_spare_color() -> SubpassPassLayoutDescriptor {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.color_attachments.push(attachment_layout());
        descriptor.depth_stencil_attachment = Some(depth_attachment_layout());
        descriptor.subpasses[0].uses_depth_stencil = true;
        descriptor
    }

    fn render_attachment_view(device: &Device) -> Arc<TextureView> {
        attachment_view(device, rgba8_unorm(), TextureUsage::RENDER_ATTACHMENT, None)
    }

    fn attachment_view(
        device: &Device,
        format: TextureFormat,
        usage: TextureUsage,
        swizzle: Option<TextureComponentSwizzle>,
    ) -> Arc<TextureView> {
        let texture = device.create_texture(TextureDescriptor {
            format,
            usage,
            ..texture_descriptor_4x4()
        });
        let (view, error) = texture.create_view(TextureViewDescriptor {
            format: None,
            dimension: None,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
            aspect: None,
            usage: None,
            swizzle,
        });
        assert_eq!(error, None);
        Arc::new(view)
    }

    fn persistent_color(device: &Device, format: TextureFormat) -> SubpassColorAttachmentBinding {
        SubpassColorAttachmentBinding {
            resource: SubpassAttachmentResource::Persistent {
                view: attachment_view(device, format, TextureUsage::RENDER_ATTACHMENT, None),
                resolve_target: None,
            },
            load_op: LoadOp::Clear,
            store_op: StoreOp::Store,
            clear_value: Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            },
        }
    }

    fn subpass_descriptor(
        layout: Arc<SubpassPassLayout>,
        device: &Device,
    ) -> SubpassRenderPassDescriptor {
        SubpassRenderPassDescriptor {
            pass_layout: layout,
            extent: Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            color_attachments: vec![
                persistent_color(device, rgba8_unorm()),
                persistent_color(device, rgba8_unorm()),
            ],
            depth_stencil_attachment: None,
            error: None,
        }
    }

    fn subpass_pipeline(
        device: &Device,
        layout: Arc<SubpassPassLayout>,
        subpass_index: u32,
    ) -> Arc<RenderPipeline> {
        Arc::new(
            device.create_subpass_render_pipeline(SubpassRenderPipelineDescriptor {
                base: render_pipeline_descriptor(render_shader_module(device)),
                pass_layout: layout,
                subpass_index,
                error: None,
            }),
        )
    }

    fn assert_color_attachment_parity(
        device: &Device,
        view: &Arc<TextureView>,
        load_op: LoadOp,
        store_op: StoreOp,
        expected_error: Option<&str>,
    ) {
        let mut regular = noop_render_pass_descriptor(view.clone(), None);
        let color = regular.color_attachments[0].as_mut().unwrap();
        color.load_op = load_op;
        color.store_op = store_op;
        let binding = SubpassColorAttachmentBinding {
            resource: SubpassAttachmentResource::Persistent {
                view: view.clone(),
                resolve_target: None,
            },
            load_op,
            store_op,
            clear_value: color.clear_value,
        };
        assert_eq!(
            validate_render_pass_descriptor(&regular, &device.features(), device.limits()).err(),
            expected_error.map(|message| format!("render pass {message}"))
        );
        assert_eq!(
            validate_subpass_color_attachment(
                &binding,
                Some(&attachment_layout()),
                view.render_extent(),
                &device.features(),
            )
            .err(),
            expected_error.map(|message| format!("subpass render pass {message}"))
        );
    }

    fn assert_depth_stencil_attachment_parity(
        device: &Device,
        view: &Arc<TextureView>,
        (depth_load_op, depth_store_op): (LoadOp, StoreOp),
        (stencil_load_op, stencil_store_op): (LoadOp, StoreOp),
        expected_error: Option<&str>,
    ) {
        let regular = RenderPassDescriptor {
            max_color_attachments: device.limits().max_color_attachments,
            color_attachments: Vec::new(),
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: view.clone(),
                depth_load_op,
                depth_store_op,
                depth_clear_value: 0.5,
                depth_read_only: false,
                stencil_load_op,
                stencil_store_op,
                stencil_clear_value: 0,
                stencil_read_only: false,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            max_draw_count: 50_000_000,
        };
        let binding = SubpassDepthStencilAttachmentBinding {
            resource: SubpassAttachmentResource::Persistent {
                view: view.clone(),
                resolve_target: None,
            },
            depth_load_op,
            depth_store_op,
            depth_clear_value: 0.5,
            stencil_load_op,
            stencil_store_op,
            stencil_clear_value: 0,
        };
        let layout = AttachmentLayout {
            format: view.format(),
            sample_count: 1,
        };
        assert_eq!(
            validate_render_pass_descriptor(&regular, &device.features(), device.limits()).err(),
            expected_error.map(|message| format!("render pass {message}"))
        );
        assert_eq!(
            validate_subpass_depth_stencil_attachment(
                &binding,
                Some(&layout),
                view.render_extent(),
                &device.features(),
            )
            .err(),
            expected_error.map(|message| format!("subpass render pass {message}"))
        );
    }

    #[test]
    fn transient_color_attachment_ops_match_regular_pass() {
        let device = noop_device();
        let view = attachment_view(
            &device,
            rgba8_unorm(),
            TextureUsage::RENDER_ATTACHMENT | TextureUsage::TRANSIENT_ATTACHMENT,
            None,
        );
        assert_color_attachment_parity(&device, &view, LoadOp::Clear, StoreOp::Discard, None);
        assert_color_attachment_parity(
            &device,
            &view,
            LoadOp::Load,
            StoreOp::Discard,
            Some("transient color attachment loadOp must be clear"),
        );
        assert_color_attachment_parity(
            &device,
            &view,
            LoadOp::Clear,
            StoreOp::Store,
            Some("transient color attachment storeOp must be discard"),
        );
    }

    #[test]
    fn transient_depth_stencil_attachment_ops_match_regular_pass() {
        let device = noop_device();
        let valid = (LoadOp::Clear, StoreOp::Discard);
        let absent = (LoadOp::Undefined, StoreOp::Undefined);
        let load = (LoadOp::Load, StoreOp::Discard);
        let store = (LoadOp::Clear, StoreOp::Store);
        for (format, depth, stencil) in [
            (TextureFormat::DEPTH24_PLUS_STENCIL8, valid, valid),
            (TextureFormat::DEPTH24_PLUS, valid, absent),
            (TextureFormat::STENCIL8, absent, valid),
        ] {
            let view = attachment_view(
                &device,
                TextureFormat::from_raw(format),
                TextureUsage::RENDER_ATTACHMENT | TextureUsage::TRANSIENT_ATTACHMENT,
                None,
            );
            assert_depth_stencil_attachment_parity(&device, &view, depth, stencil, None);
            if depth != absent {
                for (ops, error) in [
                    (load, "transient depth attachment depthLoadOp must be clear"),
                    (
                        store,
                        "transient depth attachment depthStoreOp must be discard",
                    ),
                ] {
                    assert_depth_stencil_attachment_parity(
                        &device,
                        &view,
                        ops,
                        stencil,
                        Some(error),
                    );
                }
            }
            if stencil != absent {
                for (ops, error) in [
                    (
                        load,
                        "transient stencil attachment stencilLoadOp must be clear",
                    ),
                    (
                        store,
                        "transient stencil attachment stencilStoreOp must be discard",
                    ),
                ] {
                    assert_depth_stencil_attachment_parity(&device, &view, depth, ops, Some(error));
                }
            }
        }
    }

    #[test]
    fn attachment_view_swizzles_match_regular_pass() {
        let device = noop_adapter()
            .create_device(None, &[Feature::TextureComponentSwizzle], "", "")
            .unwrap();
        let identity = TextureComponentSwizzle::default();
        let swizzled = TextureComponentSwizzle {
            r: ComponentSwizzle::G,
            ..identity
        };
        for (swizzle, color_error, depth_error) in [
            (identity, None, None),
            (
                swizzled,
                Some("color attachment must not use a component-swizzled texture view"),
                Some("depth-stencil attachment must not use a component-swizzled texture view"),
            ),
        ] {
            let color = attachment_view(
                &device,
                rgba8_unorm(),
                TextureUsage::RENDER_ATTACHMENT,
                Some(swizzle),
            );
            assert_color_attachment_parity(
                &device,
                &color,
                LoadOp::Clear,
                StoreOp::Store,
                color_error,
            );
            let depth_stencil = attachment_view(
                &device,
                TextureFormat::from_raw(TextureFormat::DEPTH24_PLUS_STENCIL8),
                TextureUsage::RENDER_ATTACHMENT,
                Some(swizzle),
            );
            let ops = (LoadOp::Clear, StoreOp::Store);
            assert_depth_stencil_attachment_parity(&device, &depth_stencil, ops, ops, depth_error);
        }
    }

    #[test]
    fn subpass_pass_layout_rejects_empty_subpasses() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses.clear();

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass pass layout requires at least one subpass".to_owned())
        );
    }

    #[cfg(feature = "tiled")]
    #[test]
    fn subpass_pass_layout_rejects_mixed_sample_counts_within_subpass() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        // The first subpass now writes two attachments with differing sample
        // counts, which violates C-3.
        descriptor.color_attachments[1].sample_count = 4;
        descriptor.subpasses[0].color_attachment_indices = vec![0, 1];

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass attachments must share a single sample count".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_checks_all_defined_color_slots_with_uniform_sample_count_cap() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        for attachment in &mut descriptor.color_attachments {
            attachment.sample_count = 4;
        }
        descriptor.color_attachments.push(attachment_layout());
        descriptor.subpasses[0].color_attachment_indices = vec![0, 1];
        descriptor.subpasses[1].color_attachment_indices = vec![2];

        let uniform_caps = TiledCapabilities {
            uniform_sample_count: true,
            ..caps()
        };
        let expected_error =
            "subpass pass layout attachments must share one sample count on this backend";
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, uniform_caps).as_deref(),
            Some(expected_error),
        );
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            None,
        );

        descriptor.subpasses[1].color_attachment_indices.clear();
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, uniform_caps).as_deref(),
            Some(expected_error),
        );
        descriptor.color_attachments[2].format = TextureFormat::from_raw(TextureFormat::UNDEFINED);
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, uniform_caps),
            None,
        );
    }

    #[test]
    fn subpass_pass_layout_checks_depth_stencil_with_uniform_sample_count_cap() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        for attachment in &mut descriptor.color_attachments {
            attachment.sample_count = 4;
        }
        descriptor.depth_stencil_attachment = Some(AttachmentLayout {
            sample_count: 4,
            ..depth_attachment_layout()
        });
        let uniform_caps = TiledCapabilities {
            uniform_sample_count: true,
            ..caps()
        };
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, uniform_caps),
            None,
        );

        descriptor.depth_stencil_attachment = Some(depth_attachment_layout());
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, uniform_caps).as_deref(),
            Some("subpass pass layout attachments must share one sample count on this backend"),
        );
    }

    #[test]
    fn subpass_pass_layout_rejects_color_attachment_index_out_of_range() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses[0].color_attachment_indices = vec![2];

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass color attachment index is out of range".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_rejects_input_source_attachment_out_of_range() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses[1].input_attachments[0].source_attachment = 2;

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass input sourceAttachment is out of range".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_rejects_input_source_subpass_that_is_not_prior() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses[1].input_attachments[0].source_subpass = 1;

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass input sourceSubpass must refer to a prior subpass".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_requires_color_input_from_named_writer() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.color_attachments.push(attachment_layout());
        descriptor.subpasses.push(SubpassLayoutDesc {
            color_attachment_indices: vec![2],
            uses_depth_stencil: false,
            input_attachments: vec![SubpassInputAttachment {
                group: 0,
                binding: 0,
                source_subpass: 1,
                source_attachment: 1,
            }],
        });
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            None
        );
        descriptor.subpasses[2].input_attachments[0].source_subpass = 0;
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass input sourceSubpass must write the sourceAttachment".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_rejects_depth_input_without_depth_stencil_attachment() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses[1].input_attachments[0].source_attachment =
            DEPTH_STENCIL_ATTACHMENT_INDEX;

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass input depth source requires a depth-stencil attachment".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_requires_depth_input_from_named_writer() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.depth_stencil_attachment = Some(depth_attachment_layout());
        descriptor.subpasses[0].uses_depth_stencil = true;
        descriptor.subpasses[1].input_attachments[0].source_attachment =
            DEPTH_STENCIL_ATTACHMENT_INDEX;
        descriptor.dependencies[0].dependency_type = SubpassDependencyType::DepthToInput;

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            None
        );
        descriptor.subpasses[0].uses_depth_stencil = false;
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass input sourceSubpass must write the sourceAttachment".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_rejects_dependency_index_out_of_range() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.dependencies[0].dst_subpass = 2;

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(&descriptor, caps()),
            Some("subpass dependency index is out of range".to_owned())
        );
    }

    #[test]
    fn subpass_pass_layout_accepts_valid_two_subpass_deferred_layout() {
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(
                &valid_two_subpass_deferred_layout(),
                caps(),
            ),
            None
        );
    }

    #[test]
    fn subpass_pass_layout_enforces_color_bytes_across_subpasses() {
        let rgba8 = attachment_layout();
        let rgba16 = AttachmentLayout {
            format: TextureFormat::from_raw(TextureFormat::RGBA16_FLOAT),
            ..rgba8
        };
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.color_attachments = vec![rgba8, rgba16, rgba16, rgba16, rgba8];
        descriptor.subpasses[0].color_attachment_indices = vec![0, 1];
        descriptor.subpasses[1].color_attachment_indices = vec![2, 3, 4];

        let device = noop_device();
        assert_eq!(device.limits().max_color_attachment_bytes_per_sample, 32);
        assert_eq!(
            validate_subpass_pass_layout_descriptor(&device, &descriptor).as_deref(),
            Some("subpass pass layout color attachment bytes per sample exceed the device limit"),
        );

        let device = noop_device_with_limits(Limits {
            max_color_attachment_bytes_per_sample: 40,
            ..Limits::DEFAULT
        });
        assert_eq!(
            validate_subpass_pass_layout_descriptor(&device, &descriptor),
            None
        );
    }

    #[test]
    fn subpass_pass_layout_color_bytes_align_attachments_in_slot_order() {
        let mut attachments = [
            AttachmentLayout {
                format: TextureFormat::from_raw(TextureFormat::R8_UNORM),
                sample_count: 1,
            },
            AttachmentLayout {
                format: TextureFormat::from_raw(TextureFormat::RGBA16_FLOAT),
                sample_count: 1,
            },
        ];
        assert_eq!(
            validate_subpass_pass_layout_color_bytes(&attachments, 9).as_deref(),
            Some("subpass pass layout color attachment bytes per sample exceed the device limit"),
        );
        attachments.reverse();
        assert_eq!(
            validate_subpass_pass_layout_color_bytes(&attachments, 9),
            None
        );
    }

    #[test]
    fn subpass_pass_layout_accepts_empty_color_table() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.color_attachments.clear();
        descriptor.subpasses.truncate(1);
        descriptor.subpasses[0].color_attachment_indices.clear();
        descriptor.dependencies.clear();

        assert_eq!(validate_subpass_pass_layout_color_bytes(&[], 0), None);
        assert_eq!(
            validate_subpass_pass_layout_descriptor(&noop_device(), &descriptor),
            None,
        );
    }

    #[test]
    fn subpass_pass_layout_zero_caps_still_validate_well_formed_layout() {
        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(
                &valid_two_subpass_deferred_layout(),
                zero_caps(),
            ),
            None
        );

        let device = noop_device();
        assert_eq!(
            validate_subpass_pass_layout_descriptor(&device, &valid_two_subpass_deferred_layout()),
            None
        );
    }

    #[test]
    fn create_subpass_pass_layout_returns_error_layout_and_sinks_validation_message() {
        let device = noop_device();

        device.push_error_scope(crate::error::ErrorFilter::Validation);
        let valid = device.create_subpass_pass_layout(valid_two_subpass_deferred_layout());
        let scoped = device.pop_error_scope().expect("scope should exist");

        assert!(!valid.is_error());
        assert_eq!(scoped, None);

        let mut invalid = valid_two_subpass_deferred_layout();
        invalid.subpasses.clear();
        device.push_error_scope(crate::error::ErrorFilter::Validation);
        let error_layout = device.create_subpass_pass_layout(invalid);
        let error = device
            .pop_error_scope()
            .expect("scope should exist")
            .expect("invalid layout should be scoped");

        assert!(error_layout.is_error());
        assert_eq!(
            error.message,
            "subpass pass layout requires at least one subpass"
        );
    }

    #[test]
    fn subpass_pass_layout_is_compatible_with_same_object() {
        let device = noop_device();
        let layout = device.create_subpass_pass_layout(valid_two_subpass_deferred_layout());
        assert!(layout.is_compatible_with(&layout.clone()));
    }

    #[test]
    fn subpass_pass_layout_is_compatible_with_equal_content() {
        let device = noop_device();
        let descriptor = valid_two_subpass_deferred_layout();
        let first = device.create_subpass_pass_layout(descriptor.clone());
        let second = device.create_subpass_pass_layout(descriptor);
        assert!(!first.same(&second));
        assert!(first.is_compatible_with(&second));
    }

    fn assert_subpass_pass_layout_mismatch(change: impl FnOnce(&mut SubpassPassLayoutDescriptor)) {
        let device = noop_device();
        let mut descriptor = two_subpass_layout_with_depth_and_spare_color();
        let original = device.create_subpass_pass_layout(descriptor.clone());
        change(&mut descriptor);
        let changed = device.create_subpass_pass_layout(descriptor);
        assert!(!original.is_error());
        assert!(!changed.is_error());
        assert!(!original.is_compatible_with(&changed));
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_color_format() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.color_attachments[0].format =
                TextureFormat::from_raw(TextureFormat::RGBA8_UNORM_SRGB);
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_color_sample_count() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.color_attachments[1].sample_count = 4;
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_depth_format() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.depth_stencil_attachment.as_mut().unwrap().format =
                TextureFormat::from_raw(TextureFormat::DEPTH32_FLOAT);
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_depth_presence() {
        let device = noop_device();
        let mut descriptor = valid_two_subpass_deferred_layout();
        let without_depth = device.create_subpass_pass_layout(descriptor.clone());
        descriptor.depth_stencil_attachment = Some(depth_attachment_layout());
        let with_depth = device.create_subpass_pass_layout(descriptor);
        assert!(!without_depth.is_error());
        assert!(!with_depth.is_error());
        assert!(!without_depth.is_compatible_with(&with_depth));
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_color_attachment_index() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.subpasses[1].color_attachment_indices[0] = 2;
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_depth_usage() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.subpasses[1].uses_depth_stencil = true;
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_input_attachment() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.subpasses[1].input_attachments[0].binding = 1;
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_dependency() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.dependencies[0].by_region = false;
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_different_subpass_count() {
        assert_subpass_pass_layout_mismatch(|descriptor| {
            descriptor.subpasses.push(SubpassLayoutDesc {
                color_attachment_indices: vec![2],
                uses_depth_stencil: false,
                input_attachments: Vec::new(),
            });
        });
    }

    #[test]
    fn subpass_pass_layout_is_incompatible_with_distinct_error_layout() {
        let device = noop_device();
        let descriptor = valid_two_subpass_deferred_layout();
        let valid = device.create_subpass_pass_layout(descriptor.clone());
        let error = SubpassPassLayout::new(descriptor, true);
        assert!(!valid.is_compatible_with(&error));
        assert!(!error.is_compatible_with(&valid));
        assert!(error.is_compatible_with(&error));
    }

    #[test]
    fn subpass_pass_layout_rejects_capability_overflow_when_caps_are_enforced() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses.push(SubpassLayoutDesc {
            color_attachment_indices: Vec::new(),
            uses_depth_stencil: false,
            input_attachments: Vec::new(),
        });

        assert_eq!(
            validate_subpass_pass_layout_descriptor_with_caps(
                &descriptor,
                TiledCapabilities {
                    max_subpasses: 2,
                    max_subpass_color_attachments: 4,
                    max_input_attachments: 4,
                    estimated_tile_memory_bytes: 0,
                    uniform_sample_count: false,
                },
            ),
            Some("subpass count exceeds tiled capabilities".to_owned())
        );
    }

    #[test]
    fn compute_subpass_color_slots_maps_input_binding_to_source_attachment_one() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.subpasses[0].color_attachment_indices = vec![1];
        descriptor.subpasses[1].color_attachment_indices = vec![0];
        descriptor.subpasses[1].input_attachments[0].source_attachment = 1;

        assert_eq!(
            compute_subpass_color_slots(&descriptor, 1),
            vec![((0, 0), 1)]
        );
    }

    #[test]
    fn compute_subpass_color_slots_maps_input_binding_to_source_attachment_two() {
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.color_attachments.push(attachment_layout());
        descriptor.subpasses[0].color_attachment_indices = vec![2];
        descriptor.subpasses[1].input_attachments[0].source_attachment = 2;

        assert_eq!(
            compute_subpass_color_slots(&descriptor, 1),
            vec![((0, 0), 2)]
        );
    }

    #[test]
    fn compute_subpass_color_slots_returns_empty_for_out_of_range_subpass() {
        let descriptor = valid_two_subpass_deferred_layout();

        assert_eq!(compute_subpass_color_slots(&descriptor, 2), Vec::new());
    }

    /// Block 119 R2: subpass draws have their own validator, which must apply the
    /// same required-size check as a render pass draw.
    #[cfg(feature = "tiled")]
    #[test]
    fn subpass_draw_validates_required_buffer_size() {
        let device = noop_device();
        let layout =
            Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
        let group_layout = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: crate::shader::SHADER_STAGE_FRAGMENT,
                binding_array_size: 0,
                kind: Some(BindingLayoutKind::Buffer {
                    ty: BufferBindingType::ReadOnlyStorage,
                    has_dynamic_offset: false,
                    min_binding_size: 0,
                }),
            }],
            error: None,
        }));
        let pipeline_layout = Arc::new(device.create_pipeline_layout(PipelineLayoutDescriptor {
            bind_group_layouts: vec![group_layout.clone()],
            immediate_size: 0,
            error: None,
        }));
        let module = Arc::new(
            device.create_shader_module(ShaderModuleSource::Wgsl(
                "@group(0) @binding(0) var<storage> data: array<vec4u, 2>;
@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0.0); }
@fragment fn fs() -> @location(0) vec4f { _ = data[0]; return vec4f(1.0); }"
                    .to_owned(),
            )),
        );
        let mut base = render_pipeline_descriptor(module);
        base.layout = RenderPipelineLayout::Explicit(pipeline_layout);
        let pipeline = Arc::new(device.create_subpass_render_pipeline(
            SubpassRenderPipelineDescriptor {
                base,
                pass_layout: Arc::clone(&layout),
                subpass_index: 0,
                error: None,
            },
        ));
        assert!(!pipeline.is_error());

        let draw_error = |size| {
            let buffer = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::STORAGE,
                size,
                mapped_at_creation: false,
            }));
            let group = Arc::new(device.create_bind_group(
                group_layout.clone(),
                vec![BindGroupEntry {
                    binding: 0,
                    resource: BindGroupResource::Buffer {
                        buffer,
                        device: Arc::new(device.clone()),
                        offset: 0,
                        size: u64::MAX,
                    },
                }],
            ));
            let encoder = device.create_command_encoder();
            let (pass, error) = encoder.begin_subpass_render_pass(
                &device,
                subpass_descriptor(Arc::clone(&layout), &device),
            );
            assert_eq!(error, None);
            assert_eq!(pass.set_pipeline(pipeline.clone()), None);
            assert_eq!(
                pass.set_bind_group(0, Some(group), Vec::new(), device.limits()),
                None
            );
            let draw = pass.draw(3, 1, 0, 0, device.limits());
            let _ = pass.end();
            draw.or_else(|| encoder.finish().1)
        };

        assert_eq!(
            draw_error(28).as_deref(),
            Some(
                "buffer bound with size 28 at group 0 binding 0 is too small: the pipeline requires at least 32 bytes"
            )
        );
        assert_eq!(draw_error(32), None);
    }

    #[cfg(feature = "tiled")]
    mod draw_range_tests {
        use super::*;

        const VERTEX_RANGE_ERROR: &str =
            "render pass draw vertex buffer range exceeds the bound buffer";
        const INDEX_RANGE_ERROR: &str =
            "render pass indexed draw index buffer range exceeds the bound buffer";
        const STRIP_FORMAT_ERROR: &str =
            "render pass index buffer format must match pipeline stripIndexFormat";

        fn draw_pass(
            step_mode: VertexStepMode,
            topology: PrimitiveTopology,
            strip_index_format: Option<IndexFormat>,
            index_format: IndexFormat,
        ) -> (Device, CommandEncoder, SubpassRenderPass) {
            let device = noop_device();
            let layout =
                Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
            let module = Arc::new(
                device.create_shader_module(ShaderModuleSource::Wgsl(
                    "@vertex fn vs(@location(0) position: vec2f) -> @builtin(position) vec4f {
                    return vec4f(position, 0.0, 1.0);
                }
                @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }"
                        .to_owned(),
                )),
            );
            let mut base = render_pipeline_descriptor(module);
            base.vertex.buffer_count = 1;
            base.vertex.buffers = vec![VertexBufferLayout {
                used: true,
                array_stride: 8,
                step_mode,
                attributes: vec![VertexAttribute {
                    format: VertexFormat::from_raw(0x0000_001D), // Float32x2.
                    offset: 0,
                    shader_location: 0,
                }],
            }];
            base.primitive.topology = topology;
            base.primitive.strip_index_format = strip_index_format;
            let pipeline = Arc::new(device.create_subpass_render_pipeline(
                SubpassRenderPipelineDescriptor {
                    base,
                    pass_layout: Arc::clone(&layout),
                    subpass_index: 0,
                    error: None,
                },
            ));
            assert!(!pipeline.is_error());
            let encoder = device.create_command_encoder();
            let (pass, error) =
                encoder.begin_subpass_render_pass(&device, subpass_descriptor(layout, &device));
            assert_eq!(error, None);
            assert!(!pass.is_error());
            assert_eq!(pass.set_pipeline(pipeline), None);
            let vertex_buffer = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::VERTEX,
                size: 64,
                mapped_at_creation: false,
            }));
            // Three elements fit in the bound range, despite the larger allocation.
            assert_eq!(
                pass.set_vertex_buffer(0, Some(vertex_buffer), 16, 24, device.limits()),
                None
            );
            let index_buffer = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::INDEX,
                size: 64,
                mapped_at_creation: false,
            }));
            assert_eq!(
                pass.set_index_buffer(index_buffer, Some(index_format), 8, 12),
                None
            );
            (device, encoder, pass)
        }

        fn finish_draw(
            encoder: CommandEncoder,
            pass: SubpassRenderPass,
            expected_error: Option<&str>,
        ) {
            assert_eq!(
                pass.inner.draw_state.lock().draws.len(),
                usize::from(expected_error.is_none())
            );
            assert_eq!(pass.next_subpass(), None);
            assert_eq!(pass.end(), None);
            let (command, error) = encoder.finish();
            assert_eq!(error.as_deref(), expected_error);
            assert_eq!(command.is_error(), expected_error.is_some());
        }

        #[test]
        fn direct_vertex_ranges_match_regular_pass_errors() {
            for (count, first, error) in [
                (3, 0, None),
                (2, 1, None),
                (4, 0, Some(VERTEX_RANGE_ERROR)),
                (3, 1, Some(VERTEX_RANGE_ERROR)),
                (1, u32::MAX, Some(VERTEX_RANGE_ERROR)),
            ] {
                let (device, encoder, pass) = draw_pass(
                    VertexStepMode::Vertex,
                    PrimitiveTopology::TriangleList,
                    None,
                    IndexFormat::Uint16,
                );
                assert_eq!(pass.draw(count, 1, first, 0, device.limits()), None);
                finish_draw(encoder, pass, error);
            }
        }

        #[test]
        fn direct_and_indexed_instance_ranges_match_regular_pass_errors() {
            for indexed in [false, true] {
                for (count, first, error) in [
                    (3, 0, None),
                    (2, 1, None),
                    (4, 0, Some(VERTEX_RANGE_ERROR)),
                    (3, 1, Some(VERTEX_RANGE_ERROR)),
                    (1, u32::MAX, Some(VERTEX_RANGE_ERROR)),
                ] {
                    let (device, encoder, pass) = draw_pass(
                        VertexStepMode::Instance,
                        PrimitiveTopology::TriangleList,
                        None,
                        IndexFormat::Uint16,
                    );
                    let immediate_error = if indexed {
                        pass.draw_indexed(3, count, 0, 0, first, device.limits())
                    } else {
                        pass.draw(3, count, 0, first, device.limits())
                    };
                    assert_eq!(immediate_error, None);
                    finish_draw(encoder, pass, error);
                }
            }
        }

        #[test]
        fn indexed_ranges_match_regular_pass_errors() {
            for (format, capacity) in [(IndexFormat::Uint16, 6), (IndexFormat::Uint32, 3)] {
                for (count, first, error) in [
                    (capacity, 0, None),
                    (capacity - 1, 1, None),
                    (capacity + 1, 0, Some(INDEX_RANGE_ERROR)),
                    (capacity, 1, Some(INDEX_RANGE_ERROR)),
                    (1, u32::MAX, Some(INDEX_RANGE_ERROR)),
                ] {
                    let (device, encoder, pass) = draw_pass(
                        VertexStepMode::Vertex,
                        PrimitiveTopology::TriangleList,
                        None,
                        format,
                    );
                    // Indexed draws cannot validate the vertex-step range from CPU state.
                    assert_eq!(
                        pass.draw_indexed(count, 1, first, i32::MAX, 0, device.limits()),
                        None
                    );
                    finish_draw(encoder, pass, error);
                }
            }
        }

        #[test]
        fn indexed_range_error_precedes_instance_range_error() {
            let (device, encoder, pass) = draw_pass(
                VertexStepMode::Instance,
                PrimitiveTopology::TriangleList,
                None,
                IndexFormat::Uint16,
            );
            assert_eq!(pass.draw_indexed(7, 4, 0, 0, 0, device.limits()), None);
            finish_draw(encoder, pass, Some(INDEX_RANGE_ERROR));
        }

        #[test]
        fn indexed_strip_formats_match_regular_pass_errors() {
            for topology in [
                PrimitiveTopology::LineStrip,
                PrimitiveTopology::TriangleStrip,
            ] {
                for strip_format in [None, Some(IndexFormat::Uint16), Some(IndexFormat::Uint32)] {
                    for format in [IndexFormat::Uint16, IndexFormat::Uint32] {
                        let (device, encoder, pass) =
                            draw_pass(VertexStepMode::Vertex, topology, strip_format, format);
                        assert_eq!(pass.draw_indexed(3, 1, 0, 0, 0, device.limits()), None);
                        let error = match strip_format {
                            None => Some(
                                "render pass strip indexed draw requires pipeline stripIndexFormat",
                            ),
                            Some(strip) if strip != format => Some(STRIP_FORMAT_ERROR),
                            Some(_) => None,
                        };
                        finish_draw(encoder, pass, error);
                    }
                }
            }
        }

        #[test]
        fn indirect_draws_skip_ranges_but_indexed_indirect_checks_strip_format() {
            for step_mode in [VertexStepMode::Vertex, VertexStepMode::Instance] {
                for format in [IndexFormat::Uint16, IndexFormat::Uint32] {
                    let (device, _encoder, pass) = draw_pass(
                        step_mode,
                        PrimitiveTopology::TriangleStrip,
                        Some(IndexFormat::Uint16),
                        format,
                    );
                    let mut state = pass.inner.draw_state.lock();
                    // No subpass indirect entry point exists yet; exercise both kinds directly.
                    state.vertex_buffers.get_mut(&0).unwrap().size = 0;
                    state.index_buffer.as_mut().unwrap().size = 0;
                    let pipeline = state.render_pipeline.as_ref().unwrap();
                    assert_eq!(
                        validate_subpass_draw_state(
                            pipeline,
                            &state,
                            RenderDrawKind::Indirect,
                            device.limits(),
                        ),
                        Ok(())
                    );
                    assert_eq!(
                        validate_subpass_draw_state(
                            pipeline,
                            &state,
                            RenderDrawKind::IndexedIndirect,
                            device.limits(),
                        ),
                        if format == IndexFormat::Uint16 {
                            Ok(())
                        } else {
                            Err(STRIP_FORMAT_ERROR.to_owned())
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn subpass_render_pass_noop_lifecycle_records_and_submits() {
        let device = noop_device();
        let layout =
            Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
        let pipeline0 = subpass_pipeline(&device, Arc::clone(&layout), 0);
        let pipeline1 = subpass_pipeline(&device, Arc::clone(&layout), 1);
        assert!(!pipeline0.is_error());
        assert!(!pipeline1.is_error());

        let encoder = device.create_command_encoder();
        let (pass, begin_error) = encoder
            .begin_subpass_render_pass(&device, subpass_descriptor(Arc::clone(&layout), &device));
        assert_eq!(begin_error, None);
        assert!(!pass.is_error());
        assert_eq!(pass.set_pipeline(pipeline0), None);
        assert_eq!(pass.draw(3, 1, 0, 0, device.limits()), None);
        assert_eq!(pass.next_subpass(), None);
        assert_eq!(pass.set_pipeline(pipeline1), None);
        assert_eq!(pass.draw(3, 1, 0, 0, device.limits()), None);
        assert_eq!(pass.end(), None);

        let (command_buffer, finish_error) = encoder.finish();
        assert_eq!(finish_error, None);
        assert!(!command_buffer.is_error());
        assert_eq!(device.queue().submit(&[Arc::new(command_buffer)]), None);
    }

    #[test]
    fn audit_f7_subpass_indexed_draw_reaches_hal() {
        for format in [IndexFormat::Uint16, IndexFormat::Uint32] {
            let device = noop_device();
            let layout =
                Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
            let pipeline = subpass_pipeline(&device, Arc::clone(&layout), 0);
            let indices = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::INDEX,
                size: 64,
                mapped_at_creation: false,
            }));
            let encoder = device.create_command_encoder();
            let (pass, error) =
                encoder.begin_subpass_render_pass(&device, subpass_descriptor(layout, &device));
            assert_eq!(error, None);
            assert_eq!(pass.set_pipeline(pipeline), None);
            assert_eq!(pass.set_index_buffer(indices, Some(format), 8, 48), None);
            assert_eq!(pass.draw_indexed(3, 2, 1, -2, 4, device.limits()), None);
            assert_eq!(pass.next_subpass(), None);
            assert_eq!(pass.end(), None);
            let (command, error) = encoder.finish();
            assert_eq!(error, None);
            let lowered =
                crate::queue::hal_subpass_render_pass_execution(match &command.command_ops()[0] {
                    CommandExecution::SubpassRenderPass(pass) => pass,
                    _ => panic!("expected recorded subpass pass"),
                })
                .unwrap();
            let yawgpu_hal::HalCopy::SubpassRenderPass(lowered) = lowered else {
                panic!("expected subpass pass")
            };
            let bound = lowered.draws[0]
                .index_buffer
                .as_ref()
                .expect("HAL index buffer");
            assert_eq!((bound.offset, bound.size), (8, 48));
            assert_eq!(
                bound.format,
                match format {
                    IndexFormat::Uint16 => yawgpu_hal::HalIndexFormat::Uint16,
                    IndexFormat::Uint32 => yawgpu_hal::HalIndexFormat::Uint32,
                }
            );
            assert_eq!(
                lowered.draws[0].draw,
                yawgpu_hal::HalDraw::Indexed {
                    index_count: 3,
                    instance_count: 2,
                    first_index: 1,
                    base_vertex: -2,
                    first_instance: 4,
                }
            );
            assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
        }
    }

    #[test]
    fn audit_f3_subpass_accepts_and_lowers_view_mip_layer_and_format() {
        let device = noop_device();
        let format = TextureFormat::from_raw(TextureFormat::RGBA8_UNORM_SRGB);
        let texture = device.create_texture(TextureDescriptor {
            usage: TextureUsage::RENDER_ATTACHMENT,
            dimension: TextureDimension::D2,
            size: Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 4,
            },
            format: rgba8_unorm(),
            mip_level_count: 3,
            sample_count: 1,
            view_formats: vec![format],
        });
        let (view, error) = texture.create_view(TextureViewDescriptor {
            format: Some(format),
            dimension: Some(TextureViewDimension::D2),
            base_mip_level: 2,
            mip_level_count: Some(1),
            base_array_layer: 3,
            array_layer_count: Some(1),
            aspect: None,
            usage: None,
            swizzle: None,
        });
        assert_eq!(error, None);
        let mut descriptor = valid_two_subpass_deferred_layout();
        descriptor.color_attachments[0].format = format;
        let layout = Arc::new(device.create_subpass_pass_layout(descriptor));
        let mut descriptor = subpass_descriptor(layout, &device);
        descriptor.color_attachments[0].resource = SubpassAttachmentResource::Persistent {
            view: Arc::new(view),
            resolve_target: None,
        };
        let encoder = device.create_command_encoder();
        let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
        assert_eq!(error, None);
        assert!(!pass.is_error());
        assert_eq!(pass.next_subpass(), None);
        assert_eq!(pass.end(), None);
        let (command, error) = encoder.finish();
        assert_eq!(error, None);
        let yawgpu_hal::HalCopy::SubpassRenderPass(lowered) =
            crate::queue::hal_subpass_render_pass_execution(match &command.command_ops()[0] {
                CommandExecution::SubpassRenderPass(pass) => pass,
                _ => panic!("expected recorded subpass pass"),
            })
            .unwrap()
        else {
            panic!("expected subpass pass")
        };
        let yawgpu_hal::HalSubpassAttachmentResource::Persistent {
            view_format,
            mip_level,
            array_layer,
            ..
        } = &lowered.color_attachments[0].resource
        else {
            panic!("expected persistent attachment")
        };
        assert_eq!(
            (*view_format, *mip_level, *array_layer),
            (yawgpu_hal::HalTextureFormat::Rgba8UnormSrgb, 2, 3)
        );
    }

    #[test]
    fn audit_f3_f4_subpass_resolve_view_reaches_hal() {
        let device = noop_device();
        let format = TextureFormat::from_raw(TextureFormat::RGBA8_UNORM_SRGB);
        let mut layout_descriptor = valid_two_subpass_deferred_layout();
        layout_descriptor.color_attachments[0] = AttachmentLayout {
            format,
            sample_count: 4,
        };
        let layout = Arc::new(device.create_subpass_pass_layout(layout_descriptor));
        let make_view = |size, samples, mip, layer| {
            let texture = device.create_texture(TextureDescriptor {
                usage: TextureUsage::RENDER_ATTACHMENT,
                dimension: TextureDimension::D2,
                size,
                format: rgba8_unorm(),
                mip_level_count: mip + 1,
                sample_count: samples,
                view_formats: vec![format],
            });
            let (view, error) = texture.create_view(TextureViewDescriptor {
                format: Some(format),
                dimension: Some(TextureViewDimension::D2),
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                aspect: None,
                usage: None,
                swizzle: None,
            });
            assert_eq!(error, None);
            Arc::new(view)
        };
        let source = make_view(
            Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            4,
            0,
            0,
        );
        let resolve = make_view(
            Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 3,
            },
            1,
            1,
            2,
        );
        let mut descriptor = subpass_descriptor(layout, &device);
        descriptor.color_attachments[0].resource = SubpassAttachmentResource::Persistent {
            view: source,
            resolve_target: Some(resolve),
        };
        let encoder = device.create_command_encoder();
        let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
        assert_eq!(error, None);
        assert!(!pass.is_error());
        assert_eq!(pass.next_subpass(), None);
        assert_eq!(pass.end(), None);
        let (command, error) = encoder.finish();
        assert_eq!(error, None);
        let CommandExecution::SubpassRenderPass(recorded) = &command.command_ops()[0] else {
            panic!("expected subpass pass")
        };
        let yawgpu_hal::HalCopy::SubpassRenderPass(lowered) =
            crate::queue::hal_subpass_render_pass_execution(recorded).unwrap()
        else {
            panic!("expected HAL subpass pass")
        };
        let yawgpu_hal::HalSubpassAttachmentResource::Persistent {
            resolve_target,
            resolve_view_format,
            resolve_mip_level,
            resolve_array_layer,
            ..
        } = &lowered.color_attachments[0].resource
        else {
            panic!("expected persistent attachment")
        };
        assert!(resolve_target.is_some());
        assert_eq!(
            (
                *resolve_view_format,
                *resolve_mip_level,
                *resolve_array_layer
            ),
            (Some(yawgpu_hal::HalTextureFormat::Rgba8UnormSrgb), 1, 2)
        );
        assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
    }

    #[test]
    fn subpass_render_pass_next_subpass_past_last_records_error() {
        let device = noop_device();
        let layout =
            Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
        let encoder = device.create_command_encoder();
        let (pass, begin_error) =
            encoder.begin_subpass_render_pass(&device, subpass_descriptor(layout, &device));
        assert_eq!(begin_error, None);
        assert_eq!(pass.next_subpass(), None);
        assert_eq!(pass.next_subpass(), None);
        assert_eq!(pass.end(), None);
        let (command_buffer, finish_error) = encoder.finish();
        assert!(command_buffer.is_error());
        assert_eq!(
            finish_error,
            Some("subpass render pass cannot advance past the last subpass".to_owned())
        );
    }

    #[test]
    fn subpass_render_pass_requires_first_encoder_operation() {
        let device = noop_device();
        let layout =
            Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
        let encoder = device.create_command_encoder();
        let buffer = Arc::new(device.create_buffer(BufferDescriptor {
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            size: 4,
            mapped_at_creation: false,
        }));
        let destination = Arc::new(device.create_buffer(BufferDescriptor {
            usage: BufferUsage::COPY_DST,
            size: 4,
            mapped_at_creation: false,
        }));
        assert_eq!(
            encoder.copy_buffer_to_buffer(buffer, 0, destination, 0, 4),
            None
        );
        let (pass, begin_error) =
            encoder.begin_subpass_render_pass(&device, subpass_descriptor(layout, &device));
        assert_eq!(begin_error, None);
        assert!(pass.is_error());
        drop(pass);
        let (command_buffer, finish_error) = encoder.finish();
        assert!(command_buffer.is_error());
        assert_eq!(
            finish_error,
            Some("subpass render pass must be the first command encoder operation".to_owned())
        );
    }

    const SUBPASS_PIPELINE_COMPATIBILITY_ERROR: &str =
        "subpass render pipeline is not compatible with the active subpass";

    fn assert_two_subpass_pass_finish(
        device: &Device,
        descriptor: SubpassRenderPassDescriptor,
        [pipeline0, pipeline1]: [Arc<RenderPipeline>; 2],
        expected_error: Option<&str>,
    ) {
        assert!(!pipeline0.is_error());
        assert!(!pipeline1.is_error());
        let encoder = device.create_command_encoder();
        let (pass, begin_error) = encoder.begin_subpass_render_pass(device, descriptor);
        assert_eq!(begin_error, None);
        assert!(!pass.is_error());
        assert_eq!(pass.set_pipeline(pipeline0), None);
        assert_eq!(pass.draw(3, 1, 0, 0, device.limits()), None);
        assert_eq!(pass.next_subpass(), None);
        assert_eq!(pass.set_pipeline(pipeline1), None);
        assert_eq!(pass.draw(3, 1, 0, 0, device.limits()), None);
        assert_eq!(pass.end(), None);
        let (command_buffer, finish_error) = encoder.finish();
        assert_eq!(finish_error.as_deref(), expected_error);
        assert_eq!(command_buffer.is_error(), expected_error.is_some());
    }

    #[test]
    fn subpass_render_pass_accepts_pipelines_from_content_equal_layout() {
        let device = noop_device();
        let descriptor = valid_two_subpass_deferred_layout();
        let pipeline_layout = Arc::new(device.create_subpass_pass_layout(descriptor.clone()));
        let pass_layout = Arc::new(device.create_subpass_pass_layout(descriptor));
        let pipelines =
            [0, 1].map(|index| subpass_pipeline(&device, pipeline_layout.clone(), index));
        assert_two_subpass_pass_finish(
            &device,
            subpass_descriptor(pass_layout, &device),
            pipelines,
            None,
        );
    }

    #[test]
    fn subpass_render_pass_accepts_pipelines_after_creating_layout_is_dropped() {
        let device = noop_device();
        let descriptor = valid_two_subpass_deferred_layout();
        let pipeline_layout = Arc::new(device.create_subpass_pass_layout(descriptor.clone()));
        let pipelines =
            [0, 1].map(|index| subpass_pipeline(&device, pipeline_layout.clone(), index));
        drop(pipeline_layout);

        let pass_layout = Arc::new(device.create_subpass_pass_layout(descriptor));
        assert_two_subpass_pass_finish(
            &device,
            subpass_descriptor(pass_layout, &device),
            pipelines,
            None,
        );
    }

    #[test]
    fn subpass_render_pass_rejects_incompatible_subpass_pipeline() {
        let device = noop_device();
        let base = two_subpass_layout_with_depth_and_spare_color();
        let pipeline_layout = Arc::new(device.create_subpass_pass_layout(base.clone()));
        let pipelines =
            [0, 1].map(|index| subpass_pipeline(&device, pipeline_layout.clone(), index));

        let mut color_format = base.clone();
        color_format.color_attachments[2].format =
            TextureFormat::from_raw(TextureFormat::RGBA8_UNORM_SRGB);
        let mut depth_format = base.clone();
        depth_format
            .depth_stencil_attachment
            .as_mut()
            .unwrap()
            .format = TextureFormat::from_raw(TextureFormat::DEPTH32_FLOAT);
        let mut color_attachment_index = base.clone();
        color_attachment_index.subpasses[1].color_attachment_indices[0] = 2;
        let mut input_attachment = base.clone();
        input_attachment.subpasses[1].input_attachments[0].binding = 1;
        let mut dependency = base;
        dependency.dependencies[0].by_region = false;

        for layout in [
            color_format,
            depth_format,
            color_attachment_index,
            input_attachment,
            dependency,
        ] {
            let spare_color_format = layout.color_attachments[2].format;
            let depth_format = layout.depth_stencil_attachment.unwrap().format;
            let layout = Arc::new(device.create_subpass_pass_layout(layout));
            let mut descriptor = subpass_descriptor(layout, &device);
            descriptor
                .color_attachments
                .push(persistent_color(&device, spare_color_format));
            descriptor.depth_stencil_attachment = Some(SubpassDepthStencilAttachmentBinding {
                resource: SubpassAttachmentResource::Persistent {
                    view: attachment_view(
                        &device,
                        depth_format,
                        TextureUsage::RENDER_ATTACHMENT,
                        None,
                    ),
                    resolve_target: None,
                },
                depth_load_op: LoadOp::Clear,
                depth_store_op: StoreOp::Store,
                depth_clear_value: 1.0,
                stencil_load_op: LoadOp::Undefined,
                stencil_store_op: StoreOp::Undefined,
                stencil_clear_value: 0,
            });
            assert_two_subpass_pass_finish(
                &device,
                descriptor,
                pipelines.clone(),
                Some(SUBPASS_PIPELINE_COMPATIBILITY_ERROR),
            );
        }
    }

    #[test]
    fn subpass_render_pass_rejects_subpass_zero_pipeline_in_subpass_one() {
        let device = noop_device();
        let descriptor = valid_two_subpass_deferred_layout();
        let pipeline_layout = Arc::new(device.create_subpass_pass_layout(descriptor.clone()));
        let pass_layout = Arc::new(device.create_subpass_pass_layout(descriptor));
        let first_pipeline = subpass_pipeline(&device, pass_layout.clone(), 0);
        let wrong_pipeline = subpass_pipeline(&device, pipeline_layout, 0);
        assert_two_subpass_pass_finish(
            &device,
            subpass_descriptor(pass_layout, &device),
            [first_pipeline, wrong_pipeline],
            Some(SUBPASS_PIPELINE_COMPATIBILITY_ERROR),
        );
    }

    #[test]
    fn subpass_render_pass_descriptor_validation_records_error_pass() {
        let device = noop_device();
        let layout =
            Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));

        for descriptor in [
            SubpassRenderPassDescriptor {
                extent: Extent3d {
                    width: 0,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                ..subpass_descriptor(Arc::clone(&layout), &device)
            },
            SubpassRenderPassDescriptor {
                color_attachments: vec![persistent_color(&device, rgba8_unorm())],
                ..subpass_descriptor(Arc::clone(&layout), &device)
            },
            SubpassRenderPassDescriptor {
                depth_stencil_attachment: Some(SubpassDepthStencilAttachmentBinding {
                    resource: SubpassAttachmentResource::Persistent {
                        view: render_attachment_view(&device),
                        resolve_target: None,
                    },
                    depth_load_op: LoadOp::Clear,
                    depth_store_op: StoreOp::Store,
                    depth_clear_value: 1.0,
                    stencil_load_op: LoadOp::Undefined,
                    stencil_store_op: StoreOp::Undefined,
                    stencil_clear_value: 0,
                }),
                ..subpass_descriptor(Arc::clone(&layout), &device)
            },
        ] {
            let encoder = device.create_command_encoder();
            let (pass, begin_error) = encoder.begin_subpass_render_pass(&device, descriptor);
            assert_eq!(begin_error, None);
            assert!(pass.is_error());
            drop(pass);
            let (command_buffer, finish_error) = encoder.finish();
            assert!(command_buffer.is_error());
            assert!(finish_error.is_some());
        }
    }

    mod usage_scope_tests {
        use super::*;
        use crate::shader::SHADER_STAGE_FRAGMENT;

        const BUFFER_CONFLICT: &str =
            "usage scope cannot read and write or write the same buffer range twice";
        const TEXTURE_CONFLICT: &str =
            "usage scope cannot read and write or write the same texture subresource twice";

        fn sampled_view(device: &Device, format: TextureFormat, samples: u32) -> Arc<TextureView> {
            let texture = device.create_texture(TextureDescriptor {
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
                format,
                sample_count: samples,
                ..crate::test_helpers::texture_descriptor_4x4()
            });
            assert!(!texture.is_error());
            let (view, error) = texture.create_view(TextureViewDescriptor {
                format: None,
                dimension: None,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                aspect: None,
                usage: None,
                swizzle: None,
            });
            assert_eq!(error, None);
            Arc::new(view)
        }

        fn sampled_group(device: &Device, view: Arc<TextureView>) -> Arc<BindGroup> {
            let layout = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: SHADER_STAGE_FRAGMENT,
                    binding_array_size: 0,
                    kind: Some(BindingLayoutKind::Texture {
                        sample_type: if view.format() == rgba8_unorm() {
                            TextureSampleType::Float
                        } else if view.format() == TextureFormat::from_raw(TextureFormat::STENCIL8)
                        {
                            TextureSampleType::Uint
                        } else {
                            TextureSampleType::Depth
                        },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    }),
                }],
                error: None,
            }));
            let group = Arc::new(device.create_bind_group(
                layout,
                vec![BindGroupEntry {
                    binding: 0,
                    resource: BindGroupResource::TextureView {
                        texture_view: view,
                        device: Arc::new(device.clone()),
                    },
                }],
            ));
            assert!(!group.is_error());
            group
        }

        fn buffer_group(
            device: &Device,
            buffer: &Arc<Buffer>,
            ty: BufferBindingType,
        ) -> Arc<BindGroup> {
            let layout = Arc::new(device.create_bind_group_layout(BindGroupLayoutDescriptor {
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: SHADER_STAGE_FRAGMENT,
                    binding_array_size: 0,
                    kind: Some(BindingLayoutKind::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: 0,
                    }),
                }],
                error: None,
            }));
            let group = Arc::new(device.create_bind_group(
                layout,
                vec![BindGroupEntry {
                    binding: 0,
                    resource: BindGroupResource::Buffer {
                        buffer: Arc::clone(buffer),
                        device: Arc::new(device.clone()),
                        offset: 0,
                        size: 16,
                    },
                }],
            ));
            assert!(!group.is_error());
            group
        }

        fn begin(device: &Device) -> (CommandEncoder, SubpassRenderPass) {
            let layout =
                Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
            let encoder = device.create_command_encoder();
            let (pass, error) =
                encoder.begin_subpass_render_pass(device, subpass_descriptor(layout, device));
            assert_eq!(error, None);
            assert!(!pass.is_error());
            (encoder, pass)
        }

        fn finish_rejected(encoder: &CommandEncoder, pass: &SubpassRenderPass, expected: &str) {
            // A subsequent error must not replace the usage conflict.
            assert_eq!(pass.record_validation_error("later error"), None);
            assert_eq!(pass.end(), None);
            let (command, error) = encoder.finish();
            assert!(command.is_error());
            assert_eq!(error.as_deref(), Some(expected));
        }

        #[test]
        fn duplicate_color_slots_are_rejected_at_begin() {
            let device = noop_device();
            let layout =
                Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
            let mut descriptor = subpass_descriptor(layout, &device);
            descriptor.color_attachments[1].resource =
                descriptor.color_attachments[0].resource.clone();
            let encoder = device.create_command_encoder();
            let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
            assert_eq!(error, None);
            assert!(pass.is_error());
            finish_rejected(&encoder, &pass, TEXTURE_CONFLICT);
        }

        #[test]
        fn color_and_depth_attachment_sampling_are_rejected() {
            for depth in [false, true] {
                let device = noop_device();
                let format = if depth {
                    TextureFormat::from_raw(TextureFormat::DEPTH24_PLUS)
                } else {
                    rgba8_unorm()
                };
                let view = sampled_view(&device, format, 1);
                let group = sampled_group(&device, Arc::clone(&view));
                let mut layout = valid_two_subpass_deferred_layout();
                if depth {
                    layout.depth_stencil_attachment = Some(depth_attachment_layout());
                    layout.subpasses[0].uses_depth_stencil = true;
                }
                let layout = Arc::new(device.create_subpass_pass_layout(layout));
                let mut descriptor = subpass_descriptor(layout, &device);
                let resource = SubpassAttachmentResource::Persistent {
                    view,
                    resolve_target: None,
                };
                if depth {
                    descriptor.depth_stencil_attachment =
                        Some(SubpassDepthStencilAttachmentBinding {
                            resource,
                            depth_load_op: LoadOp::Clear,
                            depth_store_op: StoreOp::Store,
                            depth_clear_value: 1.0,
                            stencil_load_op: LoadOp::Undefined,
                            stencil_store_op: StoreOp::Undefined,
                            stencil_clear_value: 0,
                        });
                } else {
                    descriptor.color_attachments[0].resource = resource;
                }
                let encoder = device.create_command_encoder();
                let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
                assert_eq!(error, None);
                assert!(!pass.is_error());
                assert_eq!(
                    pass.set_bind_group(0, Some(group), Vec::new(), device.limits()),
                    None
                );
                assert!(pass.inner.draw_state.lock().bind_groups.is_empty());
                finish_rejected(&encoder, &pass, TEXTURE_CONFLICT);
            }
        }

        #[test]
        fn combined_depth_stencil_attachment_rejects_sampling_either_aspect() {
            for aspect in [TextureAspect::DepthOnly, TextureAspect::StencilOnly] {
                let device = noop_device();
                let format = TextureFormat::from_raw(TextureFormat::DEPTH24_PLUS_STENCIL8);
                let view = sampled_view(&device, format, 1);
                let (sampled, error) = view.texture().create_view(TextureViewDescriptor {
                    format: None,
                    dimension: None,
                    base_mip_level: 0,
                    mip_level_count: None,
                    base_array_layer: 0,
                    array_layer_count: None,
                    aspect: Some(aspect),
                    usage: Some(TextureUsage::TEXTURE_BINDING),
                    swizzle: None,
                });
                assert_eq!(error, None);
                let group = sampled_group(&device, Arc::new(sampled));
                let mut layout = valid_two_subpass_deferred_layout();
                layout.depth_stencil_attachment = Some(AttachmentLayout {
                    format,
                    sample_count: 1,
                });
                layout.subpasses[0].uses_depth_stencil = true;
                let layout = Arc::new(device.create_subpass_pass_layout(layout));
                let mut descriptor = subpass_descriptor(layout, &device);
                descriptor.depth_stencil_attachment = Some(SubpassDepthStencilAttachmentBinding {
                    resource: SubpassAttachmentResource::Persistent {
                        view,
                        resolve_target: None,
                    },
                    depth_load_op: LoadOp::Clear,
                    depth_store_op: StoreOp::Store,
                    depth_clear_value: 1.0,
                    stencil_load_op: LoadOp::Clear,
                    stencil_store_op: StoreOp::Store,
                    stencil_clear_value: 0,
                });
                let encoder = device.create_command_encoder();
                let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
                assert_eq!(error, None);
                assert!(!pass.is_error());
                assert_eq!(
                    pass.set_bind_group(0, Some(group), Vec::new(), device.limits()),
                    None
                );
                finish_rejected(&encoder, &pass, TEXTURE_CONFLICT);
            }
        }

        #[test]
        fn resolve_target_sampling_is_rejected() {
            let device = noop_device();
            let source = sampled_view(&device, rgba8_unorm(), 4);
            let resolve = sampled_view(&device, rgba8_unorm(), 1);
            let group = sampled_group(&device, Arc::clone(&resolve));
            let mut layout = valid_two_subpass_deferred_layout();
            layout.color_attachments[0].sample_count = 4;
            let layout = Arc::new(device.create_subpass_pass_layout(layout));
            let mut descriptor = subpass_descriptor(layout, &device);
            descriptor.color_attachments[0].resource = SubpassAttachmentResource::Persistent {
                view: source,
                resolve_target: Some(resolve),
            };
            let encoder = device.create_command_encoder();
            let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
            assert_eq!(error, None);
            assert!(!pass.is_error());
            assert_eq!(
                pass.set_bind_group(0, Some(group), Vec::new(), device.limits()),
                None
            );
            finish_rejected(&encoder, &pass, TEXTURE_CONFLICT);
        }

        #[test]
        fn conflicting_groups_are_rejected_across_bindings_and_subpasses() {
            for advance in [false, true] {
                for read_type in [
                    BufferBindingType::Uniform,
                    BufferBindingType::ReadOnlyStorage,
                ] {
                    let device = noop_device();
                    let buffer = Arc::new(device.create_buffer(BufferDescriptor {
                        usage: BufferUsage::STORAGE | BufferUsage::UNIFORM,
                        size: 64,
                        mapped_at_creation: false,
                    }));
                    let write = buffer_group(&device, &buffer, BufferBindingType::Storage);
                    let read = buffer_group(&device, &buffer, read_type);
                    let (encoder, pass) = begin(&device);
                    assert_eq!(
                        pass.set_bind_group(0, Some(write), Vec::new(), device.limits()),
                        None
                    );
                    if advance {
                        assert_eq!(pass.next_subpass(), None);
                        assert!(pass.inner.draw_state.lock().bind_groups.is_empty());
                    }
                    assert_eq!(
                        pass.set_bind_group(1, Some(read), Vec::new(), device.limits()),
                        None
                    );
                    assert!(!pass.inner.draw_state.lock().bind_groups.contains_key(&1));
                    finish_rejected(&encoder, &pass, BUFFER_CONFLICT);
                }
            }
        }

        #[test]
        fn depth_stencil_attachment_requires_all_texture_aspects_at_begin() {
            for aspect in [
                TextureAspect::DepthOnly,
                TextureAspect::StencilOnly,
                TextureAspect::All,
            ] {
                let device = noop_device();
                let format = TextureFormat::from_raw(TextureFormat::DEPTH24_PLUS_STENCIL8);
                let texture = device.create_texture(TextureDescriptor {
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    format,
                    ..crate::test_helpers::texture_descriptor_4x4()
                });
                let (view, error) = texture.create_view(TextureViewDescriptor {
                    format: None,
                    dimension: None,
                    base_mip_level: 0,
                    mip_level_count: None,
                    base_array_layer: 0,
                    array_layer_count: None,
                    aspect: Some(aspect),
                    usage: Some(TextureUsage::RENDER_ATTACHMENT),
                    swizzle: None,
                });
                assert_eq!(error, None);
                let mut layout = valid_two_subpass_deferred_layout();
                layout.depth_stencil_attachment = Some(AttachmentLayout {
                    format: view.format(),
                    sample_count: 1,
                });
                layout.subpasses[0].uses_depth_stencil = true;
                let layout = Arc::new(device.create_subpass_pass_layout(layout));
                assert!(!layout.is_error());
                let mut descriptor = subpass_descriptor(layout, &device);
                descriptor.depth_stencil_attachment = Some(SubpassDepthStencilAttachmentBinding {
                    resource: SubpassAttachmentResource::Persistent {
                        view: Arc::new(view),
                        resolve_target: None,
                    },
                    depth_load_op: if aspect == TextureAspect::StencilOnly {
                        LoadOp::Undefined
                    } else {
                        LoadOp::Clear
                    },
                    depth_store_op: if aspect == TextureAspect::StencilOnly {
                        StoreOp::Undefined
                    } else {
                        StoreOp::Store
                    },
                    depth_clear_value: 1.0,
                    stencil_load_op: if aspect == TextureAspect::DepthOnly {
                        LoadOp::Undefined
                    } else {
                        LoadOp::Clear
                    },
                    stencil_store_op: if aspect == TextureAspect::DepthOnly {
                        StoreOp::Undefined
                    } else {
                        StoreOp::Store
                    },
                    stencil_clear_value: 0,
                });
                let encoder = device.create_command_encoder();
                let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
                assert_eq!(error, None);
                if aspect == TextureAspect::All {
                    assert!(!pass.is_error());
                    assert_eq!(pass.end(), None);
                    let (command, error) = encoder.finish();
                    assert_eq!(error, None);
                    assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
                } else {
                    assert!(pass.is_error());
                    assert!(pass.inner.hal.lock().is_none());
                    assert!(pass
                        .inner
                        .draw_state
                        .lock()
                        .usage_scope
                        .texture_uses
                        .is_empty());
                    finish_rejected(
                        &encoder,
                        &pass,
                        "subpass render pass depth-stencil attachment must encompass all aspects of its texture's format",
                    );
                }
            }
        }

        #[test]
        fn one_buffer_can_be_both_vertex_and_index_buffer() {
            let device = noop_device();
            let buffer = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::VERTEX | BufferUsage::INDEX,
                size: 64,
                mapped_at_creation: false,
            }));
            let (encoder, pass) = begin(&device);
            assert_eq!(
                pass.set_vertex_buffer(0, Some(Arc::clone(&buffer)), 8, 32, device.limits()),
                None
            );
            assert_eq!(
                pass.set_index_buffer(Arc::clone(&buffer), Some(IndexFormat::Uint16), 8, 32),
                None
            );
            {
                let state = pass.inner.draw_state.lock();
                assert!(Arc::ptr_eq(&state.vertex_buffers[&0].buffer, &buffer));
                assert!(Arc::ptr_eq(
                    &state.index_buffer.as_ref().unwrap().buffer,
                    &buffer
                ));
                assert_eq!(state.usage_scope.buffer_uses.len(), 2);
            }
            assert_eq!(pass.end(), None);
            let (command, error) = encoder.finish();
            assert_eq!(error, None);
            assert!(!command.is_error());
            assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
        }

        #[test]
        fn vertex_and_index_buffers_share_the_render_scope() {
            for index in [false, true] {
                for writable in [false, true] {
                    // Exercise both setter orders: the rejected binding must not be stored.
                    for storage_first in [false, true] {
                        let device = noop_device();
                        let buffer = Arc::new(device.create_buffer(BufferDescriptor {
                            usage: BufferUsage::STORAGE | BufferUsage::VERTEX | BufferUsage::INDEX,
                            size: 64,
                            mapped_at_creation: false,
                        }));
                        let group = buffer_group(
                            &device,
                            &buffer,
                            if writable {
                                BufferBindingType::Storage
                            } else {
                                BufferBindingType::ReadOnlyStorage
                            },
                        );
                        let (encoder, pass) = begin(&device);
                        let set_storage = || {
                            pass.set_bind_group(
                                0,
                                Some(Arc::clone(&group)),
                                Vec::new(),
                                device.limits(),
                            )
                        };
                        let set_buffer = || {
                            if index {
                                pass.set_index_buffer(
                                    Arc::clone(&buffer),
                                    Some(IndexFormat::Uint16),
                                    8,
                                    32,
                                )
                            } else {
                                pass.set_vertex_buffer(
                                    0,
                                    Some(Arc::clone(&buffer)),
                                    8,
                                    32,
                                    device.limits(),
                                )
                            }
                        };
                        if storage_first {
                            assert_eq!(set_storage(), None);
                            assert_eq!(set_buffer(), None);
                        } else {
                            assert_eq!(set_buffer(), None);
                            assert_eq!(set_storage(), None);
                        }
                        if writable {
                            let state = pass.inner.draw_state.lock();
                            if storage_first {
                                assert!(state.vertex_buffers.is_empty());
                                assert!(state.index_buffer.is_none());
                            } else {
                                assert!(state.bind_groups.is_empty());
                            }
                            drop(state);
                            finish_rejected(&encoder, &pass, BUFFER_CONFLICT);
                        } else {
                            let state = pass.inner.draw_state.lock();
                            let usage = &state.usage_scope.buffer_uses;
                            assert_eq!(usage.len(), 2);
                            let buffer_use = &usage[usize::from(storage_first)];
                            assert_eq!((buffer_use.offset, buffer_use.size), (8, 32));
                            drop(state);
                            assert_eq!(pass.end(), None);
                            let (command, error) = encoder.finish();
                            assert_eq!(error, None);
                            assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
                        }
                    }
                }
            }
        }

        #[test]
        fn deferred_mixed_group_and_non_attachment_sampling_record_and_submit() {
            let device = noop_device();
            let layout =
                Arc::new(device.create_subpass_pass_layout(valid_two_subpass_deferred_layout()));
            let module = Arc::new(
                device.create_shader_module(ShaderModuleSource::Wgsl(
                    "enable chromium_internal_input_attachments;
                 @group(0) @binding(0) @input_attachment_index(0) var ia: input_attachment<f32>;
                 @group(0) @binding(1) var<uniform> tint: vec4f;
                 @group(0) @binding(2) var tex: texture_2d<f32>;
                 @vertex fn vs() -> @builtin(position) vec4f { return vec4f(0.0, 0.0, 0.0, 1.0); }
                 @fragment fn fs() -> @location(0) vec4f {
                     return inputAttachmentLoad(ia) + tint + textureLoad(tex, vec2i(0), 0);
                 }"
                    .to_owned(),
                )),
            );
            assert!(!module.is_error());
            let pipeline = Arc::new(device.create_subpass_render_pipeline(
                SubpassRenderPipelineDescriptor {
                    base: render_pipeline_descriptor(module),
                    pass_layout: Arc::clone(&layout),
                    subpass_index: 1,
                    error: None,
                },
            ));
            assert!(!pipeline.is_error());
            let uniform = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::UNIFORM,
                size: 16,
                mapped_at_creation: false,
            }));
            let sampled = sampled_view(&device, rgba8_unorm(), 1);
            let group = Arc::new(device.create_bind_group(
                Arc::clone(&pipeline.bind_group_layouts()[0]),
                vec![
                    BindGroupEntry {
                        binding: 1,
                        resource: BindGroupResource::Buffer {
                            buffer: uniform,
                            device: Arc::new(device.clone()),
                            offset: 0,
                            size: 16,
                        },
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindGroupResource::TextureView {
                            texture_view: sampled,
                            device: Arc::new(device.clone()),
                        },
                    },
                ],
            ));
            assert!(!group.is_error());
            let encoder = device.create_command_encoder();
            let (pass, error) = encoder.begin_subpass_render_pass(
                &device,
                subpass_descriptor(Arc::clone(&layout), &device),
            );
            assert_eq!(error, None);
            assert_eq!(
                pass.set_pipeline(subpass_pipeline(&device, layout, 0)),
                None
            );
            assert_eq!(pass.draw(3, 1, 0, 0, device.limits()), None);
            assert_eq!(pass.next_subpass(), None);
            assert_eq!(pass.set_pipeline(pipeline), None);
            assert_eq!(
                pass.set_bind_group(0, Some(group), Vec::new(), device.limits()),
                None
            );
            {
                let state = pass.inner.draw_state.lock();
                assert_eq!(state.usage_scope.buffer_uses.len(), 1);
                // Two attachment writes plus the unrelated sampled texture.
                assert_eq!(state.usage_scope.texture_uses.len(), 3);
            }
            assert_eq!(pass.draw(3, 1, 0, 0, device.limits()), None);
            assert_eq!(pass.end(), None);
            let (command, error) = encoder.finish();
            assert_eq!(error, None);
            let CommandExecution::SubpassRenderPass(recorded) = &command.command_ops()[0] else {
                panic!("expected recorded subpass pass");
            };
            assert_eq!(recorded.draws.len(), 2);
            assert_eq!(recorded.draws[1].bind_groups[&0].group.entries().len(), 2);
            assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
        }

        #[test]
        fn end_releases_scope_and_bound_texture_handles() {
            let device = noop_device();
            let (encoder, pass) = begin(&device);
            assert_eq!(pass.color_attachment_count(), 2);
            assert!(!pass.has_depth_stencil_attachment());
            let view = sampled_view(&device, rgba8_unorm(), 1);
            let group = sampled_group(&device, view);
            let caller_refs = Arc::strong_count(&group);
            assert_eq!(
                pass.set_bind_group(0, Some(Arc::clone(&group)), Vec::new(), device.limits()),
                None
            );
            let state = pass.inner.draw_state.lock();
            let attachment = state.usage_scope.texture_uses[0].texture.clone();
            let attachment_refs = Arc::strong_count(&attachment.inner);
            assert_eq!(state.usage_scope.texture_uses.len(), 3);
            drop(state);
            assert_eq!(pass.end(), None);
            assert!(pass
                .inner
                .draw_state
                .lock()
                .usage_scope
                .texture_uses
                .is_empty());
            // End added the parent command's view handles but removed both the
            // scope history and its cloned index bucket for this attachment.
            assert_eq!(Arc::strong_count(&attachment.inner), attachment_refs - 2);
            assert_eq!(Arc::strong_count(&group), caller_refs);
            let (command, error) = encoder.finish();
            assert_eq!(error, None);
            assert_eq!(device.queue().submit(&[Arc::new(command)]), None);
            // Keep `pass` alive until after these checks to model a leaked handle.
            assert!(*pass.inner.ended.lock());
            assert_eq!(pass.color_attachment_count(), 2);
            assert!(!pass.has_depth_stencil_attachment());
        }

        #[test]
        fn drop_releases_scope_history_apart_from_parent_references() {
            let device = noop_device();
            let buffer = Arc::new(device.create_buffer(BufferDescriptor {
                usage: BufferUsage::STORAGE,
                size: 64,
                mapped_at_creation: false,
            }));
            let (encoder, pass) = begin(&device);
            let view = sampled_view(&device, rgba8_unorm(), 1);
            let texture = view.texture().clone();
            assert_eq!(
                pass.set_bind_group(
                    0,
                    Some(buffer_group(&device, &buffer, BufferBindingType::Storage)),
                    Vec::new(),
                    device.limits()
                ),
                None
            );
            assert_eq!(
                pass.set_bind_group(
                    1,
                    Some(sampled_group(&device, view)),
                    Vec::new(),
                    device.limits()
                ),
                None
            );
            assert_eq!(pass.next_subpass(), None);
            assert!(pass.inner.draw_state.lock().bind_groups.is_empty());
            // Only the scope and parent retain these now-unbound resources.
            assert!(Arc::strong_count(&buffer) > 2);
            assert!(Arc::strong_count(&texture.inner) > 2);
            drop(pass);
            assert_eq!(Arc::strong_count(&buffer), 2);
            assert_eq!(Arc::strong_count(&texture.inner), 2);
            let (command, error) = encoder.finish();
            assert!(!command.is_error());
            assert_eq!(error, None);
            assert_eq!(command.command_ops().len(), 1);
            drop(command);
            assert_eq!(Arc::strong_count(&buffer), 1);
            assert_eq!(Arc::strong_count(&texture.inner), 1);
        }

        #[test]
        fn end_and_drop_transfer_all_attachments_to_parent_command() {
            for from_drop in [false, true] {
                let device = noop_device();
                let mut layout = valid_two_subpass_deferred_layout();
                layout.color_attachments[0].sample_count = 4;
                layout.depth_stencil_attachment = Some(AttachmentLayout {
                    sample_count: 4,
                    ..depth_attachment_layout()
                });
                layout.subpasses[0].uses_depth_stencil = true;
                let layout = Arc::new(device.create_subpass_pass_layout(layout));
                assert!(!layout.is_error());
                let mut descriptor = subpass_descriptor(layout, &device);
                let color = sampled_view(&device, rgba8_unorm(), 4);
                let resolve = sampled_view(&device, rgba8_unorm(), 1);
                let depth = sampled_view(&device, depth_attachment_layout().format, 4);
                let views = [&color, &resolve, &depth].map(Arc::downgrade);
                let textures =
                    [&color, &resolve, &depth].map(|view| Arc::downgrade(&view.texture().inner));
                descriptor.color_attachments[0].resource = SubpassAttachmentResource::Persistent {
                    view: color,
                    resolve_target: Some(resolve),
                };
                descriptor.depth_stencil_attachment = Some(SubpassDepthStencilAttachmentBinding {
                    resource: SubpassAttachmentResource::Persistent {
                        view: depth,
                        resolve_target: None,
                    },
                    depth_load_op: LoadOp::Clear,
                    depth_store_op: StoreOp::Store,
                    depth_clear_value: 1.0,
                    stencil_load_op: LoadOp::Undefined,
                    stencil_store_op: StoreOp::Undefined,
                    stencil_clear_value: 0,
                });
                let encoder = device.create_command_encoder();
                let (pass, error) = encoder.begin_subpass_render_pass(&device, descriptor);
                assert_eq!(error, None);
                assert!(!pass.is_error());
                assert_eq!(pass.color_attachment_count(), 2);
                assert!(pass.has_depth_stencil_attachment());
                let retained = if from_drop {
                    drop(pass);
                    None
                } else {
                    assert_eq!(pass.end(), None);
                    assert_eq!(pass.color_attachment_count(), 2);
                    assert!(pass.has_depth_stencil_attachment());
                    Some(pass)
                };
                // Each view and texture is owned only by the parent command.
                for view in &views {
                    assert_eq!(view.strong_count(), 1);
                }
                for texture in &textures {
                    assert_eq!(texture.strong_count(), 1);
                }
                let (command, error) = encoder.finish();
                assert_eq!(error, None);
                assert!(!command.is_error());
                assert_eq!(command.command_ops().len(), 1);
                drop(command);
                for view in &views {
                    assert_eq!(view.strong_count(), 0);
                }
                for texture in &textures {
                    assert_eq!(texture.strong_count(), 0);
                }
                if let Some(pass) = retained {
                    assert_eq!(pass.color_attachment_count(), 2);
                    assert!(pass.has_depth_stencil_attachment());
                    assert_eq!(pass.end(), None);
                }
            }
        }
    }
}
