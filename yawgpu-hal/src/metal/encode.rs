use std::collections::BTreeMap;

use objc2_metal::{
    MTLComputePassDescriptor, MTLCounterDontSample, MTLCounterSampleBuffer, MTLDispatchType,
};

use super::*;
use crate::format::{format_has_depth_aspect, format_has_stencil_aspect};
use crate::{
    HalBoundIndexBuffer, HalBoundIndirectBuffer, HalComponentSwizzle, HalPassTimestampWrites,
    HalScissorRect, HalTextureAspect, HalTextureComponentSwizzle, HalTextureDimension,
    HalTextureViewDimension, HalViewport,
};

/// Records encode into the command stream.
pub(super) fn encode_buffer_copy(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    copy: &crate::HalBufferCopy,
) -> Result<(), HalError> {
    let HalBuffer::Metal(source) = &copy.source else {
        return Err(buffer_error("source buffer is not Metal-backed"));
    };
    let HalBuffer::Metal(destination) = &copy.destination else {
        return Err(buffer_error("destination buffer is not Metal-backed"));
    };
    source.validate_range(copy.source_offset, copy.size)?;
    destination.validate_range(copy.destination_offset, copy.size)?;
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            source.inner()?,
            to_ns(copy.source_offset)?,
            destination.inner()?,
            to_ns(copy.destination_offset)?,
            to_ns(copy.size)?,
        );
    }
    Ok(())
}

/// Records buffer clear encode into the command stream.
pub(super) fn encode_buffer_clear(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    clear: &HalBufferClear,
) -> Result<(), HalError> {
    let HalBuffer::Metal(buffer) = &clear.buffer else {
        return Err(buffer_error("buffer is not Metal-backed"));
    };
    buffer.validate_range(clear.offset, clear.size)?;
    blit.fillBuffer_range_value(
        buffer.inner()?,
        NSRange::new(to_ns(clear.offset)?, to_ns(clear.size)?),
        0,
    );
    Ok(())
}

/// Encoding required to zero a texture subresource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClearStrategy {
    RenderPass {
        depth: Option<MTLLoadAction>,
        stencil: Option<MTLLoadAction>,
        color: bool,
    },
    BlockBlit {
        block: (u32, u32, u32),
    },
    TexelBlit,
    AspectBlit {
        depth: Option<(MTLBlitOption, u32)>,
        stencil: Option<(MTLBlitOption, u32)>,
    },
}

/// Selects attachments independently so clearing one packed aspect preserves the other.
fn clear_strategy(
    format: HalTextureFormat,
    sample_count: u32,
    aspect: HalTextureAspect,
    has_render_target: bool,
) -> Result<ClearStrategy, HalError> {
    let has_depth = format_has_depth_aspect(format);
    let has_stencil = format_has_stencil_aspect(format);
    if sample_count > 1 && !has_render_target {
        return Err(texture_error(
            "multisampled texture clear requires RenderTarget usage",
        ));
    }
    if (has_depth || has_stencil) && !has_render_target {
        return Ok(ClearStrategy::AspectBlit {
            depth: (has_depth && aspect != HalTextureAspect::StencilOnly).then_some((
                packed_depth_stencil_blit_option(format, HalTextureAspect::DepthOnly),
                if format == HalTextureFormat::Depth16Unorm {
                    2
                } else {
                    4
                },
            )),
            stencil: (has_stencil && aspect != HalTextureAspect::DepthOnly).then_some((
                packed_depth_stencil_blit_option(format, HalTextureAspect::StencilOnly),
                1,
            )),
        });
    }
    Ok(if has_depth || has_stencil || sample_count > 1 {
        // Both attachments share the texture and Store action. Preserve the
        // unrequested plane with Load on drivers requiring both attachments.
        ClearStrategy::RenderPass {
            depth: has_depth.then_some(if aspect == HalTextureAspect::StencilOnly {
                MTLLoadAction::Load
            } else {
                MTLLoadAction::Clear
            }),
            stencil: has_stencil.then_some(if aspect == HalTextureAspect::DepthOnly {
                MTLLoadAction::Load
            } else {
                MTLLoadAction::Clear
            }),
            color: !has_depth && !has_stencil,
        }
    } else if let Some(block) = format.compressed_block_info() {
        ClearStrategy::BlockBlit { block }
    } else {
        ClearStrategy::TexelBlit
    })
}

/// Computes tightly packed block rows, including partial edge blocks.
fn compressed_clear_layout(
    width: u32,
    height: u32,
    block: (u32, u32, u32),
) -> Result<(u64, u64), HalError> {
    let (bytes, block_width, block_height) = block;
    if block_width == 0 || block_height == 0 {
        return Err(texture_error("texture clear block dimensions are zero"));
    }
    let row = u64::from(width.div_ceil(block_width)) * u64::from(bytes);
    let image = row
        .checked_mul(u64::from(height.div_ceil(block_height)))
        .ok_or_else(|| texture_error("texture clear image bytes overflow"))?;
    Ok((row, image))
}

/// Records a zero clear for any format, sample count, and requested aspect.
pub(super) fn encode_texture_clear(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    clear: &HalTextureClear,
) -> Result<(), HalError> {
    let HalTexture::Metal(texture) = &clear.texture else {
        return Err(texture_error("texture is not Metal-backed"));
    };
    let strategy = clear_strategy(
        clear.format,
        texture.sample_count,
        clear.aspect,
        texture
            .inner()?
            .usage()
            .contains(MTLTextureUsage::RenderTarget),
    )?;
    if let ClearStrategy::RenderPass {
        depth,
        stencil,
        color,
    } = strategy
    {
        let end = clear
            .base_array_layer
            .checked_add(clear.array_layer_count)
            .ok_or_else(|| texture_error("texture clear layer range overflows"))?;
        for layer in clear.base_array_layer..end {
            let descriptor = MTLRenderPassDescriptor::new();
            let level = to_ns(u64::from(clear.mip_level))?;
            let slice = to_ns(u64::from(layer))?;
            if let Some(load) = depth {
                let attachment = descriptor.depthAttachment();
                attachment.setTexture(Some(texture.inner()?));
                attachment.setLevel(level);
                attachment.setSlice(slice);
                attachment.setLoadAction(load);
                attachment.setStoreAction(MTLStoreAction::Store);
                attachment.setClearDepth(0.0);
            }
            if let Some(load) = stencil {
                let attachment = descriptor.stencilAttachment();
                attachment.setTexture(Some(texture.inner()?));
                attachment.setLevel(level);
                attachment.setSlice(slice);
                attachment.setLoadAction(load);
                attachment.setStoreAction(MTLStoreAction::Store);
                attachment.setClearStencil(0);
            }
            if color {
                let attachment =
                    unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
                attachment.setTexture(Some(texture.inner()?));
                attachment.setLevel(level);
                attachment.setSlice(slice);
                attachment.setLoadAction(MTLLoadAction::Clear);
                attachment.setStoreAction(MTLStoreAction::Store);
                attachment.setClearColor(MTLClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                });
            }
            let encoder = command_buffer
                .renderCommandEncoderWithDescriptor(&descriptor)
                .ok_or_else(|| {
                    texture_error("texture-clear render encoder creation returned nil")
                })?;
            encoder.endEncoding();
        }
        Ok(())
    } else {
        let blit = command_buffer
            .blitCommandEncoder()
            .ok_or_else(|| texture_error("texture-clear blit encoder creation returned nil"))?;
        let result = encode_texture_clear_blit(&blit, clear, strategy);
        blit.endEncoding();
        result
    }
}

/// Clears a single-sample subresource from command-buffer-retained staging memory.
fn encode_texture_clear_blit(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    clear: &HalTextureClear,
    strategy: ClearStrategy,
) -> Result<(), HalError> {
    let HalTexture::Metal(texture) = &clear.texture else {
        return Err(texture_error("texture is not Metal-backed"));
    };
    let planes = match strategy {
        ClearStrategy::AspectBlit { depth, stencil } => [depth, stencil],
        _ => [
            Some((MTLBlitOption::empty(), texture.bytes_per_pixel)),
            None,
        ],
    };
    if clear.array_layer_count == 0 {
        return Ok(());
    }
    let (width, height, depth) = mip_texture_extent(texture, clear.mip_level)?;
    for (option, bytes_per_texel) in planes.into_iter().flatten() {
        let (bytes_per_row, bytes_per_image) = match strategy {
            ClearStrategy::BlockBlit { block } => compressed_clear_layout(width, height, block)?,
            _ => {
                let row = u64::from(width) * u64::from(bytes_per_texel);
                let image = row
                    .checked_mul(u64::from(height))
                    .ok_or_else(|| texture_error("texture clear image bytes overflow"))?;
                (row, image)
            }
        };
        let image_count = match texture.dimension {
            HalTextureDimension::D3 => depth,
            HalTextureDimension::D1 | HalTextureDimension::D2 => clear.array_layer_count,
        };
        let byte_count = bytes_per_image
            .checked_mul(u64::from(image_count))
            .ok_or_else(|| texture_error("texture clear byte count overflows"))?;
        if byte_count == 0 {
            continue;
        }
        let resource = "texture clear staging buffer";
        let byte_count_ns = checked_buffer_length(&texture.device, byte_count, resource)?;
        let zero_buffer = texture
            .device
            .newBufferWithLength_options(byte_count_ns, MTLResourceOptions::StorageModeShared)
            .ok_or(HalError::OutOfMemory {
                backend: BACKEND,
                resource,
            })?;
        unsafe {
            std::ptr::write_bytes(
                zero_buffer.contents().cast::<u8>().as_ptr(),
                0,
                byte_count_ns,
            );
            let level = to_ns(u64::from(clear.mip_level))?;
            let size = to_mtl_size(HalExtent3d {
                width,
                height,
                depth_or_array_layers: match texture.dimension {
                    HalTextureDimension::D3 => depth,
                    HalTextureDimension::D1 | HalTextureDimension::D2 => 1,
                },
            })?;
            match texture.dimension {
                HalTextureDimension::D3 => {
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        &zero_buffer,
                        0,
                        to_ns(bytes_per_row)?,
                        to_ns(bytes_per_image)?,
                        size,
                        texture.inner()?,
                        0,
                        level,
                        to_mtl_origin(0, 0, 0)?,
                        option,
                    );
                }
                HalTextureDimension::D1 | HalTextureDimension::D2 => {
                    for layer in 0..clear.array_layer_count {
                        let source_offset = layer_buffer_offset(0, to_ns(bytes_per_image)?, layer)?;
                        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                            &zero_buffer,
                            source_offset,
                            to_ns(bytes_per_row)?,
                            to_ns(bytes_per_image)?,
                            size,
                            texture.inner()?,
                            to_ns(u64::from(clear.base_array_layer + layer))?,
                            level,
                            to_mtl_origin(0, 0, 0)?,
                            option,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn mip_texture_extent(texture: &MetalTexture, mip_level: u32) -> Result<(u32, u32, u32), HalError> {
    let mip = |value: u32| value.checked_shr(mip_level).unwrap_or(0).max(1);
    Ok((
        mip(texture.width),
        match texture.dimension {
            HalTextureDimension::D1 => 1,
            HalTextureDimension::D2 | HalTextureDimension::D3 => mip(texture.height),
        },
        match texture.dimension {
            HalTextureDimension::D3 => mip(texture.depth_or_array_layers),
            HalTextureDimension::D1 | HalTextureDimension::D2 => 1,
        },
    ))
}

/// Records query-set resolve encode into the command stream.
#[must_use = "query resolve encoding can fail"]
pub(super) fn encode_resolve_query_set(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    resolve: &HalResolveQuerySet,
) -> Result<(), HalError> {
    let HalQuerySet::Metal(query_set) = &resolve.query_set else {
        return Err(buffer_error("query set is not Metal-backed"));
    };
    let HalBuffer::Metal(destination) = &resolve.destination else {
        return Err(buffer_error(
            "query resolve destination is not Metal-backed",
        ));
    };
    let size = u64::from(resolve.query_count)
        .checked_mul(8)
        .ok_or_else(|| buffer_error("query resolve byte count overflows"))?;
    destination.validate_range(resolve.destination_offset, size)?;
    if resolve
        .first_query
        .checked_add(resolve.query_count)
        .is_none_or(|end| end > query_set.count())
    {
        return Err(buffer_error("query resolve range exceeds query count"));
    }
    for &query_index in &resolve.written_queries {
        if query_index < resolve.first_query {
            return Err(buffer_error("written query precedes resolve range"));
        }
        let relative_index = query_index - resolve.first_query;
        if relative_index >= resolve.query_count {
            return Err(buffer_error("written query exceeds resolve range"));
        }
    }
    if size == 0 {
        return Ok(());
    }
    unsafe {
        let destination_buffer = destination.inner()?;
        // MTLBlitCommandEncoder preserves command order here: the zero-fill
        // completes before the overlapping per-query blit copies.
        blit.fillBuffer_range_value(
            destination_buffer,
            NSRange::new(to_ns(resolve.destination_offset)?, to_ns(size)?),
            0,
        );
        for &query_index in &resolve.written_queries {
            let source_offset = u64::from(query_index)
                .checked_mul(8)
                .ok_or_else(|| buffer_error("query resolve source offset overflows"))?;
            let destination_offset = resolve
                .destination_offset
                .checked_add(u64::from(query_index - resolve.first_query) * 8)
                .ok_or_else(|| buffer_error("query resolve destination offset overflows"))?;
            if let Some(sample_buffer) = query_set.sample_buffer() {
                blit.resolveCounters_inRange_destinationBuffer_destinationOffset(
                    sample_buffer,
                    NSRange::new(query_set.sample_index(query_index)?, 1),
                    destination_buffer,
                    to_ns(destination_offset)?,
                );
            } else {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    query_set.buffer()?,
                    to_ns(source_offset)?,
                    destination_buffer,
                    to_ns(destination_offset)?,
                    8,
                );
            }
        }
    }
    Ok(())
}

/// Records encode into the command stream.
pub(super) fn encode_buffer_to_texture(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    copy: &HalBufferTextureCopy,
) -> Result<(), HalError> {
    let HalBuffer::Metal(buffer) = &copy.buffer else {
        return Err(buffer_error("buffer is not Metal-backed"));
    };
    let HalTexture::Metal(texture) = &copy.texture else {
        return Err(texture_error("texture is not Metal-backed"));
    };
    texture.validate_origin_extent(copy.origin, copy.extent)?;
    validate_buffer_texture_range(buffer, copy)?;
    let parts = buffer_texture_copy_parts(texture, buffer.size(), copy)?;
    unsafe {
        for part in parts {
            let (slice, origin) = texture_copy_location(texture.dimension, part.origin, 0)?;
            let option = packed_depth_stencil_blit_option(copy.format, copy.aspect);
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                buffer.inner()?, to_ns(part.offset)?, to_ns(part.bytes_per_row)?, 0,
                to_mtl_size(part.extent)?, texture.inner()?, slice,
                to_ns(u64::from(copy.mip_level))?, origin, option,
            );
        }
    }
    Ok(())
}

/// Records encode into the command stream.
pub(super) fn encode_texture_to_buffer(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    copy: &HalBufferTextureCopy,
) -> Result<(), HalError> {
    let HalBuffer::Metal(buffer) = &copy.buffer else {
        return Err(buffer_error("buffer is not Metal-backed"));
    };
    let HalTexture::Metal(texture) = &copy.texture else {
        return Err(texture_error("texture is not Metal-backed"));
    };
    texture.validate_origin_extent(copy.origin, copy.extent)?;
    validate_buffer_texture_range(buffer, copy)?;
    let parts = buffer_texture_copy_parts(texture, buffer.size(), copy)?;
    unsafe {
        for part in parts {
            let (slice, origin) = texture_copy_location(texture.dimension, part.origin, 0)?;
            let option = packed_depth_stencil_blit_option(copy.format, copy.aspect);
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                texture.inner()?, slice, to_ns(u64::from(copy.mip_level))?, origin,
                to_mtl_size(part.extent)?, buffer.inner()?, to_ns(part.offset)?,
                to_ns(part.bytes_per_row)?, 0, option,
            );
        }
    }
    Ok(())
}

/// Records encode into the command stream.
pub(super) fn encode_texture_to_texture(
    blit: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    copy: &HalTextureCopy,
) -> Result<(), HalError> {
    let HalTexture::Metal(source) = &copy.source else {
        return Err(texture_error("source texture is not Metal-backed"));
    };
    let HalTexture::Metal(destination) = &copy.destination else {
        return Err(texture_error("destination texture is not Metal-backed"));
    };
    source.validate_origin_extent(copy.source_origin, copy.extent)?;
    destination.validate_origin_extent(copy.destination_origin, copy.extent)?;
    let source_extent = clamp_copy_extent(
        source,
        copy.source_mip_level,
        copy.source_origin,
        copy.extent,
    );
    let destination_extent = clamp_copy_extent(
        destination,
        copy.destination_mip_level,
        copy.destination_origin,
        copy.extent,
    );
    if let Some((buffer_layout, size)) =
        texture_copy_staging_layout(source.format, source_extent, destination_extent)?
    {
        let resource = "texture copy staging buffer";
        let alloc_size = checked_buffer_length(&source.device, size, resource)?;
        let buffer = source
            .device
            .newBufferWithLength_options(alloc_size, MTLResourceOptions::StorageModePrivate)
            .ok_or(HalError::OutOfMemory {
                backend: BACKEND,
                resource,
            })?;
        // The command buffer retains resources referenced by its blit encoder.
        let buffer = HalBuffer::Metal(MetalBuffer {
            inner: Some(buffer),
            mapped_ptr: None,
            size,
        });
        let leg = HalBufferTextureCopy {
            buffer,
            buffer_layout,
            texture: copy.source.clone(),
            format: source.format,
            aspect: HalTextureAspect::All,
            mip_level: copy.source_mip_level,
            origin: copy.source_origin,
            extent: source_extent,
        };
        encode_texture_to_buffer(blit, &leg)?;
        return encode_buffer_to_texture(
            blit,
            &HalBufferTextureCopy {
                texture: copy.destination.clone(),
                format: destination.format,
                mip_level: copy.destination_mip_level,
                origin: copy.destination_origin,
                extent: destination_extent,
                ..leg
            },
        );
    }
    let extent = copy.extent;
    unsafe {
        if source.dimension == HalTextureDimension::D3
            && destination.dimension == HalTextureDimension::D3
        {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                source.inner()?,
                0,
                to_ns(u64::from(copy.source_mip_level))?,
                to_mtl_origin(copy.source_origin.x, copy.source_origin.y, copy.source_origin.z)?,
                to_mtl_size(extent)?,
                destination.inner()?,
                0,
                to_ns(u64::from(copy.destination_mip_level))?,
                to_mtl_origin(
                    copy.destination_origin.x,
                    copy.destination_origin.y,
                    copy.destination_origin.z,
                )?,
            );
        } else {
            let size = to_mtl_size(HalExtent3d {
                depth_or_array_layers: 1,
                ..extent
            })?;
            for layer in 0..extent.depth_or_array_layers {
                let (source_slice, source_origin) =
                    texture_copy_location(source.dimension, copy.source_origin, layer)?;
                let (destination_slice, destination_origin) =
                    texture_copy_location(destination.dimension, copy.destination_origin, layer)?;
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    source.inner()?,
                    source_slice,
                    to_ns(u64::from(copy.source_mip_level))?,
                    source_origin,
                    size,
                    destination.inner()?,
                    destination_slice,
                    to_ns(u64::from(copy.destination_mip_level))?,
                    destination_origin,
                );
            }
        }
    }
    Ok(())
}

// Both legs use the same physical block layout, but their logical sizes must
// independently reach the mip edge. A single texture blit cannot express that.
fn texture_copy_staging_layout(
    format: HalTextureFormat,
    source: HalExtent3d,
    destination: HalExtent3d,
) -> Result<Option<(crate::HalBufferTextureLayout, u64)>, HalError> {
    let Some((block_bytes, block_width, block_height)) = format.compressed_block_info() else {
        return Ok(None);
    };
    if source.width == destination.width && source.height == destination.height {
        return Ok(None);
    }
    let bytes_per_row = source
        .width
        .max(destination.width)
        .div_ceil(block_width)
        .checked_mul(block_bytes)
        .ok_or_else(|| buffer_error("staging row size overflows"))?;
    let rows_per_image = source.height.max(destination.height).div_ceil(block_height);
    let size = u64::from(bytes_per_row)
        .checked_mul(u64::from(rows_per_image))
        .and_then(|size| size.checked_mul(u64::from(source.depth_or_array_layers)))
        .ok_or_else(|| buffer_error("staging buffer size overflows"))?;
    Ok(Some((
        crate::HalBufferTextureLayout {
            offset: 0,
            bytes_per_row,
            rows_per_image,
        },
        size,
    )))
}

// Only buffer copies clamp padded compressed blocks (Dawn UtilsMetal.mm).
fn clamp_copy_extent(
    texture: &MetalTexture,
    mip: u32,
    origin: crate::HalOrigin3d,
    extent: HalExtent3d,
) -> HalExtent3d {
    metal_copy_extent(
        texture.format,
        [texture.width, texture.height],
        mip,
        origin,
        extent,
        true,
    )
}

fn metal_copy_extent(
    format: HalTextureFormat,
    size: [u32; 2],
    mip: u32,
    origin: crate::HalOrigin3d,
    mut extent: HalExtent3d,
    buffer_copy: bool,
) -> HalExtent3d {
    if buffer_copy && format.compressed_block_info().is_some() {
        extent.width = extent.width.min(
            size[0]
                .checked_shr(mip)
                .unwrap_or(0)
                .max(1)
                .saturating_sub(origin.x),
        );
        extent.height = extent.height.min(
            size[1]
                .checked_shr(mip)
                .unwrap_or(0)
                .max(1)
                .saturating_sub(origin.y),
        );
    }
    extent
}

#[derive(Debug)]
struct BufferTextureCopyPart {
    offset: u64,
    bytes_per_row: u64,
    origin: crate::HalOrigin3d,
    extent: HalExtent3d,
}

// Each part copies one image, so Metal's bytesPerImage is zero. Split wide
// strides and tightly sized final images as in ComputeTextureBufferCopySplit.
fn buffer_texture_copy_parts(
    texture: &MetalTexture,
    buffer_size: u64,
    copy: &HalBufferTextureCopy,
) -> Result<Vec<BufferTextureCopyPart>, HalError> {
    let extent = clamp_copy_extent(texture, copy.mip_level, copy.origin, copy.extent);
    let block =
        copy.format
            .compressed_block_info()
            .unwrap_or((texture_bytes_per_pixel(copy)?, 1, 1));
    compute_buffer_texture_copy_parts(
        texture.dimension,
        extent,
        copy.origin,
        copy.buffer_layout,
        block,
        buffer_size,
    )
}

fn compute_buffer_texture_copy_parts(
    dimension: HalTextureDimension,
    extent: HalExtent3d,
    origin: crate::HalOrigin3d,
    layout: crate::HalBufferTextureLayout,
    (block_bytes, block_width, block_height): (u32, u32, u32),
    buffer_size: u64,
) -> Result<Vec<BufferTextureCopyPart>, HalError> {
    let row_bytes = u64::from(extent.width.div_ceil(block_width)) * u64::from(block_bytes);
    let row_stride = u64::from(layout.bytes_per_row);
    let image_stride = row_stride * u64::from(layout.rows_per_image);
    let rows = extent.height.div_ceil(block_height);
    let max_row = u64::from(if dimension == HalTextureDimension::D3 {
        2048u32
    } else {
        16384u32
    }) * u64::from(block_bytes);
    let mut parts = Vec::new();
    for image in 0..extent.depth_or_array_layers {
        let offset = layout
            .offset
            .checked_add(
                u64::from(image)
                    .checked_mul(image_stride)
                    .ok_or_else(|| buffer_error("image offset overflows"))?,
            )
            .ok_or_else(|| buffer_error("image offset overflows"))?;
        let remaining = buffer_size.saturating_sub(offset);
        let split_last = remaining < row_stride * u64::from(rows);
        let mut row = 0;
        while row < rows {
            let count = if row_stride > max_row || (split_last && row == rows - 1) {
                1
            } else if split_last {
                rows - row - 1
            } else {
                rows - row
            };
            let y = row * block_height;
            parts.push(BufferTextureCopyPart {
                offset: offset
                    .checked_add(u64::from(row) * row_stride)
                    .ok_or_else(|| buffer_error("row offset overflows"))?,
                // A single-row part needs only its data bytes, including when
                // a wide stride and a tightly sized last row occur together.
                bytes_per_row: if count == 1 { row_bytes } else { row_stride },
                origin: crate::HalOrigin3d {
                    x: origin.x,
                    y: origin.y + y,
                    z: origin.z + image,
                },
                extent: HalExtent3d {
                    width: extent.width,
                    height: (count * block_height).min(extent.height - y),
                    depth_or_array_layers: 1,
                },
            });
            row += count;
        }
    }
    Ok(parts)
}

// Metal addresses array layers with source/destinationSlice, but volume planes
// with origin.z. Mixed 2D/3D copies must use one depth-1 blit per plane (Dawn).
fn texture_copy_location(
    dimension: HalTextureDimension,
    origin: crate::HalOrigin3d,
    layer: u32,
) -> Result<(usize, MTLOrigin), HalError> {
    let z = origin
        .z
        .checked_add(layer)
        .ok_or_else(|| texture_error("texture copy z range overflows"))?;
    if dimension == HalTextureDimension::D3 {
        Ok((0, to_mtl_origin(origin.x, origin.y, z)?))
    } else {
        Ok((to_ns(u64::from(z))?, to_mtl_origin(origin.x, origin.y, 0)?))
    }
}

/// Returns the `MTLBlitOption` needed to extract a single plane of a *packed*
/// depth+stencil texture in a buffer⇄texture copy. Single-aspect formats (pure
/// depth, pure stencil, colour) need no option — Metal copies their only plane.
fn packed_depth_stencil_blit_option(
    format: HalTextureFormat,
    aspect: HalTextureAspect,
) -> MTLBlitOption {
    if format_has_depth_aspect(format) && format_has_stencil_aspect(format) {
        match aspect {
            HalTextureAspect::DepthOnly => MTLBlitOption::DepthFromDepthStencil,
            HalTextureAspect::StencilOnly => MTLBlitOption::StencilFromDepthStencil,
            HalTextureAspect::All => MTLBlitOption::empty(),
        }
    } else {
        MTLBlitOption::empty()
    }
}

fn layer_buffer_offset(
    base_offset: u64,
    bytes_per_image: usize,
    layer: u32,
) -> Result<usize, HalError> {
    let bytes_per_image = u64::try_from(bytes_per_image)
        .map_err(|_| buffer_error("buffer texture image is too large"))?;
    let offset = u64::from(layer)
        .checked_mul(bytes_per_image)
        .and_then(|offset| base_offset.checked_add(offset))
        .ok_or_else(|| buffer_error("buffer texture image offset overflows"))?;
    to_ns(offset)
}

/// Sample-buffer indices for a pass's optional timestamp writes.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PassTimestampSampleIndices {
    beginning: usize,
    end: usize,
}

impl PassTimestampSampleIndices {
    fn new(
        writes: &HalPassTimestampWrites,
        sample_index: impl Fn(u32) -> Result<usize, HalError>,
    ) -> Result<Self, HalError> {
        let index = |index: Option<u32>| index.map_or(Ok(MTLCounterDontSample), &sample_index);
        Ok(Self {
            beginning: index(writes.beginning_index)?,
            end: index(writes.end_index)?,
        })
    }

    /// Returns the start and end sample indices for compute descriptors.
    fn encoder_boundaries(&self) -> [usize; 2] {
        [self.beginning, self.end]
    }

    /// Maps a lone sample to the start of the mock blit for an empty compute pass.
    pub(super) fn mock_blit_boundaries(&self) -> [usize; 2] {
        if self.beginning == MTLCounterDontSample {
            // An end-only blit after a copy or clear fails on the M2 (Block 102).
            [self.end, MTLCounterDontSample]
        } else {
            self.encoder_boundaries()
        }
    }

    fn render_stages(&self) -> [usize; 4] {
        [
            self.beginning,
            MTLCounterDontSample,
            MTLCounterDontSample,
            self.end,
        ]
    }
}

/// Gets the pass's Metal sample buffer and validates its timestamp indices.
pub(super) fn pass_timestamp_samples(
    writes: &HalPassTimestampWrites,
) -> Result<
    (
        &ProtocolObject<dyn MTLCounterSampleBuffer>,
        PassTimestampSampleIndices,
    ),
    HalError,
> {
    let HalQuerySet::Metal(query_set) = &writes.query_set else {
        return Err(buffer_error("query set is not Metal-backed"));
    };
    let sample_buffer = query_set
        .sample_buffer()
        .ok_or_else(|| buffer_error("query set is not a timestamp set"))?;
    let indices = PassTimestampSampleIndices::new(writes, |index| {
        if index >= query_set.count() {
            return Err(buffer_error("timestamp query index exceeds query count"));
        }
        query_set.sample_index(index)
    })?;
    Ok((sample_buffer, indices))
}

/// Creates a serial compute pass descriptor with its timestamp sample attachment.
pub(super) fn compute_pass_timestamp_descriptor(
    writes: &HalPassTimestampWrites,
) -> Result<Retained<MTLComputePassDescriptor>, HalError> {
    let (buffer, indices) = pass_timestamp_samples(writes)?;
    let descriptor = MTLComputePassDescriptor::computePassDescriptor();
    descriptor.setDispatchType(MTLDispatchType::Serial);
    // SAFETY: Compute pass descriptors provide attachment slot zero.
    let attachment = unsafe {
        descriptor
            .sampleBufferAttachments()
            .objectAtIndexedSubscript(0)
    };
    attachment.setSampleBuffer(Some(buffer));
    let [start, end] = indices.encoder_boundaries();
    // SAFETY: Each index is within the query set's sample range or disables sampling.
    unsafe {
        attachment.setStartOfEncoderSampleIndex(start);
        attachment.setEndOfEncoderSampleIndex(end);
    }
    Ok(descriptor)
}

/// Records one compute dispatch and its state.
pub(super) fn encode_compute_pass(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pass: &HalComputePass,
) -> Result<(), HalError> {
    let crate::HalComputePipeline::Metal(pipeline) = &pass.pipeline else {
        return Err(shader_error(
            "compute pipeline is not Metal-backed".to_owned(),
        ));
    };
    encoder.setComputePipelineState(&pipeline.inner);
    // Allocate threadgroup (workgroup) memory slots required by var<workgroup>
    // globals emitted by Tint as [[threadgroup(N)]] arguments. Metal requires
    // each slot to be explicitly sized before dispatch; without this every slot
    // reads as zero. Mirrors wgpu-hal/src/metal/command.rs set_compute_pipeline
    // (lines 1756-1773). The sizes are already rounded to a multiple of 16 by
    // collect_workgroup_memory_sizes in yawgpu-core.
    for (index, &size) in pipeline.workgroup_memory_sizes.iter().enumerate() {
        unsafe {
            encoder.setThreadgroupMemoryLength_atIndex(size as usize, index);
        }
    }
    for binding in &pass.bind_buffers {
        encode_compute_buffer(encoder, binding)?;
    }
    for binding in &pass.bind_textures {
        encode_compute_texture(encoder, binding)?;
    }
    for binding in &pass.bind_external_textures {
        encode_compute_external_texture(encoder, binding)?;
    }
    for binding in &pass.bind_samplers {
        encode_compute_sampler(encoder, binding)?;
    }
    // Must stay the last binding written (Block 118 R7a). The immediate slot
    // chooser only sees resources this entry point references, but every layout
    // entry is bound above, so an unreferenced external texture's params buffer
    // can share the block's slot.
    encode_compute_immediates(encoder, pipeline, &pass.immediate_data, &pass.bind_buffers)?;
    match &pass.dispatch {
        HalComputeDispatch::Direct { workgroups } => {
            // WebGPU: a dispatch with any zero workgroup count does nothing,
            // so skip the API call. Indirect dispatches cannot be pre-checked
            // CPU-side and are left as-is.
            if workgroups.0 != 0 && workgroups.1 != 0 && workgroups.2 != 0 {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    to_mtl_dispatch_size(*workgroups)?,
                    to_mtl_workgroup_size(pipeline.workgroup_size)?,
                );
            }
        }
        HalComputeDispatch::Indirect { buffer } => {
            let HalBuffer::Metal(indirect_buffer) = &buffer.buffer else {
                return Err(buffer_error("compute indirect buffer is not Metal-backed"));
            };
            unsafe {
                encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    indirect_buffer.inner()?,
                    to_ns(buffer.offset)?,
                    to_mtl_workgroup_size(pipeline.workgroup_size)?,
                );
            }
        }
    }
    Ok(())
}

/// Composes the Metal immediate block for one shader stage, the single path
/// every encoder delivers through. The layout is `ImmediatesLayoutMTL.h` with
/// the buffer sizes appended (Dawn's `ImmediateTracker::Apply`):
///
/// - user bytes at `[0, immediates.user_size)`, via the backend-shared
///   [`crate::immediates::compose_immediates_block`];
/// - the frag-depth clamp range at `immediates.frag_depth_clamp_offset` when
///   present, from the pass viewport, defaulting to the full `[0.0, 1.0]`;
/// - the non-constant-zero word, which stays 0 because the block starts
///   zero-filled and nothing writes it;
/// - `sizes` at `immediates.buffer_sizes_offset` when present.
fn compose_metal_immediates_block(
    user_data: &[u8],
    immediates: HalMslImmediates,
    viewport: Option<HalViewport>,
    sizes: &[u32],
) -> Result<Vec<u8>, HalError> {
    let range = viewport.map_or([0.0f32, 1.0], |viewport| {
        [viewport.min_depth, viewport.max_depth]
    });
    let mut block = crate::immediates::compose_immediates_block(
        user_data,
        immediates.user_size,
        immediates.block_size,
        immediates.frag_depth_clamp_offset,
        range,
    );
    if let Some(offset) = immediates.buffer_sizes_offset {
        let offset = offset as usize;
        let end = sizes
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .and_then(|len| len.checked_add(offset))
            .ok_or_else(|| buffer_error("MSL buffer sizes length overflows"))?;
        let target = block
            .get_mut(offset..end)
            .ok_or_else(|| buffer_error("MSL buffer sizes exceed the immediate block"))?;
        for (bytes, size) in target.as_chunks_mut::<4>().0.iter_mut().zip(sizes) {
            *bytes = size.to_ne_bytes();
        }
    }
    Ok(block)
}

fn encode_compute_immediates(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MetalComputePipeline,
    immediate_data: &[u8],
    buffers: &[HalBoundBuffer],
) -> Result<(), HalError> {
    let Some(immediates) = pipeline.immediates else {
        return Ok(());
    };
    let sizes = msl_buffer_sizes(&pipeline.buffer_size_bindings, buffers)?;
    let block = compose_metal_immediates_block(immediate_data, immediates, None, &sizes)?;
    unsafe {
        encoder.setBytes_length_atIndex(
            NonNull::new(block.as_ptr().cast_mut().cast())
                .ok_or_else(|| buffer_error("compute immediates block data is missing"))?,
            block.len(),
            to_ns(u64::from(immediates.slot))?,
        );
    }
    Ok(())
}

fn encode_compute_texture(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    binding: &HalBoundTexture,
) -> Result<(), HalError> {
    let HalTexture::Metal(texture) = &binding.texture else {
        return Err(texture_error("compute texture is not Metal-backed"));
    };
    let view = metal_texture_view(texture, binding)?;
    unsafe {
        encoder.setTexture_atIndex(Some(view.as_ref()), to_ns(u64::from(binding.metal_index))?);
    }
    Ok(())
}

fn encode_compute_sampler(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    binding: &HalBoundSampler,
) -> Result<(), HalError> {
    let sampler = metal_bound_sampler(binding, "compute sampler is not Metal-backed")?;
    unsafe {
        encoder.setSamplerState_atIndex(Some(sampler), to_ns(u64::from(binding.metal_index))?);
    }
    Ok(())
}

fn encode_compute_external_texture(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    binding: &HalBoundExternalTexture,
) -> Result<(), HalError> {
    let HalTexture::Metal(plane0) = &binding.plane0.texture else {
        return Err(texture_error(
            "compute external texture plane0 is not Metal-backed",
        ));
    };
    let HalTexture::Metal(plane1) = &binding.plane1.texture else {
        return Err(texture_error(
            "compute external texture plane1 is not Metal-backed",
        ));
    };
    let same_view = texture_views_match(
        std::ptr::from_ref(plane0.inner()?).cast(),
        &binding.plane0,
        std::ptr::from_ref(plane1.inner()?).cast(),
        &binding.plane1,
    );
    let plane0 = metal_texture_view(plane0, &binding.plane0)?;
    let plane1 = if same_view {
        plane0.clone()
    } else {
        metal_texture_view(plane1, &binding.plane1)?
    };
    let HalBuffer::Metal(params) = &binding.params else {
        return Err(buffer_error(
            "compute external texture params buffer is not Metal-backed",
        ));
    };
    if binding.params_offset > params.size() {
        return Err(buffer_error(
            "compute external texture params offset exceeds buffer size",
        ));
    }
    unsafe {
        encoder.setTexture_atIndex(Some(&plane0), to_ns(u64::from(binding.plane0.metal_index))?);
        encoder.setTexture_atIndex(Some(&plane1), to_ns(u64::from(binding.plane1.metal_index))?);
        encoder.setBuffer_offset_atIndex(
            Some(params.inner()?),
            to_ns(binding.params_offset)?,
            to_ns(u64::from(binding.params_metal_index))?,
        );
    }
    Ok(())
}

fn metal_bound_buffer<'a>(
    binding: &'a HalBoundBuffer,
    backend_error: &'static str,
    offset_error: &'static str,
) -> Result<(&'a ProtocolObject<dyn MTLBufferTrait>, usize), HalError> {
    let HalBuffer::Metal(buffer) = &binding.buffer else {
        return Err(buffer_error(backend_error));
    };
    if binding.offset > buffer.size() {
        return Err(buffer_error(offset_error));
    }
    Ok((buffer.inner()?, to_ns(binding.offset)?))
}

fn metal_bound_sampler<'a>(
    binding: &'a HalBoundSampler,
    backend_error: &'static str,
) -> Result<&'a ProtocolObject<dyn MTLSamplerState>, HalError> {
    let HalSampler::Metal(sampler) = &binding.sampler else {
        return Err(texture_error(backend_error));
    };
    Ok(&sampler._inner)
}

fn encode_compute_buffer(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    binding: &HalBoundBuffer,
) -> Result<(), HalError> {
    let (buffer, offset) = metal_bound_buffer(
        binding,
        "compute buffer is not Metal-backed",
        "compute buffer offset exceeds buffer size",
    )?;
    unsafe {
        encoder.setBuffer_offset_atIndex(
            Some(buffer),
            offset,
            to_ns(u64::from(binding.metal_index))?,
        );
    }
    Ok(())
}

fn per_stage_slots(vertex: Option<u32>, fragment: Option<u32>) -> (Option<usize>, Option<usize>) {
    (
        vertex.map(|slot| slot as usize),
        fragment.map(|slot| slot as usize),
    )
}

/// Collects storage-buffer sizes in binding order. Each entry is one `u32` of
/// the immediate block's `array<u32, N>`.
fn msl_buffer_sizes(
    size_bindings: &[HalMslBufferSizeBinding],
    buffers: &[HalBoundBuffer],
) -> Result<Vec<u32>, HalError> {
    size_bindings
        .iter()
        .map(|size_binding| {
            let Some(bound) = buffers.iter().find(|bound| {
                bound.group == size_binding.group && bound.binding == size_binding.binding
            }) else {
                return Ok(0);
            };
            let size = bound_buffer_size(bound)?;
            msl_buffer_size_u32(size)
        })
        .collect()
}

fn msl_buffer_size_u32(size: u64) -> Result<u32, HalError> {
    u32::try_from(size).map_err(|_| buffer_error("MSL buffer size exceeds u32"))
}

fn bound_buffer_size(bound: &HalBoundBuffer) -> Result<u64, HalError> {
    let HalBuffer::Metal(buffer) = &bound.buffer else {
        return Err(buffer_error("MSL buffer-size binding is not Metal-backed"));
    };
    if bound.offset > buffer.size() {
        return Err(buffer_error(
            "MSL buffer-size binding offset exceeds buffer size",
        ));
    }
    if bound.size == u64::MAX {
        buffer
            .size()
            .checked_sub(bound.offset)
            .ok_or_else(|| buffer_error("MSL buffer-size binding range exceeds buffer size"))
    } else {
        Ok(bound.size)
    }
}

fn render_pass_command_stream_descriptor(
    pass: &HalRenderPassCommandStream,
    stage_boundary_sampling: bool,
) -> Result<Retained<MTLRenderPassDescriptor>, HalError> {
    let descriptor =
        render_pass_descriptor_parts(&pass.color_targets, pass.depth_stencil_attachment.as_ref())?;
    if let Some(writes) = pass
        .timestamp_writes
        .as_ref()
        .filter(|_| stage_boundary_sampling)
    {
        let (buffer, indices) = pass_timestamp_samples(writes)?;
        // SAFETY: Render pass descriptors provide attachment slot zero.
        let attachment = unsafe {
            descriptor
                .sampleBufferAttachments()
                .objectAtIndexedSubscript(0)
        };
        attachment.setSampleBuffer(Some(buffer));
        let [start_vertex, end_vertex, start_fragment, end_fragment] = indices.render_stages();
        // SAFETY: Each index is within the query set's sample range or disables sampling.
        unsafe {
            attachment.setStartOfVertexSampleIndex(start_vertex);
            attachment.setEndOfVertexSampleIndex(end_vertex);
            attachment.setStartOfFragmentSampleIndex(start_fragment);
            attachment.setEndOfFragmentSampleIndex(end_fragment);
        }
    }
    Ok(descriptor)
}

fn render_pass_descriptor_parts(
    color_targets: &[Option<crate::HalRenderColorTarget>],
    depth_stencil_attachment: Option<&crate::HalRenderDepthStencilAttachment>,
) -> Result<Retained<MTLRenderPassDescriptor>, HalError> {
    let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
    for (index, color_target) in color_targets.iter().enumerate() {
        let Some(color_target) = color_target else {
            continue;
        };
        set_render_color_target(&descriptor, index, color_target)?;
    }
    if let Some(depth_stencil) = depth_stencil_attachment {
        let HalTexture::Metal(texture) = &depth_stencil.texture else {
            return Err(texture_error(
                "depth-stencil attachment is not Metal-backed",
            ));
        };
        if format_has_depth_aspect(depth_stencil.format) {
            let depth_attachment = descriptor.depthAttachment();
            depth_attachment.setTexture(Some(texture.inner()?));
            depth_attachment.setLevel(to_ns(u64::from(depth_stencil.mip_level))?);
            depth_attachment.setSlice(to_ns(u64::from(depth_stencil.array_layer))?);
            depth_attachment.setLoadAction(mtl_load_action(depth_stencil.depth_load_op));
            depth_attachment.setStoreAction(mtl_store_action(depth_stencil.depth_store));
            depth_attachment.setClearDepth(f64::from(depth_stencil.depth_clear_value));
        }
        if format_has_stencil_aspect(depth_stencil.format) {
            let stencil_attachment = descriptor.stencilAttachment();
            stencil_attachment.setTexture(Some(texture.inner()?));
            stencil_attachment.setLevel(to_ns(u64::from(depth_stencil.mip_level))?);
            stencil_attachment.setSlice(to_ns(u64::from(depth_stencil.array_layer))?);
            stencil_attachment.setLoadAction(mtl_load_action(depth_stencil.stencil_load_op));
            stencil_attachment.setStoreAction(mtl_store_action(depth_stencil.stencil_store));
            stencil_attachment.setClearStencil(depth_stencil.stencil_clear_value);
        }
    }
    Ok(descriptor)
}

// A format-only view preserves the original mip and slice numbering. Metal's
// attachment descriptor retains the view after this function returns.
fn attachment_format_view(
    texture: &MetalTexture,
    view_format: HalTextureFormat,
) -> Result<Option<Retained<ProtocolObject<dyn MTLTextureTrait>>>, HalError> {
    match attachment_view_pixel_format(texture.format, view_format)? {
        None => Ok(None),
        Some(format) => texture
            .inner()?
            .newTextureViewWithPixelFormat(format)
            .map(Some)
            .ok_or_else(|| texture_error("attachment texture view allocation failed")),
    }
}

fn attachment_view_pixel_format(
    texture_format: HalTextureFormat,
    view_format: HalTextureFormat,
) -> Result<Option<MTLPixelFormat>, HalError> {
    if texture_format == view_format {
        Ok(None)
    } else {
        Ok(Some(map_texture_format(view_format)?.0))
    }
}

fn set_render_color_target(
    descriptor: &MTLRenderPassDescriptor,
    index: usize,
    color_target: &crate::HalRenderColorTarget,
) -> Result<(), HalError> {
    let HalTexture::Metal(texture) = &color_target.texture else {
        return Err(texture_error("render target is not Metal-backed"));
    };
    let color_attachments = descriptor.colorAttachments();
    let color = unsafe { color_attachments.objectAtIndexedSubscript(to_ns(index as u64)?) };
    let view = attachment_format_view(texture, color_target.view_format)?;
    color.setTexture(Some(view.as_deref().unwrap_or(texture.inner()?)));
    color.setLevel(to_ns(u64::from(color_target.mip_level))?);
    if texture.dimension == HalTextureDimension::D3 {
        color.setSlice(0);
        color.setDepthPlane(to_ns(u64::from(color_target.depth_slice))?);
    } else {
        color.setSlice(to_ns(u64::from(color_target.array_layer))?);
        color.setDepthPlane(0);
    }
    color.setLoadAction(mtl_load_action(color_target.load_op));
    if let Some(resolve_target) = &color_target.resolve_target {
        let HalTexture::Metal(resolve_texture) = resolve_target else {
            return Err(texture_error("resolve target is not Metal-backed"));
        };
        let resolve_view = attachment_format_view(
            resolve_texture,
            color_target
                .resolve_view_format
                .unwrap_or(resolve_texture.format),
        )?;
        color.setResolveTexture(Some(
            resolve_view.as_deref().unwrap_or(resolve_texture.inner()?),
        ));
        color.setResolveLevel(to_ns(u64::from(color_target.resolve_mip_level))?);
        color.setResolveSlice(to_ns(u64::from(color_target.resolve_array_layer))?);
        color.setStoreAction(if color_target.store {
            MTLStoreAction::StoreAndMultisampleResolve
        } else {
            MTLStoreAction::MultisampleResolve
        });
    } else {
        color.setStoreAction(mtl_store_action(color_target.store));
    }
    let [r, g, b, a] = color_target.clear_color;
    color.setClearColor(MTLClearColor {
        red: r,
        green: g,
        blue: b,
        alpha: a,
    });
    Ok(())
}

fn mtl_load_action(load_op: HalRenderLoadOp) -> MTLLoadAction {
    match load_op {
        HalRenderLoadOp::Load => MTLLoadAction::Load,
        HalRenderLoadOp::Clear => MTLLoadAction::Clear,
    }
}

fn mtl_store_action(store: bool) -> MTLStoreAction {
    if store {
        MTLStoreAction::Store
    } else {
        MTLStoreAction::DontCare
    }
}

/// Returns subpass render pass descriptor.
#[cfg(feature = "tiled")]
pub(super) fn subpass_render_pass_descriptor(
    pass: &HalSubpassRenderPassCommand,
) -> Result<Retained<MTLRenderPassDescriptor>, HalError> {
    // HalSubpassRenderPassCommand has no occlusion query set.
    let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
    if pass.layout.subpasses.is_empty() {
        return Err(texture_error(
            "subpass render pass requires at least one subpass",
        ));
    }
    for attachment_index in subpass_color_attachment_indices(pass) {
        let binding = pass
            .color_attachments
            .get(attachment_index as usize)
            .ok_or_else(|| texture_error("subpass color attachment binding missing"))?;
        let target = subpass_color_target(binding);
        set_render_color_target(&descriptor, attachment_index as usize, &target)?;
    }
    if let Some(layout_depth_stencil) = &pass.layout.depth_stencil_attachment {
        let uses_depth_stencil = pass
            .layout
            .subpasses
            .iter()
            .any(|subpass| subpass.uses_depth_stencil);
        if uses_depth_stencil {
            if let Some(depth) = &pass.depth_stencil_attachment {
                let format = layout_depth_stencil.format;
                let HalSubpassAttachmentResource::Persistent {
                    mip_level,
                    array_layer,
                    view_format,
                    ..
                } = &depth.resource;
                let metal = subpass_attachment_texture(&depth.resource)?;
                let format_view = attachment_format_view(metal, *view_format)?;
                let texture = format_view.as_deref().unwrap_or(metal.inner()?);
                if format_has_depth_aspect(format) {
                    let depth_attachment = descriptor.depthAttachment();
                    depth_attachment.setTexture(Some(texture));
                    depth_attachment.setLevel(to_ns(u64::from(*mip_level))?);
                    depth_attachment.setSlice(to_ns(u64::from(*array_layer))?);
                    depth_attachment.setLoadAction(mtl_load_action(depth.depth_load_op));
                    depth_attachment.setStoreAction(mtl_store_action(depth.depth_store));
                    depth_attachment.setClearDepth(f64::from(depth.depth_clear_value));
                }
                if format_has_stencil_aspect(format) {
                    let stencil_attachment = descriptor.stencilAttachment();
                    stencil_attachment.setTexture(Some(texture));
                    stencil_attachment.setLevel(to_ns(u64::from(*mip_level))?);
                    stencil_attachment.setSlice(to_ns(u64::from(*array_layer))?);
                    stencil_attachment.setLoadAction(mtl_load_action(depth.stencil_load_op));
                    stencil_attachment.setStoreAction(mtl_store_action(depth.stencil_store));
                    stencil_attachment.setClearStencil(depth.stencil_clear_value);
                }
            }
        }
    }
    Ok(descriptor)
}

#[cfg(feature = "tiled")]
fn subpass_color_target(binding: &crate::HalSubpassColorAttachment) -> crate::HalRenderColorTarget {
    let HalSubpassAttachmentResource::Persistent {
        texture,
        view_format,
        mip_level,
        array_layer,
        resolve_target,
        resolve_view_format,
        resolve_mip_level,
        resolve_array_layer,
    } = &binding.resource;
    crate::HalRenderColorTarget {
        texture: texture.clone(),
        view_format: *view_format,
        resolve_target: resolve_target.clone(),
        resolve_view_format: *resolve_view_format,
        mip_level: *mip_level,
        array_layer: *array_layer,
        depth_slice: 0,
        resolve_mip_level: *resolve_mip_level,
        resolve_array_layer: *resolve_array_layer,
        load_op: binding.load_op,
        store: binding.store,
        clear_color: binding.clear_color,
    }
}

#[cfg(feature = "tiled")]
fn subpass_color_attachment_indices(pass: &HalSubpassRenderPassCommand) -> Vec<u32> {
    let mut indices = pass
        .layout
        .subpasses
        .iter()
        .flat_map(|subpass| subpass.color_attachment_indices.iter().copied())
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices.dedup();
    indices
}

#[cfg(feature = "tiled")]
fn subpass_attachment_texture(
    resource: &HalSubpassAttachmentResource,
) -> Result<&MetalTexture, HalError> {
    #[allow(unreachable_patterns)]
    match resource {
        HalSubpassAttachmentResource::Persistent {
            texture,
            resolve_target,
            ..
        } => {
            if resolve_target.is_some() {
                return Err(texture_error(
                    "depth-stencil subpass resolve is unsupported",
                ));
            }
            let HalTexture::Metal(texture) = texture else {
                return Err(texture_error("subpass attachment is not Metal-backed"));
            };
            Ok(texture)
        }
        _ => Err(texture_error(
            "transient subpass attachments not yet supported",
        )),
    }
}

const OCCLUSION_RESULT_SIZE: usize = 8;

/// Scratch slot and copy-back action for one query index in a render pass.
/// Validation forbids repeated begins for an index. If repeated, the first slot is kept and the last pair's draw state wins.
struct OcclusionQuerySlot {
    scratch_index: usize,
    /// None until a begin/end pair completes. A draw-free pair requires a zero fill.
    completed_with_draw: Option<bool>,
}

/// Encodes the render pass and writes its completed occlusion results back to the query set.
pub(super) fn encode_render_pass_command_stream(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    pass: &HalRenderPassCommandStream,
    stage_boundary_sampling: bool,
) -> Result<(), HalError> {
    let descriptor = render_pass_command_stream_descriptor(pass, stage_boundary_sampling)?;
    let mut slots = BTreeMap::new();
    let occlusion_buffers = match &pass.occlusion_query_set {
        Some(HalQuerySet::Metal(query_set)) => {
            let destination = query_set.buffer()?;
            slots = occlusion_query_slots(&pass.commands);
            if let Some((&last_index, _)) = slots.last_key_value() {
                if last_index >= query_set.count() {
                    return Err(buffer_error("occlusion query index exceeds query count"));
                }
                let size = slots
                    .len()
                    .max(1)
                    .checked_mul(OCCLUSION_RESULT_SIZE)
                    .ok_or_else(|| buffer_error("occlusion scratch buffer size overflows"))?;
                // Metal can overwrite every slot up to the highest offset used in a pass.
                // The queue creates this command buffer with commandBuffer (retained
                // references), so it keeps the scratch alive until GPU completion.
                let device = command_buffer.device();
                let resource = "occlusion scratch visibility buffer";
                let alloc_size = checked_buffer_length(&device, size as u64, resource)?;
                let scratch = device
                    .newBufferWithLength_options(alloc_size, MTLResourceOptions::StorageModePrivate)
                    .ok_or(HalError::OutOfMemory {
                        backend: BACKEND,
                        resource,
                    })?;
                descriptor.setVisibilityResultBuffer(Some(&scratch));
                Some((scratch, destination))
            } else {
                None
            }
        }
        Some(_) => return Err(buffer_error("occlusion query set is not Metal-backed")),
        None => None,
    };
    let encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&descriptor)
        .ok_or_else(|| HalError::QueueSubmissionFailed {
            backend: BACKEND,
            message: "render command encoder creation returned nil".to_owned(),
        })?;
    let mut state = MetalRenderStreamState::default();
    let result = encode_metal_render_commands(&encoder, &pass.commands, &mut state, &slots);
    encoder.endEncoding();
    result?;
    if let Some((scratch, destination)) = occlusion_buffers {
        encode_occlusion_query_results(command_buffer, &scratch, destination, &slots)?;
    }
    Ok(())
}

/// Copies drawn results and zero-fills draw-free results after the render encoder ends.
fn encode_occlusion_query_results(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    scratch: &ProtocolObject<dyn MTLBufferTrait>,
    destination: &ProtocolObject<dyn MTLBufferTrait>,
    slots: &BTreeMap<u32, OcclusionQuerySlot>,
) -> Result<(), HalError> {
    let blit =
        command_buffer
            .blitCommandEncoder()
            .ok_or_else(|| HalError::QueueSubmissionFailed {
                backend: BACKEND,
                message: "occlusion query result blit encoder creation returned nil".to_owned(),
            })?;
    let result = slots.iter().try_for_each(|(&index, slot)| {
        let Some(did_draw) = slot.completed_with_draw else {
            return Ok(());
        };
        let destination_offset = to_ns(u64::from(index) * OCCLUSION_RESULT_SIZE as u64)?;
        if did_draw {
            // SAFETY: Scratch slots fit the allocated buffer and each query index
            // is within the destination set's bounds.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    scratch,
                    slot.scratch_index * OCCLUSION_RESULT_SIZE,
                    destination,
                    destination_offset,
                    OCCLUSION_RESULT_SIZE,
                );
            }
        } else {
            blit.fillBuffer_range_value(
                destination,
                NSRange::new(destination_offset, OCCLUSION_RESULT_SIZE),
                0,
            );
        }
        Ok(())
    });
    blit.endEncoding();
    result
}

/// Assigns dense slots in first-begin order and records which completed queries drew.
fn occlusion_query_slots(commands: &[HalRenderPassCommand]) -> BTreeMap<u32, OcclusionQuerySlot> {
    let mut active = None;
    let mut slots = BTreeMap::new();
    for command in commands {
        match command {
            HalRenderPassCommand::BeginOcclusionQuery { index } => {
                let scratch_index = slots.len();
                slots.entry(*index).or_insert(OcclusionQuerySlot {
                    scratch_index,
                    completed_with_draw: None,
                });
                active = Some((*index, false));
            }
            HalRenderPassCommand::EndOcclusionQuery => {
                let Some((index, did_draw)) = active.take() else {
                    continue;
                };
                if let Some(slot) = slots.get_mut(&index) {
                    slot.completed_with_draw = Some(did_draw);
                }
            }
            _ => {
                if let Some((_, did_draw)) = &mut active {
                    *did_draw = *did_draw || render_command_draws(command);
                }
            }
        }
    }
    slots
}

/// Checks whether a command counts as an occlusion query draw, including bundle replay.
fn render_command_draws(command: &HalRenderPassCommand) -> bool {
    match command {
        HalRenderPassCommand::Draw { instance_count, .. } => *instance_count != 0,
        HalRenderPassCommand::DrawIndexed {
            index_count,
            instance_count,
            ..
        } => *index_count != 0 && *instance_count != 0,
        HalRenderPassCommand::DrawIndirect { .. }
        | HalRenderPassCommand::DrawIndexedIndirect { .. } => true,
        HalRenderPassCommand::ExecuteRenderBundle(bundle) => {
            bundle.commands.iter().any(render_command_draws)
        }
        _ => false,
    }
}

#[derive(Default)]
struct MetalRenderStreamState {
    pipeline: Option<crate::HalRenderPipeline>,
    bind_buffers: Vec<HalBoundBuffer>,
    bind_textures: Vec<HalBoundTexture>,
    bind_external_textures: Vec<HalBoundExternalTexture>,
    bind_samplers: Vec<HalBoundSampler>,
    vertex_buffers: Vec<HalBoundBuffer>,
    index_buffer: Option<HalBoundIndexBuffer>,
    viewport: Option<HalViewport>,
    scissor_rect: Option<HalScissorRect>,
    blend_constant: [f32; 4],
    stencil_reference: u32,
    immediate_data: Vec<u8>,
}

fn encode_metal_render_commands(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    commands: &[HalRenderPassCommand],
    state: &mut MetalRenderStreamState,
    occlusion_slots: &BTreeMap<u32, OcclusionQuerySlot>,
) -> Result<(), HalError> {
    if state.immediate_data.is_empty() {
        state.immediate_data.resize(64, 0);
    }
    for command in commands {
        match command {
            HalRenderPassCommand::SetPipeline(pipeline) => {
                let crate::HalRenderPipeline::Metal(pipeline) = pipeline else {
                    return Err(shader_error(
                        "render pipeline is not Metal-backed".to_owned(),
                    ));
                };
                encoder.setRenderPipelineState(&pipeline.inner);
                encoder.setDepthStencilState(Some(&pipeline.depth_stencil_state));
                encoder.setFrontFacingWinding(mtl_front_face(pipeline.front_face));
                encoder.setCullMode(mtl_cull_mode(pipeline.cull_mode));
                encoder.setDepthClipMode(if pipeline.unclipped_depth {
                    MTLDepthClipMode::Clamp
                } else {
                    MTLDepthClipMode::Clip
                });
                encoder.setDepthBias_slopeScale_clamp(
                    pipeline.depth_bias as f32,
                    pipeline.depth_bias_slope_scale,
                    pipeline.depth_bias_clamp,
                );
                state.pipeline = Some(command_pipeline_clone(pipeline));
            }
            HalRenderPassCommand::SetBindGroup {
                index,
                buffers,
                textures,
                samplers,
                external_textures,
            } => {
                state.bind_buffers.retain(|binding| binding.group != *index);
                state
                    .bind_textures
                    .retain(|binding| binding.group != *index);
                state
                    .bind_samplers
                    .retain(|binding| binding.group != *index);
                state
                    .bind_external_textures
                    .retain(|binding| binding.group != *index);
                for binding in buffers {
                    encode_render_bind_buffer(encoder, binding)?;
                }
                for binding in textures {
                    encode_render_bind_texture(encoder, binding)?;
                }
                for binding in external_textures {
                    encode_render_bind_external_texture(encoder, binding)?;
                }
                for binding in samplers {
                    encode_render_bind_sampler(encoder, binding)?;
                }
                state.bind_buffers.extend(buffers.iter().cloned());
                state.bind_textures.extend(textures.iter().cloned());
                state.bind_samplers.extend(samplers.iter().cloned());
                state
                    .bind_external_textures
                    .extend(external_textures.iter().cloned());
            }
            HalRenderPassCommand::SetVertexBuffer { slot, buffer } => {
                state
                    .vertex_buffers
                    .retain(|binding| binding.binding != *slot);
                if let Some(buffer) = buffer {
                    encode_render_vertex_buffer(encoder, buffer)?;
                    state.vertex_buffers.push(buffer.clone());
                }
            }
            HalRenderPassCommand::SetIndexBuffer(buffer) => {
                state.index_buffer = Some(buffer.clone());
            }
            HalRenderPassCommand::SetViewport(viewport) => {
                encoder.setViewport(MTLViewport {
                    originX: f64::from(viewport.x),
                    originY: f64::from(viewport.y),
                    width: f64::from(viewport.width),
                    height: f64::from(viewport.height),
                    znear: f64::from(viewport.min_depth),
                    zfar: f64::from(viewport.max_depth),
                });
                state.viewport = Some(*viewport);
            }
            HalRenderPassCommand::SetScissorRect(rect) => {
                encoder.setScissorRect(MTLScissorRect {
                    x: to_ns(u64::from(rect.x))?,
                    y: to_ns(u64::from(rect.y))?,
                    width: to_ns(u64::from(rect.width))?,
                    height: to_ns(u64::from(rect.height))?,
                });
                state.scissor_rect = Some(*rect);
            }
            HalRenderPassCommand::SetBlendConstant(color) => {
                encoder.setBlendColorRed_green_blue_alpha(color[0], color[1], color[2], color[3]);
                state.blend_constant = *color;
            }
            HalRenderPassCommand::SetStencilReference(reference) => {
                encoder.setStencilReferenceValue(*reference);
                state.stencil_reference = *reference;
            }
            HalRenderPassCommand::SetImmediates { offset, data } => {
                let start = usize::try_from(*offset)
                    .map_err(|_| buffer_error("render immediates offset exceeds usize"))?;
                let end = start
                    .checked_add(data.len())
                    .ok_or_else(|| buffer_error("render immediates range overflows"))?;
                let destination = state
                    .immediate_data
                    .get_mut(start..end)
                    .ok_or_else(|| buffer_error("render immediates range exceeds scratch"))?;
                destination.copy_from_slice(data);
            }
            HalRenderPassCommand::BeginOcclusionQuery { index } => {
                let slot = occlusion_slots.get(index).ok_or_else(|| {
                    buffer_error("occlusion query has no scratch slot in this command stream")
                })?;
                encoder.setVisibilityResultMode_offset(
                    MTLVisibilityResultMode::Counting,
                    slot.scratch_index * OCCLUSION_RESULT_SIZE,
                );
            }
            HalRenderPassCommand::EndOcclusionQuery => {
                encoder.setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, 0);
            }
            HalRenderPassCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => encode_metal_stream_draw(
                encoder,
                state,
                HalDraw::Direct {
                    vertex_count: *vertex_count,
                    instance_count: *instance_count,
                    first_vertex: *first_vertex,
                    first_instance: *first_instance,
                },
                None,
            )?,
            HalRenderPassCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => encode_metal_stream_draw(
                encoder,
                state,
                HalDraw::Indexed {
                    index_count: *index_count,
                    instance_count: *instance_count,
                    first_index: *first_index,
                    base_vertex: *base_vertex,
                    first_instance: *first_instance,
                },
                None,
            )?,
            HalRenderPassCommand::DrawIndirect { indirect_buffer } => encode_metal_stream_draw(
                encoder,
                state,
                HalDraw::Indirect {
                    offset: indirect_buffer.offset,
                },
                Some(indirect_buffer),
            )?,
            HalRenderPassCommand::DrawIndexedIndirect { indirect_buffer } => {
                encode_metal_stream_draw(
                    encoder,
                    state,
                    HalDraw::IndexedIndirect {
                        offset: indirect_buffer.offset,
                    },
                    Some(indirect_buffer),
                )?;
            }
            HalRenderPassCommand::ExecuteRenderBundle(bundle) => {
                // Validated bundles can draw inside an active query but cannot begin one.
                encode_metal_render_commands(encoder, &bundle.commands, state, &BTreeMap::new())?;
                state.pipeline = None;
                state.bind_buffers.clear();
                state.bind_textures.clear();
                state.bind_external_textures.clear();
                state.bind_samplers.clear();
                state.vertex_buffers.clear();
                state.index_buffer = None;
            }
        }
    }
    Ok(())
}

fn command_pipeline_clone(pipeline: &MetalRenderPipeline) -> crate::HalRenderPipeline {
    crate::HalRenderPipeline::Metal(pipeline.clone())
}

fn encode_metal_stream_draw(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    state: &MetalRenderStreamState,
    draw: HalDraw,
    indirect_buffer: Option<&HalBoundIndirectBuffer>,
) -> Result<(), HalError> {
    let Some(crate::HalRenderPipeline::Metal(pipeline)) = &state.pipeline else {
        return Err(shader_error("render draw has no Metal pipeline".to_owned()));
    };
    encode_render_immediates(
        encoder,
        pipeline,
        &state.immediate_data,
        state.viewport,
        &state.bind_buffers,
        &state.vertex_buffers,
    )?;
    encode_render_draw(
        encoder,
        state.index_buffer.as_ref(),
        indirect_buffer,
        pipeline.primitive_topology,
        draw,
    )
}

/// Records subpass encode into the command stream.
#[cfg(feature = "tiled")]
pub(super) fn encode_subpass_render_pass(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    pass: &HalSubpassRenderPassCommand,
) -> Result<(), HalError> {
    for draw in &pass.draws {
        let crate::HalRenderPipeline::Metal(pipeline) = &draw.pipeline else {
            return Err(shader_error(
                "subpass render pipeline is not Metal-backed".to_owned(),
            ));
        };
        let state = RenderEncodeState {
            pipeline,
            bind_buffers: &draw.bind_buffers,
            bind_textures: &draw.bind_textures,
            bind_external_textures: &draw.bind_external_textures,
            bind_samplers: &draw.bind_samplers,
            vertex_buffers: &draw.vertex_buffers,
            index_buffer: draw.index_buffer.as_ref(),
            indirect_buffer: None,
            viewport: draw.viewport,
            scissor_rect: draw.scissor_rect,
            blend_constant: [0.0, 0.0, 0.0, 0.0],
            stencil_reference: 0,
            draw: draw.draw,
            // The tiled subpass vendor extension has no `SetImmediates`
            // surface (the subpass encoder records no immediates scratch),
            // and core validation rejects subpass pipelines whose stages
            // use `var<immediate>` data at creation
            // (`validate_subpass_pipeline_has_no_immediates`, Block 94
            // Phase Review MAJOR 2) -- so no pipeline reaching this path
            // reads user immediates and the empty snapshot is never
            // observable. Internal frag-depth clamp, non-constant zero,
            // and buffer sizes read no user bytes, so they are composed and
            // delivered.
            immediate_data: &[],
        };
        encode_render_state(encoder, &state)?;
    }
    Ok(())
}

#[cfg(feature = "tiled")]
struct RenderEncodeState<'a> {
    pipeline: &'a MetalRenderPipeline,
    bind_buffers: &'a [HalBoundBuffer],
    bind_textures: &'a [HalBoundTexture],
    bind_external_textures: &'a [HalBoundExternalTexture],
    bind_samplers: &'a [HalBoundSampler],
    vertex_buffers: &'a [HalBoundBuffer],
    index_buffer: Option<&'a HalBoundIndexBuffer>,
    indirect_buffer: Option<&'a HalBoundIndirectBuffer>,
    viewport: Option<HalViewport>,
    scissor_rect: Option<HalScissorRect>,
    blend_constant: [f32; 4],
    stencil_reference: u32,
    draw: HalDraw,
    /// The pass's immediates scratch snapshot for this draw (Block 94).
    immediate_data: &'a [u8],
}

#[cfg(feature = "tiled")]
fn encode_render_state(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    state: &RenderEncodeState<'_>,
) -> Result<(), HalError> {
    let pipeline = state.pipeline;
    encoder.setRenderPipelineState(&pipeline.inner);
    encoder.setDepthStencilState(Some(&pipeline.depth_stencil_state));
    encoder.setFrontFacingWinding(mtl_front_face(pipeline.front_face));
    encoder.setCullMode(mtl_cull_mode(pipeline.cull_mode));
    encoder.setDepthClipMode(if pipeline.unclipped_depth {
        MTLDepthClipMode::Clamp
    } else {
        MTLDepthClipMode::Clip
    });
    if let Some(viewport) = state.viewport {
        encoder.setViewport(MTLViewport {
            originX: f64::from(viewport.x),
            originY: f64::from(viewport.y),
            width: f64::from(viewport.width),
            height: f64::from(viewport.height),
            znear: f64::from(viewport.min_depth),
            zfar: f64::from(viewport.max_depth),
        });
    }
    if let Some(rect) = state.scissor_rect {
        encoder.setScissorRect(MTLScissorRect {
            x: to_ns(u64::from(rect.x))?,
            y: to_ns(u64::from(rect.y))?,
            width: to_ns(u64::from(rect.width))?,
            height: to_ns(u64::from(rect.height))?,
        });
    }
    encoder.setDepthBias_slopeScale_clamp(
        pipeline.depth_bias as f32,
        pipeline.depth_bias_slope_scale,
        pipeline.depth_bias_clamp,
    );
    encoder.setBlendColorRed_green_blue_alpha(
        state.blend_constant[0],
        state.blend_constant[1],
        state.blend_constant[2],
        state.blend_constant[3],
    );
    encoder.setStencilReferenceValue(state.stencil_reference);
    // The tiled pass has no occlusion query set or begin/end commands.
    encoder.setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, 0);
    for binding in state.bind_buffers {
        encode_render_bind_buffer(encoder, binding)?;
    }
    for binding in state.bind_textures {
        encode_render_bind_texture(encoder, binding)?;
    }
    for binding in state.bind_external_textures {
        encode_render_bind_external_texture(encoder, binding).map_err(|error| {
            HalError::QueueSubmissionFailed {
                backend: BACKEND,
                message: format!("subpass external texture binding failed: {error}"),
            }
        })?;
    }
    for binding in state.bind_samplers {
        encode_render_bind_sampler(encoder, binding)?;
    }
    for binding in state.vertex_buffers {
        encode_render_vertex_buffer(encoder, binding)?;
    }
    // Must stay the last binding written: Tint only reserves slots for used
    // resources, so an unused external texture's params buffer can share the
    // immediates slot.
    encode_render_immediates(
        encoder,
        pipeline,
        state.immediate_data,
        state.viewport,
        state.bind_buffers,
        state.vertex_buffers,
    )?;
    encode_render_draw(
        encoder,
        state.index_buffer,
        state.indirect_buffer,
        pipeline.primitive_topology,
        state.draw,
    )
}

fn mtl_front_face(front_face: HalFrontFace) -> MTLWinding {
    match front_face {
        HalFrontFace::Ccw => MTLWinding::CounterClockwise,
        HalFrontFace::Cw => MTLWinding::Clockwise,
    }
}

fn mtl_cull_mode(cull_mode: HalCullMode) -> MTLCullMode {
    match cull_mode {
        HalCullMode::None => MTLCullMode::None,
        HalCullMode::Front => MTLCullMode::Front,
        HalCullMode::Back => MTLCullMode::Back,
    }
}

/// Composes the vertex-stage buffer sizes.
///
/// Order, matching the size indices the shim gives Tint:
///   [storage-array sizes …] [one size per vertex_buffer_metal_indices entry]
///
/// `bind_buffers` supplies the bind-group buffers (storage-array entries).
/// `vertex_buffers` supplies the vertex-attribute buffers; each entry in
/// `vertex_buffer_metal_indices` is looked up by `metal_index`.  The effective
/// size is `buffer.size − bind_offset`, saturating to 0; a missing binding
/// yields 0.  All sizes are saturating-cast to `u32`.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
fn compose_vertex_stage_sizes(
    storage_bindings: &[HalMslBufferSizeBinding],
    bind_buffers: &[HalBoundBuffer],
    vertex_buffer_metal_indices: &[u32],
    vertex_buffers: &[HalBoundBuffer],
) -> Result<Vec<u32>, HalError> {
    // Storage-array sizes first.
    let mut sizes = msl_buffer_sizes(storage_bindings, bind_buffers)?;
    // Vertex buffer sizes appended in vertex_buffer_mappings order.
    for &metal_index in vertex_buffer_metal_indices {
        let effective_size = vertex_buffers
            .iter()
            .find(|vb| vb.metal_index == metal_index)
            .map(|vb| {
                let HalBuffer::Metal(buffer) = &vb.buffer else {
                    return 0u64;
                };
                buffer.size().saturating_sub(vb.offset)
            })
            .unwrap_or(0);
        sizes.push(u32::try_from(effective_size).unwrap_or(u32::MAX));
    }
    Ok(sizes)
}

/// Delivers the vertex- and/or fragment-stage immediate block for one draw.
/// Delivered unconditionally per draw (no dirty tracking) at each stage's own
/// Metal slot; a stage that needs no block (`pipeline.
/// {vertex,fragment}_immediates == None`) is skipped entirely.
fn encode_render_immediates(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    pipeline: &MetalRenderPipeline,
    immediate_data: &[u8],
    viewport: Option<HalViewport>,
    bind_buffers: &[HalBoundBuffer],
    vertex_buffers: &[HalBoundBuffer],
) -> Result<(), HalError> {
    if let Some(immediates) = pipeline.vertex_immediates {
        let sizes = compose_vertex_stage_sizes(
            &pipeline.vertex_buffer_size_bindings,
            bind_buffers,
            &pipeline.vertex_buffer_metal_indices,
            vertex_buffers,
        )?;
        // Vertex stage never carries the frag-depth clamp.
        let block = compose_metal_immediates_block(immediate_data, immediates, None, &sizes)?;
        unsafe {
            encoder.setVertexBytes_length_atIndex(
                NonNull::new(block.as_ptr().cast_mut().cast())
                    .ok_or_else(|| buffer_error("vertex immediates block data is missing"))?,
                block.len(),
                to_ns(u64::from(immediates.slot))?,
            );
        }
    }
    if let Some(immediates) = pipeline.fragment_immediates {
        let sizes = msl_buffer_sizes(&pipeline.fragment_buffer_size_bindings, bind_buffers)?;
        let block = compose_metal_immediates_block(immediate_data, immediates, viewport, &sizes)?;
        unsafe {
            encoder.setFragmentBytes_length_atIndex(
                NonNull::new(block.as_ptr().cast_mut().cast())
                    .ok_or_else(|| buffer_error("fragment immediates block data is missing"))?,
                block.len(),
                to_ns(u64::from(immediates.slot))?,
            );
        }
    }
    Ok(())
}

fn encode_render_bind_buffer(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    binding: &HalBoundBuffer,
) -> Result<(), HalError> {
    let (buffer, offset) = metal_bound_buffer(
        binding,
        "render bind buffer is not Metal-backed",
        "render bind buffer offset exceeds buffer size",
    )?;
    let (vertex_slot, fragment_slot) =
        per_stage_slots(binding.vertex_metal_index, binding.fragment_metal_index);
    if let Some(slot) = vertex_slot {
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(Some(buffer), offset, slot);
        }
    }
    if let Some(slot) = fragment_slot {
        unsafe {
            encoder.setFragmentBuffer_offset_atIndex(Some(buffer), offset, slot);
        }
    }
    Ok(())
}

fn encode_render_bind_texture(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    binding: &HalBoundTexture,
) -> Result<(), HalError> {
    let HalTexture::Metal(texture) = &binding.texture else {
        return Err(texture_error("render bind texture is not Metal-backed"));
    };
    let view = metal_texture_view(texture, binding)?;
    let (vertex_slot, fragment_slot) =
        per_stage_slots(binding.vertex_metal_index, binding.fragment_metal_index);
    if let Some(slot) = vertex_slot {
        unsafe {
            encoder.setVertexTexture_atIndex(Some(view.as_ref()), slot);
        }
    }
    if let Some(slot) = fragment_slot {
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(view.as_ref()), slot);
        }
    }
    Ok(())
}

fn encode_render_bind_external_texture(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    binding: &HalBoundExternalTexture,
) -> Result<(), HalError> {
    let HalTexture::Metal(plane0) = &binding.plane0.texture else {
        return Err(texture_error(
            "render external texture plane0 is not Metal-backed",
        ));
    };
    let HalTexture::Metal(plane1) = &binding.plane1.texture else {
        return Err(texture_error(
            "render external texture plane1 is not Metal-backed",
        ));
    };
    let same_view = texture_views_match(
        std::ptr::from_ref(plane0.inner()?).cast(),
        &binding.plane0,
        std::ptr::from_ref(plane1.inner()?).cast(),
        &binding.plane1,
    );
    let plane0 = metal_texture_view(plane0, &binding.plane0)?;
    let plane1 = if same_view {
        plane0.clone()
    } else {
        metal_texture_view(plane1, &binding.plane1)?
    };
    let HalBuffer::Metal(params) = &binding.params else {
        return Err(buffer_error(
            "render external texture params buffer is not Metal-backed",
        ));
    };
    if binding.params_offset > params.size() {
        return Err(buffer_error(
            "render external texture params offset exceeds buffer size",
        ));
    }
    let offset = to_ns(binding.params_offset)?;

    if let Some(vtx) = binding.plane0.vertex_metal_index {
        unsafe {
            encoder.setVertexTexture_atIndex(Some(&plane0), to_ns(u64::from(vtx))?);
            encoder.setVertexTexture_atIndex(
                Some(&plane1),
                to_ns(u64::from(binding.plane1.vertex_metal_index.ok_or_else(
                    || texture_error("render external texture plane1 vertex slot is missing"),
                )?))?,
            );
        }
    }
    if let Some(frag) = binding.plane0.fragment_metal_index {
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(&plane0), to_ns(u64::from(frag))?);
            encoder.setFragmentTexture_atIndex(
                Some(&plane1),
                to_ns(u64::from(binding.plane1.fragment_metal_index.ok_or_else(
                    || texture_error("render external texture plane1 fragment slot is missing"),
                )?))?,
            );
        }
    }

    if let Some(vtx) = binding.params_vertex_metal_index {
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(
                Some(params.inner()?),
                offset,
                to_ns(u64::from(vtx))?,
            );
        }
    }
    if let Some(frag) = binding.params_fragment_metal_index {
        unsafe {
            encoder.setFragmentBuffer_offset_atIndex(
                Some(params.inner()?),
                offset,
                to_ns(u64::from(frag))?,
            );
        }
    }
    Ok(())
}

/// Compares the backing MTLTexture identity and view description, ignoring binding slots.
fn texture_views_match(
    texture0: *const (),
    plane0: &HalBoundTexture,
    texture1: *const (),
    plane1: &HalBoundTexture,
) -> bool {
    texture0 == texture1
        && plane0.format == plane1.format
        && plane0.dimension == plane1.dimension
        && plane0.base_mip_level == plane1.base_mip_level
        && plane0.mip_level_count == plane1.mip_level_count
        && plane0.base_array_layer == plane1.base_array_layer
        && plane0.array_layer_count == plane1.array_layer_count
        && plane0.aspect == plane1.aspect
        && plane0.swizzle == plane1.swizzle
}

fn metal_texture_view(
    texture: &MetalTexture,
    binding: &HalBoundTexture,
) -> Result<Retained<ProtocolObject<dyn MTLTextureTrait>>, HalError> {
    let pixel_format =
        map_sampled_view_format_for_texture(texture.format, binding.format, binding.aspect)?;
    let texture_type =
        if binding.dimension == HalTextureViewDimension::D2 && texture.sample_count > 1 {
            MTLTextureType::Type2DMultisample
        } else {
            metal_texture_view_type(binding.dimension)
        };
    let level_range = NSRange::new(
        to_ns(u64::from(binding.base_mip_level))?,
        to_ns(u64::from(binding.mip_level_count))?,
    );
    let slice_range = NSRange::new(
        to_ns(u64::from(binding.base_array_layer))?,
        to_ns(u64::from(binding.array_layer_count))?,
    );
    unsafe {
        texture
            .inner()?
            .newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                pixel_format,
                texture_type,
                level_range,
                slice_range,
                metal_texture_swizzle_channels(&binding.swizzle),
            )
            .ok_or_else(|| texture_error("texture view allocation failed"))
    }
}

fn metal_texture_swizzle_channels(
    swizzle: &HalTextureComponentSwizzle,
) -> MTLTextureSwizzleChannels {
    fn component(component: HalComponentSwizzle) -> MTLTextureSwizzle {
        match component {
            HalComponentSwizzle::Zero => MTLTextureSwizzle::Zero,
            HalComponentSwizzle::One => MTLTextureSwizzle::One,
            HalComponentSwizzle::R => MTLTextureSwizzle::Red,
            HalComponentSwizzle::G => MTLTextureSwizzle::Green,
            HalComponentSwizzle::B => MTLTextureSwizzle::Blue,
            HalComponentSwizzle::A => MTLTextureSwizzle::Alpha,
        }
    }

    MTLTextureSwizzleChannels {
        red: component(swizzle.r),
        green: component(swizzle.g),
        blue: component(swizzle.b),
        alpha: component(swizzle.a),
    }
}

fn metal_texture_view_type(dimension: HalTextureViewDimension) -> MTLTextureType {
    match dimension {
        HalTextureViewDimension::D1 => MTLTextureType::Type1D,
        HalTextureViewDimension::D2 => MTLTextureType::Type2D,
        HalTextureViewDimension::D2Array => MTLTextureType::Type2DArray,
        HalTextureViewDimension::Cube => MTLTextureType::TypeCube,
        HalTextureViewDimension::CubeArray => MTLTextureType::TypeCubeArray,
        HalTextureViewDimension::D3 => MTLTextureType::Type3D,
    }
}

fn encode_render_bind_sampler(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    binding: &HalBoundSampler,
) -> Result<(), HalError> {
    let sampler = metal_bound_sampler(binding, "render bind sampler is not Metal-backed")?;
    let (vertex_slot, fragment_slot) =
        per_stage_slots(binding.vertex_metal_index, binding.fragment_metal_index);
    if let Some(slot) = vertex_slot {
        unsafe {
            encoder.setVertexSamplerState_atIndex(Some(sampler), slot);
        }
    }
    if let Some(slot) = fragment_slot {
        unsafe {
            encoder.setFragmentSamplerState_atIndex(Some(sampler), slot);
        }
    }
    Ok(())
}

fn encode_render_vertex_buffer(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    binding: &HalBoundBuffer,
) -> Result<(), HalError> {
    let HalBuffer::Metal(buffer) = &binding.buffer else {
        return Err(buffer_error("render vertex buffer is not Metal-backed"));
    };
    if binding.offset > buffer.size() {
        return Err(buffer_error(
            "render vertex buffer offset exceeds buffer size",
        ));
    }
    unsafe {
        encoder.setVertexBuffer_offset_atIndex(
            Some(buffer.inner()?),
            to_ns(binding.offset)?,
            to_ns(u64::from(binding.metal_index))?,
        );
    }
    Ok(())
}

fn draw_is_empty(draw: &HalDraw) -> bool {
    match draw {
        HalDraw::Direct { instance_count, .. } => *instance_count == 0,
        HalDraw::Indexed {
            index_count,
            instance_count,
            ..
        } => *index_count == 0 || *instance_count == 0,
        HalDraw::Indirect { .. } | HalDraw::IndexedIndirect { .. } => false,
    }
}

fn encode_render_draw(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    index_buffer: Option<&HalBoundIndexBuffer>,
    indirect_buffer: Option<&HalBoundIndirectBuffer>,
    topology: HalPrimitiveTopology,
    draw: HalDraw,
) -> Result<(), HalError> {
    match draw {
        HalDraw::Direct {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            if draw_is_empty(&draw) {
                return Ok(());
            }
            unsafe {
                encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    map_primitive_topology(topology),
                    to_ns(u64::from(first_vertex))?,
                    to_ns(u64::from(vertex_count))?,
                    to_ns(u64::from(instance_count))?,
                    to_ns(u64::from(first_instance))?,
                );
            }
        }
        HalDraw::Indexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        } => {
            let (buffer, index_type, index_offset) = metal_index_buffer(index_buffer, first_index)?;
            let index_offset = to_ns(index_offset)?;
            if draw_is_empty(&draw) {
                return Ok(());
            }
            unsafe {
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                    map_primitive_topology(topology),
                    to_ns(u64::from(index_count))?,
                    index_type,
                    buffer,
                    index_offset,
                    to_ns(u64::from(instance_count))?,
                    base_vertex as isize,
                    to_ns(u64::from(first_instance))?,
                );
            }
        }
        HalDraw::Indirect { offset } => {
            let buffer = metal_indirect_buffer(indirect_buffer)?;
            unsafe {
                encoder.drawPrimitives_indirectBuffer_indirectBufferOffset(
                    map_primitive_topology(topology),
                    buffer,
                    to_ns(offset)?,
                );
            }
        }
        HalDraw::IndexedIndirect { offset } => {
            let (index_buffer, index_type, index_offset) = metal_index_buffer(index_buffer, 0)?;
            let indirect_buffer = metal_indirect_buffer(indirect_buffer)?;
            unsafe {
                encoder.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                    map_primitive_topology(topology),
                    index_type,
                    index_buffer,
                    to_ns(index_offset)?,
                    indirect_buffer,
                    to_ns(offset)?,
                );
            }
        }
    }
    Ok(())
}

fn metal_index_buffer(
    bound: Option<&HalBoundIndexBuffer>,
    first_index: u32,
) -> Result<(&ProtocolObject<dyn MTLBufferTrait>, MTLIndexType, u64), HalError> {
    let bound = bound.ok_or_else(|| buffer_error("render index buffer is missing"))?;
    let HalBuffer::Metal(buffer) = &bound.buffer else {
        return Err(buffer_error("render index buffer is not Metal-backed"));
    };
    let index_size = match bound.format {
        HalIndexFormat::Uint16 => 2,
        HalIndexFormat::Uint32 => 4,
    };
    let index_offset = bound
        .offset
        .checked_add(u64::from(first_index) * index_size)
        .ok_or_else(|| buffer_error("render index buffer offset overflows"))?;
    Ok((
        buffer.inner()?,
        metal_index_type(bound.format),
        index_offset,
    ))
}

fn metal_indirect_buffer(
    bound: Option<&HalBoundIndirectBuffer>,
) -> Result<&ProtocolObject<dyn MTLBufferTrait>, HalError> {
    let bound = bound.ok_or_else(|| buffer_error("render indirect buffer is missing"))?;
    let HalBuffer::Metal(buffer) = &bound.buffer else {
        return Err(buffer_error("render indirect buffer is not Metal-backed"));
    };
    buffer.inner()
}

fn metal_index_type(format: HalIndexFormat) -> MTLIndexType {
    match format {
        HalIndexFormat::Uint16 => MTLIndexType::UInt16,
        HalIndexFormat::Uint32 => MTLIndexType::UInt32,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use super::*;
    #[cfg(feature = "tiled")]
    use crate::{
        HalSubpassAttachmentLayout, HalSubpassColorAttachment, HalSubpassInputAttachment,
        HalSubpassLayout, HalSubpassPassLayout, HalSubpassRenderPassCommand,
    };

    #[test]
    fn direct_and_indexed_draws_skip_empty_counts() {
        for (count, instance_count, direct_empty, indexed_empty) in [
            (0, 0, true, true),
            (0, 1, false, true),
            (3, 0, true, true),
            (3, 1, false, false),
        ] {
            let direct = HalDraw::Direct {
                vertex_count: count,
                instance_count,
                first_vertex: 0,
                first_instance: 0,
            };
            let indexed = HalDraw::Indexed {
                index_count: count,
                instance_count,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            };
            assert_eq!(draw_is_empty(&direct), direct_empty, "{direct:?}");
            assert_eq!(draw_is_empty(&indexed), indexed_empty, "{indexed:?}");
        }
    }

    #[test]
    fn draw_skip_agrees_with_occlusion_query_bookkeeping() {
        for (count, instance_count) in [(0, 0), (0, 1), (3, 0), (3, 1)] {
            let direct = HalDraw::Direct {
                vertex_count: count,
                instance_count,
                first_vertex: 0,
                first_instance: 0,
            };
            let command = HalRenderPassCommand::Draw {
                vertex_count: count,
                instance_count,
                first_vertex: 0,
                first_instance: 0,
            };
            assert_eq!(
                draw_is_empty(&direct),
                !render_command_draws(&command),
                "{direct:?}"
            );

            let indexed = HalDraw::Indexed {
                index_count: count,
                instance_count,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            };
            let command = HalRenderPassCommand::DrawIndexed {
                index_count: count,
                instance_count,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            };
            assert_eq!(
                draw_is_empty(&indexed),
                !render_command_draws(&command),
                "{indexed:?}"
            );
        }
    }

    #[test]
    fn indirect_draws_are_never_classified_as_empty() {
        assert!(!draw_is_empty(&HalDraw::Indirect { offset: 0 }));
        assert!(!draw_is_empty(&HalDraw::IndexedIndirect { offset: 0 }));
    }

    #[test]
    fn pass_timestamp_descriptor_indices_use_the_pool_offset_and_disable_absent_samples() {
        let skip = MTLCounterDontSample;
        for (beginning, end, compute, mock_blit) in [
            (Some(1), None, [33, skip], [33, skip]),
            (None, Some(3), [skip, 35], [35, skip]),
            (Some(1), Some(3), [33, 35], [33, 35]),
        ] {
            let writes =
                HalPassTimestampWrites::new(HalQuerySet::Noop { count: 4 }, beginning, end);
            let indices =
                PassTimestampSampleIndices::new(&writes, |index| Ok(32 + index as usize)).unwrap();
            assert_eq!(indices.encoder_boundaries(), compute);
            assert_eq!(indices.mock_blit_boundaries(), mock_blit);
            assert_eq!(
                indices.render_stages(),
                [compute[0], skip, skip, compute[1]]
            );
        }
    }

    #[test]
    fn occlusion_query_scratch_slots_follow_first_begin_order() {
        use HalRenderPassCommand::*;

        let commands = [
            BeginOcclusionQuery { index: 5 },
            EndOcclusionQuery,
            BeginOcclusionQuery { index: 1 },
            EndOcclusionQuery,
            BeginOcclusionQuery { index: 5 },
            EndOcclusionQuery,
            BeginOcclusionQuery { index: 3 },
        ];
        let slots = occlusion_query_slots(&commands);
        let indices: Vec<_> = slots
            .iter()
            .map(|(&index, slot)| (index, slot.scratch_index))
            .collect();
        assert_eq!(indices, [(1, 1), (3, 2), (5, 0)]);
        assert_eq!(slots[&3].completed_with_draw, None);
        assert!(occlusion_query_slots(&[SetStencilReference(1)]).is_empty());
    }

    #[test]
    fn occlusion_query_plan_copies_draws_and_zero_fills_draw_free_queries() {
        use HalRenderPassCommand::*;

        let buffer = crate::noop::NoopDevice::new()
            .create_buffer(32, HalBufferUsage::default())
            .unwrap();
        let indirect_buffer = HalBoundIndirectBuffer {
            buffer: HalBuffer::Noop(buffer),
            offset: 0,
        };
        let draw = |vertex_count, instance_count| Draw {
            vertex_count,
            instance_count,
            first_vertex: 0,
            first_instance: 0,
        };
        let draw_indexed = |index_count, instance_count| DrawIndexed {
            index_count,
            instance_count,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        let cases = [
            (draw(3, 1), true),
            (draw(3, 0), false),
            (draw(0, 1), true),
            (draw_indexed(3, 1), true),
            (draw_indexed(3, 0), false),
            (draw_indexed(0, 1), false),
            (
                DrawIndirect {
                    indirect_buffer: indirect_buffer.clone(),
                },
                true,
            ),
            (DrawIndexedIndirect { indirect_buffer }, true),
        ];
        for (draw, did_draw) in &cases {
            let bundle = ExecuteRenderBundle(crate::HalRenderBundle {
                commands: vec![SetStencilReference(1), draw.clone()],
            });
            let commands = [
                BeginOcclusionQuery { index: 5 },
                draw.clone(),
                EndOcclusionQuery,
                draw.clone(),
                BeginOcclusionQuery { index: 1 },
                ExecuteRenderBundle(crate::HalRenderBundle {
                    commands: vec![SetStencilReference(1)],
                }),
                EndOcclusionQuery,
                BeginOcclusionQuery { index: 7 },
                bundle,
                EndOcclusionQuery,
            ];
            let writes: Vec<_> = occlusion_query_slots(&commands)
                .into_iter()
                .map(|(index, slot)| (index, slot.scratch_index, slot.completed_with_draw))
                .collect();
            assert_eq!(
                writes,
                [
                    (1, 1, Some(false)),
                    (5, 0, Some(*did_draw)),
                    (7, 2, Some(*did_draw)),
                ],
                "{draw:?}"
            );
        }
    }

    #[cfg(feature = "tiled")]
    #[test]
    #[ignore = "manual real Metal backend test"]
    fn subpass_draw_binds_external_texture_planes_and_params() {
        let device = metal_device();
        let texture = device.create_texture(&texture_descriptor()).unwrap();
        let params = device
            .create_buffer(288, HalBufferUsage::default())
            .unwrap();
        let pipeline = device
            .create_render_pipeline(
                render_msl(),
                "vs_main",
                Some("fs_main"),
                &render_descriptor(),
                &[],
            )
            .unwrap();
        let plane0 = HalBoundTexture {
            group: 1,
            binding: 0,
            metal_index: 2,
            vertex_metal_index: None,
            fragment_metal_index: Some(2),
            texture: HalTexture::Metal(texture.clone()),
            format: HalTextureFormat::Rgba8Unorm,
            dimension: HalTextureViewDimension::D2,
            base_mip_level: 0,
            mip_level_count: 1,
            base_array_layer: 0,
            array_layer_count: 1,
            aspect: HalTextureAspect::All,
            swizzle: HalTextureComponentSwizzle::default(),
            storage_access: None,
        };
        let external = HalBoundExternalTexture {
            group: 1,
            binding: 0,
            vulkan_plane1_binding: None,
            vulkan_params_binding: None,
            plane1: HalBoundTexture {
                metal_index: 3,
                fragment_metal_index: Some(3),
                ..plane0.clone()
            },
            plane0,
            params: HalBuffer::Metal(params),
            params_metal_index: 4,
            params_vertex_metal_index: None,
            params_fragment_metal_index: Some(4),
            params_offset: 0,
            params_size: 288,
        };
        let mut pass = two_subpass_shared_color_command(vec![subpass_attachment(
            HalTexture::Metal(texture.clone()),
        )]);
        pass.draws.push(crate::HalSubpassDraw {
            subpass_index: 0,
            pipeline: crate::HalRenderPipeline::Metal(pipeline),
            bind_buffers: vec![],
            bind_textures: vec![],
            bind_samplers: vec![],
            bind_external_textures: vec![external],
            vertex_buffers: vec![],
            index_buffer: None,
            viewport: None,
            scissor_rect: None,
            draw: HalDraw::Direct {
                vertex_count: 0,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        });
        let descriptor = MTLRenderPassDescriptor::new();
        let target = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        target.setTexture(Some(texture.inner().unwrap()));
        target.setLoadAction(MTLLoadAction::Clear);
        target.setStoreAction(MTLStoreAction::Store);
        let command = device.queue().inner.commandBuffer().unwrap();
        let encoder = command
            .renderCommandEncoderWithDescriptor(&descriptor)
            .unwrap();
        assert!(encode_subpass_render_pass(&encoder, &pass).is_ok());
        pass.draws[0].bind_external_textures[0]
            .plane1
            .fragment_metal_index = None;
        let error = encode_subpass_render_pass(&encoder, &pass)
            .unwrap_err()
            .to_string();
        assert!(error.contains("subpass external texture binding failed"));
        assert!(error.contains("plane1 fragment slot"));
        encoder.endEncoding();
        finish_clear_test_commands(&command);
    }

    #[test]
    fn mismatched_compressed_mip_edges_stage_both_copy_directions() {
        let format = HalTextureFormat::Bc1RgbaUnorm;
        let padded = HalExtent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 3,
        };
        for (source_size, destination_size, origin, expected) in [
            (
                [12, 12],
                [10, 10],
                crate::HalOrigin3d { x: 0, y: 0, z: 2 },
                (6, 6, 5, 5),
            ),
            (
                [10, 10],
                [12, 12],
                crate::HalOrigin3d { x: 0, y: 0, z: 2 },
                (5, 5, 6, 6),
            ),
            (
                [12, 12],
                [10, 10],
                crate::HalOrigin3d { x: 4, y: 4, z: 2 },
                (2, 2, 1, 1),
            ),
            (
                [12, 10],
                [10, 12],
                crate::HalOrigin3d { x: 0, y: 0, z: 2 },
                (6, 5, 5, 6),
            ),
        ] {
            let source = metal_copy_extent(format, source_size, 1, origin, padded, true);
            let destination = metal_copy_extent(format, destination_size, 1, origin, padded, true);
            let (layout, size) = texture_copy_staging_layout(format, source, destination)
                .unwrap()
                .expect("different edges need staging");
            let row_bytes = u64::from(source.width.div_ceil(4)) * 8;
            let rows = source.height.div_ceil(4);
            assert_eq!(u64::from(layout.bytes_per_row), row_bytes);
            assert_eq!(layout.rows_per_image, rows);
            assert_eq!(size, row_bytes * u64::from(rows) * 3);
            let mut legs = Vec::new();
            for extent in [source, destination] {
                let parts = compute_buffer_texture_copy_parts(
                    HalTextureDimension::D2,
                    extent,
                    origin,
                    layout,
                    (8, 4, 4),
                    size,
                )
                .unwrap();
                assert_eq!(parts.len(), 3);
                for (layer, part) in parts.iter().enumerate() {
                    assert_eq!(part.offset, layer as u64 * row_bytes * u64::from(rows));
                    assert_eq!(part.origin.z, 2 + layer as u32);
                    assert_eq!(part.bytes_per_row, row_bytes);
                    assert_eq!(part.extent.depth_or_array_layers, 1);
                }
                legs.push((parts[0].extent.width, parts[0].extent.height));
            }
            assert_eq!(
                legs,
                vec![(expected.0, expected.1), (expected.2, expected.3)]
            );
            assert!(texture_copy_staging_layout(format, source, source)
                .unwrap()
                .is_none());
            assert!(
                texture_copy_staging_layout(HalTextureFormat::Rgba8Unorm, source, destination)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn unaligned_level_zero_copy_and_clear_use_complete_blocks() {
        let origin = crate::HalOrigin3d { x: 0, y: 0, z: 0 };
        let extent = HalExtent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        };
        let clamped = metal_copy_extent(
            HalTextureFormat::Bc1RgbaUnorm,
            [5, 7],
            0,
            origin,
            extent,
            true,
        );
        assert_eq!((clamped.width, clamped.height), (5, 7));
        let parts = compute_buffer_texture_copy_parts(
            HalTextureDimension::D2,
            clamped,
            origin,
            crate::HalBufferTextureLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 2,
            },
            (8, 4, 4),
            272,
        )
        .unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!((parts[0].extent.height, parts[1].extent.height), (4, 3));
        assert_eq!(parts[1].offset, 256);
        assert_eq!(parts[1].bytes_per_row, 16);
        assert_eq!(compressed_clear_layout(5, 7, (8, 4, 4)).unwrap(), (16, 32));
        let texture_extent = metal_copy_extent(
            HalTextureFormat::Bc1RgbaUnorm,
            [5, 7],
            0,
            origin,
            extent,
            false,
        );
        assert_eq!((texture_extent.width, texture_extent.height), (8, 8));
    }

    #[test]
    fn compressed_copy_clamps_only_buffer_copies() {
        let origin = crate::HalOrigin3d { x: 0, y: 0, z: 0 };
        let padded = HalExtent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        };
        let source = metal_copy_extent(
            HalTextureFormat::Bc1RgbaUnorm,
            [12, 12],
            1,
            origin,
            padded,
            true,
        );
        assert_eq!((source.width, source.height), (6, 6));
        let destination = metal_copy_extent(
            HalTextureFormat::Bc1RgbaUnorm,
            [10, 10],
            1,
            origin,
            padded,
            true,
        );
        assert_eq!((destination.width, destination.height), (5, 5));
        let edge = metal_copy_extent(
            HalTextureFormat::Bc1RgbaUnorm,
            [12, 12],
            1,
            crate::HalOrigin3d { x: 4, y: 4, z: 0 },
            padded,
            true,
        );
        assert_eq!((edge.width, edge.height), (2, 2));
        // Different logical mip edges share an 8x8 physical block extent.
        // Neither edge may reduce a texture-to-texture blit's sourceSize.
        for (size, copy_origin, width) in [
            ([12, 12], origin, 8),
            ([10, 10], origin, 8),
            ([12, 12], crate::HalOrigin3d { x: 4, y: 4, z: 0 }, 4),
        ] {
            let extent = metal_copy_extent(
                HalTextureFormat::Bc1RgbaUnorm,
                size,
                1,
                copy_origin,
                HalExtent3d {
                    width,
                    height: width,
                    ..padded
                },
                false,
            );
            assert_eq!((extent.width, extent.height), (width, width));
            assert_eq!(extent.depth_or_array_layers, 1);
        }
        let parts = compute_buffer_texture_copy_parts(
            HalTextureDimension::D2,
            source,
            origin,
            crate::HalBufferTextureLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 2,
            },
            (8, 4, 4),
            272,
        )
        .unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            (
                parts[1].extent.height,
                parts[1].offset,
                parts[1].bytes_per_row
            ),
            (2, 256, 16)
        );
    }

    #[test]
    fn buffer_texture_splits_wide_rows_and_tight_last_image() {
        let origin = crate::HalOrigin3d { x: 2, y: 3, z: 4 };
        let extent = HalExtent3d {
            width: 2,
            height: 3,
            depth_or_array_layers: 2,
        };
        for (dimension, limit) in [
            (HalTextureDimension::D2, 16384 * 4),
            (HalTextureDimension::D3, 2048 * 4),
        ] {
            let stride = limit + 256;
            let parts = compute_buffer_texture_copy_parts(
                dimension,
                extent,
                origin,
                crate::HalBufferTextureLayout {
                    offset: 16,
                    bytes_per_row: stride,
                    rows_per_image: 5,
                },
                (4, 1, 1),
                16 + u64::from(stride) * 7 + 8,
            )
            .unwrap();
            assert_eq!(parts.len(), 6);
            assert_eq!(
                (parts[5].offset, parts[5].bytes_per_row),
                (16 + u64::from(stride) * 7, 8)
            );
            for part in &parts {
                assert_eq!(part.bytes_per_row, 8);
                assert!(part.offset + part.bytes_per_row <= 16 + u64::from(stride) * 7 + 8);
            }
            assert_eq!((parts[5].origin.y, parts[5].origin.z), (5, 5));
            assert_eq!(
                (
                    parts[5].extent.height,
                    parts[5].extent.depth_or_array_layers
                ),
                (1, 1)
            );
        }
        let layout = crate::HalBufferTextureLayout {
            offset: 16,
            bytes_per_row: 256,
            rows_per_image: 5,
        };
        let parts = compute_buffer_texture_copy_parts(
            HalTextureDimension::D3,
            extent,
            origin,
            layout,
            (4, 1, 1),
            16 + 5 * 256 + 2 * 256 + 8,
        )
        .unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(
            (
                parts[0].extent.height,
                parts[1].extent.height,
                parts[2].extent.height
            ),
            (3, 2, 1)
        );
        assert_eq!((parts[2].offset, parts[2].bytes_per_row), (16 + 7 * 256, 8));
        let parts = compute_buffer_texture_copy_parts(
            HalTextureDimension::D2,
            HalExtent3d {
                depth_or_array_layers: 1,
                ..extent
            },
            origin,
            layout,
            (4, 1, 1),
            4096,
        )
        .unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].bytes_per_row, 256);
        assert!(compute_buffer_texture_copy_parts(
            HalTextureDimension::D2,
            extent,
            origin,
            crate::HalBufferTextureLayout {
                offset: u64::MAX,
                ..layout
            },
            (4, 1, 1),
            u64::MAX
        )
        .is_err());
    }

    #[test]
    fn attachment_view_format_uses_raw_texture_only_when_formats_match() {
        use HalTextureFormat::{Rgba8Unorm, Rgba8UnormSrgb};
        for format in [Rgba8Unorm, Rgba8UnormSrgb] {
            assert_eq!(attachment_view_pixel_format(format, format).unwrap(), None);
        }
        assert_eq!(
            attachment_view_pixel_format(Rgba8Unorm, Rgba8UnormSrgb).unwrap(),
            Some(MTLPixelFormat::RGBA8Unorm_sRGB)
        );
        assert_eq!(
            attachment_view_pixel_format(Rgba8UnormSrgb, Rgba8Unorm).unwrap(),
            Some(MTLPixelFormat::RGBA8Unorm)
        );
    }

    #[test]
    fn texture_copy_locations_preserve_xy_and_select_array_slice_or_volume_z() {
        for dimension in [
            HalTextureDimension::D1,
            HalTextureDimension::D2,
            HalTextureDimension::D3,
        ] {
            let origin = crate::HalOrigin3d { x: 2, y: 3, z: 4 };
            for layer in 0..3 {
                let (slice, location) = texture_copy_location(dimension, origin, layer).unwrap();
                assert_eq!((location.x, location.y), (2, 3));
                if dimension == HalTextureDimension::D3 {
                    assert_eq!((slice, location.z), (0, (4 + layer) as usize));
                } else {
                    assert_eq!((slice, location.z), ((4 + layer) as usize, 0));
                }
            }
            assert!(texture_copy_location(
                dimension,
                crate::HalOrigin3d {
                    x: 0,
                    y: 0,
                    z: u32::MAX,
                },
                1
            )
            .is_err());
        }
    }

    #[test]
    #[cfg(all(feature = "noop", feature = "tiled"))]
    fn audit_f3_subpass_color_builder_preserves_view_subresources() {
        let device = crate::noop::NoopDevice::new();
        let texture = HalTexture::Noop(device.create_texture(&texture_descriptor()).unwrap());
        for resolve in [false, true] {
            for store in [false, true] {
                let binding = HalSubpassColorAttachment {
                    resource: HalSubpassAttachmentResource::Persistent {
                        view_format: HalTextureFormat::Rgba8UnormSrgb,
                        mip_level: 2,
                        array_layer: 3,
                        resolve_view_format: resolve.then_some(HalTextureFormat::Rgba8UnormSrgb),
                        resolve_mip_level: 1,
                        resolve_array_layer: 4,
                        texture: texture.clone(),
                        resolve_target: resolve.then(|| texture.clone()),
                    },
                    load_op: HalRenderLoadOp::Clear,
                    store,
                    clear_color: [0.25, 0.5, 0.75, 1.0],
                };
                let target = subpass_color_target(&binding);
                assert_eq!(target.resolve_target.is_some(), resolve);
                assert_eq!(target.view_format, HalTextureFormat::Rgba8UnormSrgb);
                assert_eq!(
                    target.resolve_view_format,
                    resolve.then_some(HalTextureFormat::Rgba8UnormSrgb)
                );
                assert_eq!(
                    (target.mip_level, target.array_layer, target.depth_slice),
                    (2, 3, 0)
                );
                assert_eq!(
                    (target.resolve_mip_level, target.resolve_array_layer),
                    (1, 4)
                );
                assert_eq!(target.store, store);
                assert!(matches!(target.load_op, HalRenderLoadOp::Clear));
                assert_eq!(target.clear_color, binding.clear_color);
                if resolve {
                    assert!(subpass_attachment_texture(&binding.resource).is_err());
                }
            }
        }
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    fn texture_copy_encoder_handles_array_volume_directions() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        descriptor.depth_or_array_layers = 5;
        let array = device.create_texture(&descriptor).unwrap();
        descriptor.dimension = HalTextureDimension::D3;
        let volume = device.create_texture(&descriptor).unwrap();
        let volume_destination = device.create_texture(&descriptor).unwrap();
        descriptor.dimension = HalTextureDimension::D2;
        let array_destination = device.create_texture(&descriptor).unwrap();
        let command = device.queue().inner.commandBuffer().unwrap();
        let blit = command.blitCommandEncoder().unwrap();
        // Nonzero, different source/destination z offsets in both directions.
        for (source, destination) in [
            (&array, &volume),
            (&volume, &array),
            (&volume, &volume_destination),
            (&array, &array_destination),
        ] {
            let copy = HalTextureCopy {
                source: HalTexture::Metal(source.clone()),
                destination: HalTexture::Metal(destination.clone()),
                source_mip_level: 0,
                destination_mip_level: 0,
                source_origin: crate::HalOrigin3d { x: 0, y: 0, z: 1 },
                destination_origin: crate::HalOrigin3d { x: 0, y: 0, z: 2 },
                extent: HalExtent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 3,
                },
            };
            encode_texture_to_texture(&blit, &copy).unwrap();
        }
        blit.endEncoding();
        finish_clear_test_commands(&command);
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    fn color_descriptor_uses_independent_format_views_and_original_subresources() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        descriptor.width = 8;
        descriptor.height = 8;
        descriptor.depth_or_array_layers = 3;
        descriptor.mip_level_count = 2;
        let texture = device.create_texture(&descriptor).unwrap();
        let resolve = device.create_texture(&descriptor).unwrap();
        for (color_format, resolve_format) in [
            (
                HalTextureFormat::Rgba8Unorm,
                HalTextureFormat::Rgba8UnormSrgb,
            ),
            (
                HalTextureFormat::Rgba8UnormSrgb,
                HalTextureFormat::Rgba8Unorm,
            ),
        ] {
            let target = crate::HalRenderColorTarget {
                texture: HalTexture::Metal(texture.clone()),
                view_format: color_format,
                resolve_target: Some(HalTexture::Metal(resolve.clone())),
                resolve_view_format: Some(resolve_format),
                mip_level: 1,
                array_layer: 2,
                depth_slice: 0,
                resolve_mip_level: 1,
                resolve_array_layer: 1,
                load_op: HalRenderLoadOp::Clear,
                store: true,
                clear_color: [0.25, 0.5, 0.75, 1.0],
            };
            let pass = HalRenderPassCommandStream {
                color_targets: vec![Some(target)],
                ..Default::default()
            };
            let result = render_pass_command_stream_descriptor(&pass, false).unwrap();
            let color = unsafe { result.colorAttachments().objectAtIndexedSubscript(0) };
            assert_eq!(
                color.texture().unwrap().pixelFormat(),
                map_texture_format(color_format).unwrap().0
            );
            assert_eq!(
                color.resolveTexture().unwrap().pixelFormat(),
                map_texture_format(resolve_format).unwrap().0
            );
            assert_eq!((color.level(), color.slice()), (1, 2));
            assert_eq!((color.resolveLevel(), color.resolveSlice()), (1, 1));
            assert_eq!(
                color.storeAction(),
                MTLStoreAction::StoreAndMultisampleResolve
            );
        }
    }

    #[test]
    #[cfg(feature = "tiled")]
    #[ignore = "manual real Metal backend test"]
    fn subpass_descriptor_sets_resolve_texture_and_store_action() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        let resolve = device.create_texture(&descriptor).unwrap();
        descriptor.sample_count = 4;
        let texture = device.create_texture(&descriptor).unwrap();
        for store in [false, true] {
            let mut binding = subpass_attachment(HalTexture::Metal(texture.clone()));
            binding.resource = HalSubpassAttachmentResource::Persistent {
                view_format: HalTextureFormat::Rgba8Unorm,
                mip_level: 0,
                array_layer: 0,
                resolve_view_format: None,
                resolve_mip_level: 0,
                resolve_array_layer: 0,
                texture: HalTexture::Metal(texture.clone()),
                resolve_target: Some(HalTexture::Metal(resolve.clone())),
            };
            binding.store = store;
            let mut pass = two_subpass_shared_color_command(vec![binding]);
            pass.layout.color_attachments[0].sample_count = 4;
            let result = subpass_render_pass_descriptor(&pass).unwrap();
            let color = unsafe { result.colorAttachments().objectAtIndexedSubscript(0) };
            assert!(color.texture().is_some());
            assert!(color.resolveTexture().is_some());
            assert_eq!(
                (
                    color.level(),
                    color.slice(),
                    color.resolveLevel(),
                    color.resolveSlice()
                ),
                (0, 0, 0, 0)
            );
            assert_eq!(
                color.storeAction(),
                if store {
                    MTLStoreAction::StoreAndMultisampleResolve
                } else {
                    MTLStoreAction::MultisampleResolve
                }
            );
        }
    }

    #[test]
    fn clear_strategy_selects_aspects_samples_and_blocks() {
        use HalTextureAspect::{All, DepthOnly, StencilOnly};
        for format in [
            HalTextureFormat::Depth24PlusStencil8,
            HalTextureFormat::Depth32FloatStencil8,
        ] {
            for aspect in [All, DepthOnly, StencilOnly] {
                for samples in [1, 4] {
                    assert_eq!(
                        clear_strategy(format, samples, aspect, true).unwrap(),
                        ClearStrategy::RenderPass {
                            depth: Some(if aspect == StencilOnly {
                                MTLLoadAction::Load
                            } else {
                                MTLLoadAction::Clear
                            }),
                            stencil: Some(if aspect == DepthOnly {
                                MTLLoadAction::Load
                            } else {
                                MTLLoadAction::Clear
                            }),
                            color: false,
                        }
                    );
                }
                assert_eq!(
                    clear_strategy(format, 1, aspect, false).unwrap(),
                    ClearStrategy::AspectBlit {
                        depth: (aspect != StencilOnly)
                            .then_some((MTLBlitOption::DepthFromDepthStencil, 4)),
                        stencil: (aspect != DepthOnly)
                            .then_some((MTLBlitOption::StencilFromDepthStencil, 1)),
                    }
                );
            }
        }
        for (format, depth, bytes) in [
            (HalTextureFormat::Depth32Float, true, 4),
            (HalTextureFormat::Depth24Plus, true, 4),
            (HalTextureFormat::Depth16Unorm, true, 2),
            (HalTextureFormat::Stencil8, false, 1),
        ] {
            assert_eq!(
                clear_strategy(format, 1, All, true).unwrap(),
                ClearStrategy::RenderPass {
                    depth: depth.then_some(MTLLoadAction::Clear),
                    stencil: (!depth).then_some(MTLLoadAction::Clear),
                    color: false,
                }
            );
            assert_eq!(
                clear_strategy(format, 1, All, false).unwrap(),
                ClearStrategy::AspectBlit {
                    depth: depth.then_some((MTLBlitOption::empty(), bytes)),
                    stencil: (!depth).then_some((MTLBlitOption::empty(), bytes)),
                }
            );
            assert!(clear_strategy(format, 4, All, false).is_err());
        }
        assert_eq!(
            clear_strategy(HalTextureFormat::Rgba8Unorm, 4, All, true).unwrap(),
            ClearStrategy::RenderPass {
                depth: None,
                stencil: None,
                color: true
            }
        );
        assert!(clear_strategy(HalTextureFormat::Rgba8Unorm, 4, All, false).is_err());
        for renderable in [false, true] {
            assert_eq!(
                clear_strategy(HalTextureFormat::Rgba8Unorm, 1, All, renderable).unwrap(),
                ClearStrategy::TexelBlit
            );
            assert_eq!(
                clear_strategy(HalTextureFormat::Bc1RgbaUnorm, 1, All, renderable).unwrap(),
                ClearStrategy::BlockBlit { block: (8, 4, 4) }
            );
        }
    }

    #[test]
    fn compressed_clear_layout_rounds_edge_blocks_and_checks_overflow() {
        for (width, height, expected) in [
            (8, 8, (16, 32)),
            (9, 9, (24, 72)),
            (1, 1, (8, 8)),
            (4, 4, (8, 8)),
            (0, 0, (0, 0)),
        ] {
            assert_eq!(
                compressed_clear_layout(width, height, (8, 4, 4)).unwrap(),
                expected
            );
        }
        assert_eq!(
            compressed_clear_layout(13, 11, (16, 6, 5)).unwrap(),
            (48, 144)
        );
        assert!(compressed_clear_layout(4, 4, (8, 0, 4)).is_err());
        assert!(compressed_clear_layout(u32::MAX, u32::MAX, (16, 1, 1)).is_err());
    }

    fn finish_clear_test_commands(command: &ProtocolObject<dyn MTLCommandBuffer>) {
        command.commit();
        command.waitUntilCompleted();
        assert_eq!(
            command.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            command.error()
        );
    }

    fn clear_test_request(
        texture: &MetalTexture,
        aspect: HalTextureAspect,
        mip_level: u32,
    ) -> HalTextureClear {
        HalTextureClear {
            texture: HalTexture::Metal(texture.clone()),
            format: texture.format,
            aspect,
            mip_level,
            base_array_layer: 0,
            array_layer_count: 1,
        }
    }

    fn clear_test_copy(
        texture: &MetalTexture,
        buffer: &MetalBuffer,
        aspect: HalTextureAspect,
        mip_level: u32,
    ) -> HalBufferTextureCopy {
        let width = (texture.width >> mip_level).max(1);
        let height = (texture.height >> mip_level).max(1);
        let rows = texture
            .format
            .compressed_block_info()
            .map_or(height, |(_, _, h)| height.div_ceil(h));
        HalBufferTextureCopy {
            buffer: HalBuffer::Metal(buffer.clone()),
            buffer_layout: crate::HalBufferTextureLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: rows,
            },
            texture: HalTexture::Metal(texture.clone()),
            format: texture.format,
            aspect,
            mip_level,
            origin: crate::HalOrigin3d { x: 0, y: 0, z: 0 },
            extent: HalExtent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        }
    }

    fn read_clear_test_texture(
        device: &MetalDevice,
        texture: &MetalTexture,
        aspect: HalTextureAspect,
        mip: u32,
        row_bytes: usize,
        rows: usize,
    ) -> Vec<u8> {
        let buffer = device
            .create_buffer(4096, HalBufferUsage::default())
            .unwrap();
        buffer.write(0, &[0xa5; 4096]).unwrap();
        let submission = device
            .queue()
            .submit_copies(&[HalCopy::TextureToBuffer(clear_test_copy(
                texture, &buffer, aspect, mip,
            ))])
            .unwrap();
        device.queue().wait_for_submission(submission).unwrap();
        let bytes = buffer.read(0, 4096).unwrap();
        (0..rows)
            .flat_map(|row| bytes[row * 256..row * 256 + row_bytes].iter().copied())
            .collect()
    }

    fn depth_canary(device: &MetalDevice, texture: &MetalTexture, stencil: bool) {
        let descriptor = MTLRenderPassDescriptor::new();
        let depth = descriptor.depthAttachment();
        depth.setTexture(Some(texture.inner().unwrap()));
        depth.setLoadAction(MTLLoadAction::Clear);
        depth.setStoreAction(MTLStoreAction::Store);
        depth.setClearDepth(1.0);
        if stencil {
            let attachment = descriptor.stencilAttachment();
            attachment.setTexture(Some(texture.inner().unwrap()));
            attachment.setLoadAction(MTLLoadAction::Clear);
            attachment.setStoreAction(MTLStoreAction::Store);
            attachment.setClearStencil(255);
        }
        let command = device.queue().inner.commandBuffer().unwrap();
        command
            .renderCommandEncoderWithDescriptor(&descriptor)
            .unwrap()
            .endEncoding();
        finish_clear_test_commands(&command);
    }

    #[test]
    #[cfg(feature = "metal")]
    #[ignore = "manual real Metal backend test"]
    fn metal_clear_texture_zeroes_depth32float_after_canary() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        descriptor.format = HalTextureFormat::Depth32Float;
        let texture = device.create_texture(&descriptor).unwrap();
        depth_canary(&device, &texture, false);
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::DepthOnly, 0, 16, 4),
            1.0f32.to_ne_bytes().repeat(16)
        );
        // Exercise the encoder entry point directly as well as the queue path below.
        let command = device.queue().inner.commandBuffer().unwrap();
        encode_texture_clear(
            &command,
            &clear_test_request(&texture, HalTextureAspect::DepthOnly, 0),
        )
        .unwrap();
        finish_clear_test_commands(&command);
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::DepthOnly, 0, 16, 4),
            vec![0; 64]
        );
    }

    #[test]
    #[cfg(feature = "metal")]
    #[ignore = "manual real Metal backend test"]
    fn metal_clear_texture_zeroes_stencil_aspect_only() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        // Float depth permits exact depth-plane readback on every Metal family.
        descriptor.format = HalTextureFormat::Depth32FloatStencil8;
        let texture = device.create_texture(&descriptor).unwrap();
        depth_canary(&device, &texture, true);
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::StencilOnly, 0, 4, 4),
            vec![255; 16]
        );
        let submission = device
            .queue()
            .submit_copies(&[HalCopy::ClearTexture(clear_test_request(
                &texture,
                HalTextureAspect::StencilOnly,
                0,
            ))])
            .unwrap();
        device.queue().wait_for_submission(submission).unwrap();
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::StencilOnly, 0, 4, 4),
            vec![0; 16]
        );
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::DepthOnly, 0, 16, 4),
            1.0f32.to_ne_bytes().repeat(16)
        );
    }

    #[test]
    #[cfg(feature = "metal")]
    #[ignore = "manual real Metal backend test"]
    fn metal_clear_texture_zeroes_multisampled_color() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        let resolve = device.create_texture(&descriptor).unwrap();
        descriptor.sample_count = 4;
        let texture = device.create_texture(&descriptor).unwrap();
        let pass = MTLRenderPassDescriptor::new();
        let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        color.setTexture(Some(texture.inner().unwrap()));
        color.setLoadAction(MTLLoadAction::Clear);
        color.setStoreAction(MTLStoreAction::Store);
        color.setClearColor(MTLClearColor {
            red: 1.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        });
        let command = device.queue().inner.commandBuffer().unwrap();
        command
            .renderCommandEncoderWithDescriptor(&pass)
            .unwrap()
            .endEncoding();
        finish_clear_test_commands(&command);
        color.setLoadAction(MTLLoadAction::Load);
        color.setStoreAction(MTLStoreAction::StoreAndMultisampleResolve);
        color.setResolveTexture(Some(resolve.inner().unwrap()));
        let command = device.queue().inner.commandBuffer().unwrap();
        command
            .renderCommandEncoderWithDescriptor(&pass)
            .unwrap()
            .endEncoding();
        finish_clear_test_commands(&command);
        assert_eq!(
            read_clear_test_texture(&device, &resolve, HalTextureAspect::All, 0, 16, 4),
            [255, 0, 0, 255].repeat(16)
        );
        let submission = device
            .queue()
            .submit_copies(&[HalCopy::ClearTexture(clear_test_request(
                &texture,
                HalTextureAspect::All,
                0,
            ))])
            .unwrap();
        device.queue().wait_for_submission(submission).unwrap();
        let command = device.queue().inner.commandBuffer().unwrap();
        command
            .renderCommandEncoderWithDescriptor(&pass)
            .unwrap()
            .endEncoding();
        finish_clear_test_commands(&command);
        assert_eq!(
            read_clear_test_texture(&device, &resolve, HalTextureAspect::All, 0, 16, 4),
            vec![0; 64]
        );
    }

    #[test]
    #[cfg(feature = "metal")]
    #[ignore = "manual real Metal backend test"]
    fn metal_clear_texture_zeroes_bc1_mip_and_keeps_canary_mip() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        descriptor.format = HalTextureFormat::Bc1RgbaUnorm;
        descriptor.width = 8;
        descriptor.height = 8;
        descriptor.mip_level_count = 2;
        descriptor.usage.render_attachment = false;
        let texture = device.create_texture(&descriptor).unwrap();
        let buffer = device
            .create_buffer(4096, HalBufferUsage::default())
            .unwrap();
        buffer.write(0, &[0xa5; 4096]).unwrap();
        let copies = [
            HalCopy::BufferToTexture(clear_test_copy(&texture, &buffer, HalTextureAspect::All, 0)),
            HalCopy::BufferToTexture(clear_test_copy(&texture, &buffer, HalTextureAspect::All, 1)),
        ];
        let submission = device.queue().submit_copies(&copies).unwrap();
        device.queue().wait_for_submission(submission).unwrap();
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::All, 1, 8, 1),
            vec![0xa5; 8]
        );
        let submission = device
            .queue()
            .submit_copies(&[HalCopy::ClearTexture(clear_test_request(
                &texture,
                HalTextureAspect::All,
                1,
            ))])
            .unwrap();
        device.queue().wait_for_submission(submission).unwrap();
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::All, 1, 8, 1),
            vec![0; 8]
        );
        assert_eq!(
            read_clear_test_texture(&device, &texture, HalTextureAspect::All, 0, 16, 2),
            vec![0xa5; 32]
        );
    }

    #[test]
    fn per_stage_slots_only_binds_visible_render_stages() {
        assert_eq!(per_stage_slots(Some(1), Some(2)), (Some(1), Some(2)));
        assert_eq!(per_stage_slots(Some(1), None), (Some(1), None));
        assert_eq!(per_stage_slots(None, Some(2)), (None, Some(2)));
        assert_eq!(per_stage_slots(None, None), (None, None));
    }

    /// Constructs a minimal `MetalBuffer` stub usable in unit tests.
    /// `inner` is `None` so GPU calls will fail, but `size()` works.
    fn make_metal_buffer(size: u64) -> MetalBuffer {
        MetalBuffer {
            inner: None,
            mapped_ptr: None,
            size,
        }
    }

    /// Constructs a `HalBoundBuffer` backed by a Metal buffer stub.
    fn make_vertex_bound_buffer(metal_index: u32, size: u64, offset: u64) -> HalBoundBuffer {
        HalBoundBuffer {
            group: 0,
            binding: metal_index,
            metal_index,
            vertex_metal_index: None,
            fragment_metal_index: None,
            buffer: HalBuffer::Metal(make_metal_buffer(size)),
            offset,
            size: u64::MAX,
        }
    }

    /// `compose_vertex_stage_sizes` places storage-array sizes first, then vertex
    /// buffer effective sizes (buffer.size - offset) in metal_index order.
    #[test]
    fn compose_vertex_stage_sizes_orders_storage_then_vertex_and_subtracts_offset() {
        // No storage-array bindings; two vertex buffers at metal slots 5 and 8.
        let storage_bindings: Vec<HalMslBufferSizeBinding> = Vec::new();
        let bind_buffers: Vec<HalBoundBuffer> = Vec::new();
        let vertex_buffer_metal_indices = vec![5u32, 8u32];
        // slot 5: size=256, offset=16 → effective=240
        // slot 8: size=1024, offset=0  → effective=1024
        let vertex_buffers = vec![
            make_vertex_bound_buffer(5, 256, 16),
            make_vertex_bound_buffer(8, 1024, 0),
        ];

        let sizes = compose_vertex_stage_sizes(
            &storage_bindings,
            &bind_buffers,
            &vertex_buffer_metal_indices,
            &vertex_buffers,
        )
        .expect("compose must succeed");

        assert_eq!(sizes, vec![240u32, 1024u32]);
    }

    /// Missing vertex-buffer binding (no matching metal_index) contributes 0.
    #[test]
    fn compose_vertex_stage_sizes_missing_binding_contributes_zero() {
        let sizes = compose_vertex_stage_sizes(
            &[],
            &[],
            &[3u32], // no vertex buffer at slot 3
            &[],
        )
        .expect("compose must succeed");

        assert_eq!(sizes, vec![0u32]);
    }

    /// Vertex buffer sizes are appended AFTER any storage-array sizes.
    #[test]
    fn compose_vertex_stage_sizes_storage_entries_precede_vertex_entries() {
        // An unbound storage-array binding contributes 0; the vertex buffer contributes 64.
        let vertex_buffer_metal_indices = vec![2u32];
        let vertex_buffers = vec![make_vertex_bound_buffer(2, 64, 0)];
        // Storage binding references group=0,binding=99 which has no matching entry in bind_buffers
        // → msl_buffer_sizes returns 0 for it.
        let storage_bindings = vec![HalMslBufferSizeBinding::new(0, 99)];
        let bind_buffers: Vec<HalBoundBuffer> = Vec::new();

        let sizes = compose_vertex_stage_sizes(
            &storage_bindings,
            &bind_buffers,
            &vertex_buffer_metal_indices,
            &vertex_buffers,
        )
        .expect("compose must succeed");

        assert_eq!(sizes, vec![0, 64]);
    }

    /// Effective size saturates at u32::MAX for a very large buffer.
    #[test]
    fn compose_vertex_stage_sizes_clamps_large_buffer_to_u32_max() {
        let vertex_buffer_metal_indices = vec![0u32];
        // Buffer larger than u32::MAX.
        let vertex_buffers = vec![make_vertex_bound_buffer(0, u64::from(u32::MAX) + 1, 0)];

        let sizes =
            compose_vertex_stage_sizes(&[], &[], &vertex_buffer_metal_indices, &vertex_buffers)
                .expect("compose must succeed");

        assert_eq!(sizes, vec![u32::MAX]);
    }

    #[test]
    fn msl_buffer_size_u32_rejects_overflow() {
        assert_eq!(
            msl_buffer_size_u32(u32::MAX as u64).expect("u32 max should fit"),
            u32::MAX
        );
        let error =
            msl_buffer_size_u32(u64::from(u32::MAX) + 1).expect_err("overflow must be rejected");
        assert!(matches!(
            error,
            HalError::BufferOperationFailed {
                backend: "metal",
                message: "MSL buffer size exceeds u32"
            }
        ));
    }

    #[test]
    fn texture_views_match_requires_same_texture_and_complete_view_description() {
        let device = crate::noop::NoopDevice::new();
        let plane0 = HalBoundTexture {
            group: 0,
            binding: 0,
            metal_index: 4,
            vertex_metal_index: Some(10),
            fragment_metal_index: Some(20),
            texture: HalTexture::Noop(
                device
                    .create_texture(&texture_descriptor())
                    .expect("Noop texture"),
            ),
            format: HalTextureFormat::Rgba8Unorm,
            dimension: HalTextureViewDimension::D2,
            base_mip_level: 0,
            mip_level_count: 1,
            base_array_layer: 0,
            array_layer_count: 1,
            aspect: HalTextureAspect::All,
            swizzle: HalTextureComponentSwizzle::default(),
            storage_access: None,
        };
        let plane1 = HalBoundTexture {
            metal_index: 5,
            vertex_metal_index: Some(11),
            fragment_metal_index: Some(21),
            ..plane0.clone()
        };
        // Stand-in identities keep this comparison test independent of a Metal device.
        let identities = [0u8, 1u8];
        let texture0 = std::ptr::from_ref(&identities[0]).cast();
        let texture1 = std::ptr::from_ref(&identities[1]).cast();
        assert!(texture_views_match(texture0, &plane0, texture0, &plane1));
        assert!(!texture_views_match(texture0, &plane0, texture1, &plane1));

        let mut different_views = vec![plane1; 8];
        different_views[0].format = HalTextureFormat::R8Unorm;
        different_views[1].dimension = HalTextureViewDimension::D2Array;
        different_views[2].base_mip_level = 1;
        different_views[3].mip_level_count = 2;
        different_views[4].base_array_layer = 1;
        different_views[5].array_layer_count = 2;
        different_views[6].aspect = HalTextureAspect::DepthOnly;
        different_views[7].swizzle.r = HalComponentSwizzle::B;
        for view in different_views {
            assert!(!texture_views_match(texture0, &plane0, texture0, &view));
        }
    }

    #[test]
    fn metal_texture_swizzle_channels_maps_texture_component_swizzle() {
        let channels = metal_texture_swizzle_channels(&HalTextureComponentSwizzle {
            r: HalComponentSwizzle::Zero,
            g: HalComponentSwizzle::One,
            b: HalComponentSwizzle::B,
            a: HalComponentSwizzle::A,
        });

        assert_eq!(channels.red, MTLTextureSwizzle::Zero);
        assert_eq!(channels.green, MTLTextureSwizzle::One);
        assert_eq!(channels.blue, MTLTextureSwizzle::Blue);
        assert_eq!(channels.alpha, MTLTextureSwizzle::Alpha);
    }

    #[test]
    #[ignore = "manual real Metal backend test"]
    fn metal_texture_view_uses_multisample_type_for_msaa_d2_source() {
        let device = metal_device();
        let mut descriptor = texture_descriptor();
        descriptor.sample_count = 4;
        let texture = device
            .create_texture(&descriptor)
            .expect("Metal texture allocation should succeed");
        let binding = HalBoundTexture {
            group: 0,
            binding: 0,
            metal_index: 0,
            vertex_metal_index: None,
            fragment_metal_index: None,
            texture: HalTexture::Metal(texture.clone()),
            format: descriptor.format,
            dimension: HalTextureViewDimension::D2,
            base_mip_level: 0,
            mip_level_count: 1,
            base_array_layer: 0,
            array_layer_count: 1,
            aspect: HalTextureAspect::All,
            swizzle: HalTextureComponentSwizzle::default(),
            storage_access: None,
        };

        let view = metal_texture_view(&texture, &binding)
            .expect("multisampled D2 texture view should allocate");
        assert_eq!(view.textureType(), MTLTextureType::Type2DMultisample);
    }

    #[cfg(feature = "tiled")]
    fn subpass_attachment(texture: HalTexture) -> HalSubpassColorAttachment {
        HalSubpassColorAttachment {
            resource: HalSubpassAttachmentResource::Persistent {
                texture,
                view_format: HalTextureFormat::Rgba8Unorm,
                mip_level: 0,
                array_layer: 0,
                resolve_view_format: None,
                resolve_mip_level: 0,
                resolve_array_layer: 0,
                resolve_target: None,
            },
            load_op: HalRenderLoadOp::Clear,
            store: true,
            clear_color: [0.25, 0.5, 0.75, 1.0],
        }
    }

    #[cfg(feature = "tiled")]
    fn two_subpass_shared_color_command(
        color_attachments: Vec<HalSubpassColorAttachment>,
    ) -> HalSubpassRenderPassCommand {
        HalSubpassRenderPassCommand {
            layout: HalSubpassPassLayout {
                color_attachments: vec![HalSubpassAttachmentLayout {
                    format: HalTextureFormat::Rgba8Unorm,
                    sample_count: 1,
                }],
                depth_stencil_attachment: None,
                subpasses: vec![
                    HalSubpassLayout {
                        color_attachment_indices: vec![0],
                        uses_depth_stencil: false,
                        input_attachments: Vec::new(),
                    },
                    HalSubpassLayout {
                        color_attachment_indices: vec![0],
                        uses_depth_stencil: false,
                        input_attachments: vec![HalSubpassInputAttachment {
                            group: 0,
                            binding: 0,
                            source_subpass: 0,
                            source_attachment: 0,
                        }],
                    },
                ],
                dependencies: Vec::new(),
            },
            extent: HalExtent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            color_attachments,
            depth_stencil_attachment: None,
            draws: Vec::new(),
        }
    }

    #[test]
    #[cfg(feature = "tiled")]
    fn subpass_color_attachment_indices_dedupes_shared_color_slot() {
        let command = two_subpass_shared_color_command(Vec::new());

        assert_eq!(subpass_color_attachment_indices(&command), vec![0]);
    }

    #[test]
    #[cfg(all(feature = "noop", feature = "tiled"))]
    fn subpass_render_pass_descriptor_rejects_unsupported_attachment_resource() {
        let texture = crate::noop::NoopDevice::new()
            .create_texture(&texture_descriptor())
            .expect("Noop texture allocation should succeed");
        let command =
            two_subpass_shared_color_command(vec![subpass_attachment(HalTexture::Noop(texture))]);

        let error = subpass_render_pass_descriptor(&command)
            .expect_err("unsupported attachment resource should be rejected");
        assert!(matches!(
            error,
            HalError::BufferOperationFailed {
                backend: "metal",
                message: "render target is not Metal-backed"
            }
        ));
    }

    /// User-only block (no frag-depth clamp): the user prefix is copied, the
    /// rest of the snapshot is not, and the non-constant-zero word stays 0.
    #[test]
    fn compose_metal_immediates_block_copies_user_prefix_when_no_clamp() {
        let user_data: Vec<u8> = (1..=64u8).collect();
        let immediates = HalMslImmediates::new(30, 32, 16, None, None);

        let block =
            compose_metal_immediates_block(&user_data, immediates, None, &[]).expect("compose");

        assert_eq!(block.len(), 32);
        assert_eq!(&block[0..16], &user_data[0..16]);
        assert_eq!(&block[16..20], &[0u8; 4], "non-constant zero must be 0");
        assert_eq!(&block[20..], &[0u8; 12]);
    }

    /// User + clamp: user bytes occupy `[0, frag_depth_clamp_offset)`, the
    /// clamp range (from the viewport) lands at
    /// `[frag_depth_clamp_offset, frag_depth_clamp_offset + 8)`, and no user
    /// bytes beyond the clamp offset leak into the block (Dawn
    /// `RenderImmediates` layout: user prefix, then `ClampFragDepthArgs`).
    #[test]
    fn compose_metal_immediates_block_appends_clamp_range_after_user_prefix() {
        let user_data: Vec<u8> = (1..=64u8).collect();
        let immediates = HalMslImmediates::new(30, 32, 16, Some(16), None);
        let viewport = HalViewport {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            min_depth: 0.25,
            max_depth: 0.75,
        };

        let block = compose_metal_immediates_block(&user_data, immediates, Some(viewport), &[])
            .expect("compose");

        assert_eq!(block.len(), 32);
        assert_eq!(&block[0..16], &user_data[0..16]);
        assert_eq!(&block[16..20], &0.25f32.to_ne_bytes());
        assert_eq!(&block[20..24], &0.75f32.to_ne_bytes());
        assert_eq!(&block[24..], &[0u8; 8], "non-constant zero must be 0");
    }

    /// A clamp-only pipeline (no user immediates reserved,
    /// `frag_depth_clamp_offset == Some(0)`) gets the clamp range at the
    /// start of the block.
    #[test]
    fn compose_metal_immediates_block_clamp_only_pipeline_puts_range_at_block_start() {
        let immediates = HalMslImmediates::new(30, 16, 0, Some(0), None);
        let viewport = HalViewport {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            min_depth: 0.1,
            max_depth: 0.9,
        };

        let block =
            compose_metal_immediates_block(&[], immediates, Some(viewport), &[]).expect("compose");

        assert_eq!(block.len(), 16);
        assert_eq!(&block[0..4], &0.1f32.to_ne_bytes());
        assert_eq!(&block[4..8], &0.9f32.to_ne_bytes());
    }

    /// No viewport override at draw time falls back to the full depth range
    /// `[0.0, 1.0]`.
    #[test]
    fn compose_metal_immediates_block_defaults_clamp_range_without_viewport() {
        let immediates = HalMslImmediates::new(30, 16, 0, Some(0), None);

        let block = compose_metal_immediates_block(&[], immediates, None, &[]).expect("compose");

        assert_eq!(&block[0..4], &0.0f32.to_ne_bytes());
        assert_eq!(&block[4..8], &1.0f32.to_ne_bytes());
    }

    /// Sizes-only stage (R4): no user bytes and no clamp, yet the block
    /// carries the sizes after the non-constant-zero word.
    #[test]
    fn compose_metal_immediates_block_sizes_only_stage() {
        let immediates = HalMslImmediates::new(30, 16, 0, None, Some(4));

        let block =
            compose_metal_immediates_block(&[], immediates, None, &[240, 1024]).expect("compose");

        assert_eq!(block.len(), 16);
        assert_eq!(&block[0..4], &[0u8; 4], "non-constant zero must be 0");
        assert_eq!(&block[4..8], &240u32.to_ne_bytes());
        assert_eq!(&block[8..12], &1024u32.to_ne_bytes());
    }

    /// Subpass-style delivery (R7): an empty user snapshot still gets the
    /// clamp range and the sizes, and the reserved user region reads as 0.
    #[test]
    fn compose_metal_immediates_block_empty_user_data_still_delivers_clamp_and_sizes() {
        let immediates = HalMslImmediates::new(30, 32, 8, Some(8), Some(20));
        let viewport = HalViewport {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            min_depth: 0.25,
            max_depth: 0.75,
        };

        let block = compose_metal_immediates_block(&[], immediates, Some(viewport), &[77])
            .expect("compose");

        assert_eq!(&block[0..8], &[0u8; 8]);
        assert_eq!(&block[8..12], &0.25f32.to_ne_bytes());
        assert_eq!(&block[12..16], &0.75f32.to_ne_bytes());
        assert_eq!(&block[16..20], &[0u8; 4], "non-constant zero must be 0");
        assert_eq!(&block[20..24], &77u32.to_ne_bytes());
    }

    /// Sizes that do not fit the block are an error, not a panic.
    #[test]
    fn compose_metal_immediates_block_rejects_sizes_past_block_end() {
        let immediates = HalMslImmediates::new(30, 16, 0, None, Some(4));

        let error = compose_metal_immediates_block(&[], immediates, None, &[1, 2, 3, 4])
            .expect_err("sizes past the block end must be rejected");

        assert!(matches!(
            error,
            HalError::BufferOperationFailed {
                backend: "metal",
                message: "MSL buffer sizes exceed the immediate block"
            }
        ));
    }
}
