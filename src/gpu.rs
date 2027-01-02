//! Internal ngpu type aliases and creation helpers.
//!
//! ephekta stores ngpu resources in their erased-kind form
//! (`AnyBufferKind` / `AnyTextureKind`): the kind is a runtime
//! fact here because pooled and caller-supplied textures mix
//! kinds in one collection. The device brand `'d` is never
//! erased: every ephekta type holding an ngpu resource carries
//! it, so resources from another device cannot be expressed.

use std::num::{NonZeroU32, NonZeroU64};

use ngpu::api::device::{Device, SlotPolicy};
use ngpu::api::resource::{
    AnyAccess, AnyBufferKind, AnyCategory, AnyTextureKind, BufferDesc, BufferUsage,
    DirectInterpolatedKind, DirectKind, Extent2D, InterpolatedKind, MemoryPlacement, MipLevels,
    SampledFormat, ScatteredKind, StorageFormat, TextureDesc, TextureFlags, TextureFormat,
    TextureKind,
};

use crate::{Error, Result};

/// Erased-kind buffer on device brand `'d`.
pub type Buffer<'d> = ngpu::api::resource::Buffer<'d, AnyBufferKind>;
/// Erased-kind texture on device brand `'d`.
pub type Texture<'d> = ngpu::api::resource::Texture<'d, AnyTextureKind>;
/// Erased bindless id on device brand `'d`.
pub type BindlessId<'d> = ngpu::api::resource::BindlessId<'d, AnyCategory, AnyAccess>;
/// Ordinary command encoder on device brand `'d`.
pub type CommandEncoder<'d> = ngpu::api::encoder::CommandEncoder<'d>;
/// Erased-signature compute pipeline on device brand `'d`.
pub type ComputePipeline<'d> =
    ngpu::api::pipeline::ComputePipeline<'d, ngpu::api::pipeline::AnySignature>;
/// Erased-kind pooled texture on device brand `'d`.
pub type PooledTexture<'d> = ngpu::api::pool::PooledTexture<'d, AnyTextureKind>;

fn nonzero_u64(value: u64) -> Result<NonZeroU64> {
    NonZeroU64::new(value).ok_or(Error::InvalidResource("zero size"))
}

fn nonzero_u32(value: u32) -> Result<NonZeroU32> {
    NonZeroU32::new(value).ok_or(Error::InvalidResource("zero size"))
}

/// Create a scattered device-local buffer, erased to the stored form.
pub fn create_buffer<'d>(
    device: &Device<'d>,
    label: Option<&str>,
    size: u64,
    element_stride: u32,
    usage: BufferUsage,
) -> Result<Buffer<'d>> {
    Ok(device
        .create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label,
                size: nonzero_u64(size)?,
                kind: ScatteredKind {
                    element_stride: NonZeroU32::new(element_stride),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage,
            },
        )?
        .erase_kind())
}

/// Create a scattered buffer with initial contents (synchronous
/// upload), erased to the stored form.
pub fn create_buffer_init<'d>(
    device: &Device<'d>,
    label: Option<&str>,
    contents: &[u8],
    element_stride: u32,
    usage: BufferUsage,
) -> Result<Buffer<'d>> {
    Ok(device
        .create_buffer_init_sync(
            SlotPolicy::Wait,
            &ngpu::api::resource::BufferInitDesc {
                label,
                contents,
                kind: ScatteredKind {
                    element_stride: NonZeroU32::new(element_stride),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage,
            },
        )?
        .erase_kind())
}

/// Texture descriptor in the erased stored form, from the runtime
/// format/kind pair ephekta works with.
pub fn texture_desc(
    label: Option<&str>,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    mip_levels: u32,
) -> Result<TextureDesc<'_, AnyTextureKind>> {
    let kind_desc = match kind {
        TextureKind::Interpolated => ngpu::api::resource::TextureKindDesc::Interpolated {
            format: SampledFormat::from_texture_format(format)
                .ok_or(Error::InvalidResource("unsupported sampled format"))?,
        },
        TextureKind::Direct => ngpu::api::resource::TextureKindDesc::Direct {
            format: StorageFormat::from_texture_format(format)
                .ok_or(Error::InvalidResource("unsupported storage format"))?,
        },
        TextureKind::DirectInterpolated => {
            ngpu::api::resource::TextureKindDesc::DirectInterpolated {
                format: StorageFormat::from_texture_format(format)
                    .ok_or(Error::InvalidResource("unsupported storage format"))?,
            }
        }
    };
    Ok(TextureDesc {
        label,
        extent: Extent2D::new(nonzero_u32(size[0])?, nonzero_u32(size[1])?),
        kind: AnyTextureKind(kind_desc),
        flags,
        mip_levels: MipLevels::Count(nonzero_u32(mip_levels)?),
    })
}

/// Create a texture, erased to the stored form. The typed kind is
/// proven at creation and erased only for storage.
pub fn create_texture<'d>(
    device: &Device<'d>,
    label: Option<&str>,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    mip_levels: u32,
) -> Result<Texture<'d>> {
    let extent = Extent2D::new(nonzero_u32(size[0])?, nonzero_u32(size[1])?);
    let mip_levels = MipLevels::Count(nonzero_u32(mip_levels)?);
    let texture = match kind {
        TextureKind::Interpolated => device
            .create_texture(
                SlotPolicy::Wait,
                &TextureDesc {
                    label,
                    extent,
                    kind: InterpolatedKind {
                        format: SampledFormat::from_texture_format(format)
                            .ok_or(Error::InvalidResource("unsupported sampled format"))?,
                    },
                    flags,
                    mip_levels,
                },
            )?
            .erase_kind(),
        TextureKind::Direct => device
            .create_texture(
                SlotPolicy::Wait,
                &TextureDesc {
                    label,
                    extent,
                    kind: DirectKind {
                        format: StorageFormat::from_texture_format(format)
                            .ok_or(Error::InvalidResource("unsupported storage format"))?,
                    },
                    flags,
                    mip_levels,
                },
            )?
            .erase_kind(),
        TextureKind::DirectInterpolated => device
            .create_texture(
                SlotPolicy::Wait,
                &TextureDesc {
                    label,
                    extent,
                    kind: DirectInterpolatedKind {
                        format: StorageFormat::from_texture_format(format)
                            .ok_or(Error::InvalidResource("unsupported storage format"))?,
                    },
                    flags,
                    mip_levels,
                },
            )?
            .erase_kind(),
    };
    Ok(texture)
}

/// Begin a labeled command encoder.
pub fn encoder<'d>(device: &Device<'d>, label: Option<&str>) -> CommandEncoder<'d> {
    device.create_command_encoder(&ngpu::api::encoder::CommandEncoderDesc { label })
}

/// Acquire a pooled texture with exact descriptor matching (the
/// pre-ngpu-pool behavior), erased to the stored form.
pub fn acquire_pooled<'d>(
    pool: &ngpu::api::pool::TexturePool<'d>,
    label: Option<&str>,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    mip_levels: u32,
) -> Result<PooledTexture<'d>> {
    let desc = texture_desc(label, size, format, kind, flags, mip_levels)?;
    Ok(pool.acquire(
        SlotPolicy::Wait,
        ngpu::api::pool::TexturePoolFit::Exact,
        &desc,
    )?)
}

/// Begin a labeled compute pass.
pub fn begin_compute<'d, 'a>(
    encoder: &'a mut CommandEncoder<'d>,
    label: Option<&str>,
) -> ngpu::api::encoder::ComputePass<'d, 'a, ngpu::api::encoder::NoPipeline> {
    encoder.begin_compute_pass(&ngpu::api::encoder::ComputePassDesc { label })
}

/// Runtime workgroup count, checked against the per-dimension
/// limit ngpu expresses in the type. Counts past the limit are
/// an error, never a clamped (silently partial) dispatch.
pub fn workgroups(count: u32) -> Result<ngpu::api::encoder::WorkgroupCount> {
    ngpu::api::encoder::WorkgroupCount::from_u32(count)
        .ok_or(Error::InvalidResource("workgroup count past the limit"))
}

/// Clear a whole buffer. ephekta's cleared buffers are counters
/// and histograms whose sizes are multiples of four by
/// construction; anything else is an error, not a partial clear.
pub fn clear_buffer<'d>(encoder: &mut CommandEncoder<'d>, buffer: &Buffer<'d>) -> Result<()> {
    let slice = ngpu::api::resource::BufferSlice::whole(buffer)
        .try_aligned::<4>()
        .ok_or(Error::InvalidResource("clear size not a multiple of four"))?;
    encoder.clear_buffer(&slice);
    Ok(())
}
