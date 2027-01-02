//! Erased-kind texture creation for tests that upload inputs.

use ephekta::ngpu::api::device::Device;

/// Erased-kind texture, the form ephekta accepts from callers.
pub type Texture<'d> =
    ephekta::ngpu::api::resource::Texture<'d, ephekta::ngpu::api::resource::AnyTextureKind>;

/// Create a texture of the given runtime kind, erased for storage.
pub fn create_texture<'d>(
    device: &Device<'d>,
    label: Option<&str>,
    size: [u32; 2],
    format: ephekta::ngpu::api::resource::TextureFormat,
    kind: ephekta::ngpu::api::resource::TextureKind,
    flags: ephekta::ngpu::api::resource::TextureFlags,
    mip_levels: u32,
) -> Result<Texture<'d>, ephekta::ngpu::api::error::NgpuError> {
    use ephekta::ngpu::api::device::SlotPolicy;
    use ephekta::ngpu::api::resource::{
        DirectInterpolatedKind, DirectKind, Extent2D, InterpolatedKind, MipLevels, SampledFormat,
        StorageFormat, TextureDesc, TextureKind,
    };
    let extent = Extent2D::new(
        std::num::NonZeroU32::new(size[0]).expect("nonzero width"),
        std::num::NonZeroU32::new(size[1]).expect("nonzero height"),
    );
    let mip_levels = MipLevels::Count(std::num::NonZeroU32::new(mip_levels).expect("nonzero mips"));
    let texture = match kind {
        TextureKind::Interpolated => device
            .create_texture(
                SlotPolicy::Wait,
                &TextureDesc {
                    label,
                    extent,
                    kind: InterpolatedKind {
                        format: SampledFormat::from_texture_format(format).expect("sampled format"),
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
                        format: StorageFormat::from_texture_format(format).expect("storage format"),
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
                        format: StorageFormat::from_texture_format(format).expect("storage format"),
                    },
                    flags,
                    mip_levels,
                },
            )?
            .erase_kind(),
    };
    Ok(texture)
}
