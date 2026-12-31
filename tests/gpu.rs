//! GPU pixel tests against the CPU reference (`ephekta::reference`).
//! Skipped without an adapter and on the Apple Paravirtual device
//! (see `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

#![cfg_attr(
    target_os = "linux",
    expect(
        clippy::duplicate_mod,
        reason = "each lavapipe-included test file declares `mod common`"
    )
)]

use std::time::Duration;

use ephekta::ngpu::api::{
    Device, NgpuError, Queue, RuntimeFeatures, Texture, TextureDataLayout, TextureDesc,
    TextureFlags, TextureFormat, TextureKind,
};

mod common;

// The lavapipe CI job runs only `--test gpu` (on Linux), so pull the
// other GPU test files in as modules there; otherwise post, lighting,
// phase 6, and history-reset tests never run on lavapipe. The Linux
// gate keeps Windows/macOS from running them twice, since their own
// test binaries already run there. On plain Linux without an adapter
// the included copies skip like the originals.
#[cfg(target_os = "linux")]
#[path = "cv.rs"]
mod cv;
#[cfg(target_os = "linux")]
#[path = "cv_depth_tsdf.rs"]
mod cv_depth_tsdf;
#[cfg(target_os = "linux")]
#[path = "cv_enhance.rs"]
mod cv_enhance;
#[cfg(target_os = "linux")]
#[path = "cv_region.rs"]
mod cv_region;
#[cfg(target_os = "linux")]
#[path = "cv_sift.rs"]
mod cv_sift;
#[cfg(target_os = "linux")]
#[path = "cv_transform.rs"]
mod cv_transform;
#[cfg(target_os = "linux")]
#[path = "frame_stats.rs"]
mod frame_stats;
#[cfg(target_os = "linux")]
#[path = "history_reset.rs"]
mod history_reset;
#[cfg(target_os = "linux")]
#[path = "lighting.rs"]
mod lighting;
#[cfg(target_os = "linux")]
#[path = "phase6.rs"]
mod phase6;
#[cfg(target_os = "linux")]
#[path = "post.rs"]
mod post;

use common::gpu;
use ephekta::reference;
use ephekta::{
    Blend, ChromaSiting, ColorMeta, CropRect, Ephekta, Error, ExternalHandle, FrameDesc,
    HdrMetadata, ImportedFrame, ImportedTexture, LayerSource, Light, LightingOptions, LitQuad,
    MasteringDisplay, Output, PlanarOutputDesc, PlanarVideoFrame, Range, ShadowMode, ToneMap,
    Transform, VideoFormat, WorkingSpace,
};

fn linear_desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc::new(size)
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

fn assert_close(actual: [f32; 4], expected: [f32; 3], tol: f32) {
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() < tol,
            "channel {i}: {actual:?} vs {expected:?}"
        );
    }
}

#[path = "gpu/basic.rs"]
mod basic;
#[path = "gpu/effects_rt.rs"]
mod effects_rt;
#[path = "gpu/import_target.rs"]
mod import_target;
#[path = "gpu/pattern.rs"]
mod pattern;
#[path = "gpu/planar.rs"]
mod planar;

fn try_target_texture(
    device: &Device,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    mip_levels: u32,
) -> Result<Texture, NgpuError> {
    device.create_texture(&TextureDesc {
        label: Some("ephekta-test-output-target"),
        width: size[0],
        height: size[1],
        format,
        kind,
        flags: TextureFlags::COPY_SRC,
        mip_levels,
    })
}

fn target_texture(
    device: &Device,
    size: [u32; 2],
    format: TextureFormat,
    kind: TextureKind,
    mip_levels: u32,
) -> Texture {
    try_target_texture(device, size, format, kind, mip_levels).expect("target texture")
}

fn solid_texture(device: &Device, queue: &Queue, px: [f32; 4]) -> Texture {
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-test-solid"),
            width: 4,
            height: 4,
            format: TextureFormat::Rgba32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })
        .expect("texture");
    let mut raw = Vec::new();
    for _ in 0..16 {
        for v in px {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    queue
        .write_texture(
            &texture,
            &raw,
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
        )
        .expect("upload");
    texture
}
/// Upload an `Rgba32Float` texture from row-major pixels.
fn pattern_texture(device: &Device, queue: &Queue, size: [u32; 2], pixels: &[[f32; 4]]) -> Texture {
    assert_eq!(pixels.len(), (size[0] * size[1]) as usize);
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("ephekta-test-pattern"),
            width: size[0],
            height: size[1],
            format: TextureFormat::Rgba32Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })
        .expect("texture");
    let mut raw = Vec::with_capacity(pixels.len() * 16);
    for px in pixels {
        for v in px {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    queue
        .write_texture(
            &texture,
            &raw,
            &TextureDataLayout {
                mip_level: 0,
                x: 0,
                y: 0,
                width: size[0],
                height: size[1],
            },
        )
        .expect("upload");
    texture
}
