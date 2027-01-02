//! TSDF fusion (slice 5): projective integration of depth
//! images into a dense truncated signed-distance volume, and
//! raycasting of depth/normal maps back out of it.
//!
//! The volume is a bounded dense grid of voxels
//! (`tsdf`, `weight`) in one GPU buffer; voxel `(x, y, z)`
//! has centre `origin + (voxel + 0.5) * voxel_size`, x
//! fastest. Kornia-3d's volume is a sparse hash of blocks
//! over an unbounded grid; ephekta keeps its per-voxel math
//! and bounds the grid instead, so integration is one thread
//! per voxel with no allocation pass, and the caller sizes
//! the grid to the scene. The math — projective signed
//! distance `d - z`, truncation, running-mean update with a
//! capped weight, ray marching in voxel steps to the first
//! `+ -> -` crossing, trilinear-gradient normals — follows
//! kornia-3d and kornia-oxide-kernels' `tsdf_core`, adapted
//! from kornia-rs (<https://github.com/kornia/kornia-rs>),
//! licensed under the Apache License, Version 2.0; see
//! `NOTICE` in the repository root.
//!
//! Poses are row-major `[f32; 12]` rigid transforms
//! (`[r00, r01, r02, tx, r10, ...]`), named by the frame
//! they produce: `sensor_from_volume` maps a volume-frame
//! point into the depth sensor's frame. Camera pose
//! estimation is the caller's; nothing here reads back to
//! the CPU except the explicit verification paths
//! ([`TsdfVolume::read_voxels`], [`RaycastMaps::read_normals`],
//! and [`GrayImage::read_pixels`] on the raycast depth).

use crate::gpu::{Buffer, Texture};
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess, TextureFlags, TextureFormat, TextureKind};

use super::{DepthIntrinsics, GrayImage};
use crate::{Ephekta, Error, PipelineKind, Result};

mod readback;

pub use readback::RaycastMaps;

/// Most voxels in one volume: 8M voxels is a 128 MiB buffer.
const MAX_VOXELS: u64 = 1 << 23;

/// A dense TSDF volume on the GPU. Create with
/// [`Ephekta::cv_tsdf_volume`], fold depth images in with
/// [`Ephekta::cv_tsdf_integrate`], and render views out with
/// [`Ephekta::cv_tsdf_raycast`].
pub struct TsdfVolume<'d> {
    buffer: Buffer<'d>,
    dims: [u32; 3],
    voxel_size: f32,
    origin: [f32; 3],
    truncation: f32,
}

impl TsdfVolume<'_> {
    #[must_use]
    pub const fn dims(&self) -> [u32; 3] {
        self.dims
    }

    #[must_use]
    pub const fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    /// Volume-frame position of the grid's minimum corner.
    #[must_use]
    pub const fn origin(&self) -> [f32; 3] {
        self.origin
    }

    #[must_use]
    pub const fn truncation(&self) -> f32 {
        self.truncation
    }

    #[must_use]
    pub const fn voxel_count(&self) -> u32 {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
}

/// What [`Ephekta::cv_tsdf_raycast`] marches.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RaycastParams {
    /// Nearest camera z a ray marches, metres, `>= 0`.
    pub depth_min: f32,
    /// Farthest camera z a ray marches (exclusive), metres,
    /// `> depth_min`.
    pub depth_max: f32,
    /// Smallest voxel weight the ray may use, `>= 1`.
    pub weight_threshold: u32,
    /// Hard cap on march steps; `0` derives
    /// `2 * ceil((depth_max - depth_min) / voxel_size) + 2`
    /// from the volume, as kornia-3d's default does.
    pub max_steps: u32,
}

impl RaycastParams {
    /// Parameters with weight threshold 1 and the derived
    /// step cap.
    #[must_use]
    pub const fn new(depth_min: f32, depth_max: f32) -> Self {
        Self {
            depth_min,
            depth_max,
            weight_threshold: 1,
            max_steps: 0,
        }
    }

    #[must_use]
    pub const fn with_weight_threshold(mut self, weight_threshold: u32) -> Self {
        self.weight_threshold = weight_threshold;
        self
    }

    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    fn validate(&self) -> Result<()> {
        if !(self.depth_min >= 0.0 && self.depth_min.is_finite()) {
            return Err(Error::InvalidCv(
                "raycast depth_min must be finite and >= 0",
            ));
        }
        if !(self.depth_max > self.depth_min && self.depth_max.is_finite()) {
            return Err(Error::InvalidCv(
                "raycast depth_max must be finite and > depth_min",
            ));
        }
        if self.weight_threshold == 0 {
            return Err(Error::InvalidCv("raycast weight_threshold must be >= 1"));
        }
        Ok(())
    }
}

fn validate_pose(pose: &[f32; 12]) -> Result<()> {
    if pose.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::InvalidCv("pose entries must be finite"))
    }
}

impl<'d> Ephekta<'d> {
    /// Create a zeroed dense TSDF volume: `dims` voxels of
    /// `voxel_size` metres from `origin`, with signed
    /// distances truncated at `truncation` metres (kornia-3d
    /// conventionally uses a few voxel sizes).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a zero or oversized grid
    /// (over 8M voxels), a non-positive or non-finite
    /// `voxel_size`/`truncation`, or a non-finite `origin`;
    /// buffer creation or submit failure otherwise.
    pub fn cv_tsdf_volume(
        &self,
        dims: [u32; 3],
        voxel_size: f32,
        origin: [f32; 3],
        truncation: f32,
    ) -> Result<TsdfVolume<'d>> {
        let count = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        if dims.contains(&0) || count > MAX_VOXELS {
            return Err(Error::InvalidCv("TSDF grid must hold 1..=8M voxels"));
        }
        if !(voxel_size > 0.0 && voxel_size.is_finite()) {
            return Err(Error::InvalidCv("voxel_size must be finite and positive"));
        }
        if !(truncation > 0.0 && truncation.is_finite()) {
            return Err(Error::InvalidCv("truncation must be finite and positive"));
        }
        if !origin.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidCv("origin must be finite"));
        }
        let buffer = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-tsdf-volume"),
            count * 16,
            16,
            BufferUsage::COPY_SRC,
        )?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-tsdf-clear"));
        crate::gpu::clear_buffer(&mut encoder, &buffer)?;
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(TsdfVolume {
            buffer,
            dims,
            voxel_size,
            origin,
            truncation,
        })
    }

    /// Fold one depth image (metres) into `volume`. Each
    /// voxel centre is projected into the sensor frame by
    /// `sensor_from_volume`; voxels whose projective signed
    /// distance `d - z` is at least `-truncation` fold the
    /// normalised, clamped distance into their running mean,
    /// weight capped at `max_weight`. Samples outside
    /// `[depth_range[0], depth_range[1])` or missing
    /// (non-finite/non-positive) do not update. Fire and
    /// forget: later work on the queue is ordered after it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for invalid intrinsics, a
    /// non-finite pose, a bad depth range, or `max_weight`
    /// outside 1..=65535; dispatch failure otherwise.
    pub fn cv_tsdf_integrate(
        &self,
        volume: &TsdfVolume<'d>,
        depth: &GrayImage<'d>,
        intrinsics: DepthIntrinsics,
        sensor_from_volume: [f32; 12],
        depth_range: [f32; 2],
        max_weight: u32,
    ) -> Result<()> {
        let intrinsics = intrinsics.validate()?;
        validate_pose(&sensor_from_volume)?;
        if !(depth_range[0] >= 0.0 && depth_range[1] > depth_range[0] && depth_range[1].is_finite())
        {
            return Err(Error::InvalidCv(
                "depth range must be finite with 0 <= min < max",
            ));
        }
        if !(1..=65535).contains(&max_weight) {
            return Err(Error::InvalidCv("max_weight must be in 1..=65535"));
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "dims, sizes, and weights are exact in f32 at these caps"
        )]
        let rows = tsdf_rows(
            volume,
            intrinsics,
            &sensor_from_volume,
            [
                depth_range[0],
                depth_range[1],
                max_weight as f32,
                1.0 / volume.truncation,
            ],
            depth.size(),
            None,
            0,
        );
        let dst_depth = self.cv_create_gray([1, 1])?;
        let dst_normal = self.cv_create_normal([1, 1])?;
        self.cv_tsdf_dispatch(
            volume,
            &dst_depth,
            &dst_normal,
            depth,
            &rows,
            volume.voxel_count(),
            0,
        )
    }

    /// Raycast `volume` from a pinhole view of `size`:
    /// `volume_from_sensor` places the sensor in the volume
    /// frame. Returns depth and normal maps; see
    /// [`RaycastMaps`]. Fire and forget, like integration.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for invalid intrinsics, pose, or
    /// raycast parameters; [`Error::InvalidSize`] for a zero
    /// view axis; dispatch failure otherwise.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "step cap is clamped to u32 range before the cast"
    )]
    pub fn cv_tsdf_raycast(
        &self,
        volume: &TsdfVolume<'d>,
        size: [u32; 2],
        intrinsics: DepthIntrinsics,
        volume_from_sensor: [f32; 12],
        params: &RaycastParams,
    ) -> Result<RaycastMaps<'d>> {
        if size[0] == 0 || size[1] == 0 {
            return Err(Error::InvalidSize(size));
        }
        let intrinsics = intrinsics.validate()?;
        validate_pose(&volume_from_sensor)?;
        params.validate()?;
        let max_steps = if params.max_steps == 0 {
            let steps = (2.0 * f64::from(params.depth_max - params.depth_min)
                / f64::from(volume.voxel_size))
            .ceil()
                + 2.0;
            if steps < f64::from(u32::MAX) {
                steps as u32
            } else {
                u32::MAX
            }
        } else {
            params.max_steps
        };
        // Camera-from-volume rotation is the transpose of the
        // volume-from-sensor rotation (rigid pose).
        let p = &volume_from_sensor;
        let camera_rotation = [
            [p[0], p[4], p[8], 0.0],
            [p[1], p[5], p[9], 0.0],
            [p[2], p[6], p[10], 0.0],
        ];
        #[expect(
            clippy::cast_precision_loss,
            reason = "weight threshold is exact in f32 at practical caps"
        )]
        let rows = tsdf_rows(
            volume,
            intrinsics,
            &volume_from_sensor,
            [
                params.depth_min,
                params.depth_max,
                params.weight_threshold as f32,
                1.0 / volume.truncation,
            ],
            size,
            Some(&camera_rotation),
            max_steps,
        );
        let dst_depth = self.cv_create_gray(size)?;
        let dst_normal = self.cv_create_normal(size)?;
        let dummy_depth = self.cv_create_gray([1, 1])?;
        let count = size[0].saturating_mul(size[1]);
        self.cv_tsdf_dispatch(
            volume,
            &dst_depth,
            &dst_normal,
            &dummy_depth,
            &rows,
            count,
            1,
        )?;
        Ok(RaycastMaps {
            depth: dst_depth,
            normals: dst_normal,
        })
    }

    fn cv_create_normal(&self, size: [u32; 2]) -> Result<Texture<'d>> {
        crate::gpu::create_texture(
            &self.device,
            Some("ephekta-cv-raycast-normal"),
            [size[0], size[1]],
            TextureFormat::Rgba32Float,
            TextureKind::DirectInterpolated,
            TextureFlags::COPY_SRC,
            1,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one dispatch carries volume, outputs, depth, params, and mode"
    )]
    fn cv_tsdf_dispatch(
        &self,
        volume: &TsdfVolume<'d>,
        dst_depth: &GrayImage<'d>,
        dst_normal: &Texture<'d>,
        depth_src: &GrayImage<'d>,
        rows: &[[f32; 4]; 12],
        count: u32,
        mode: u32,
    ) -> Result<()> {
        let params = crate::gpu::create_buffer(
            &self.device,
            Some("ephekta-cv-tsdf-params"),
            12 * 16,
            16,
            BufferUsage::COPY_SRC,
        )?;
        let mut raw = Vec::with_capacity(12 * 16);
        for row in rows {
            for value in row {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        self.queue.write_buffer_sync(&params, 0, &raw)?;
        let dst_depth_id = dst_depth
            .texture
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv tsdf dst depth"))?;
        let dst_normal_id = dst_normal
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("cv tsdf dst normal"))?;
        let depth_id = depth_src
            .texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv tsdf depth"))?;
        // ReadWrite (UAV) in both modes: the shader declares
        // the volume Scattered, and an SRV slot read as UAV is
        // exactly the planes.slang bug of ephekta #38.
        let volume_id = volume
            .buffer
            .bindless_id(ResourceAccess::ReadWrite)
            .ok_or(Error::MissingBindlessId("cv tsdf volume"))?;
        let params_id = params
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv tsdf params"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvTsdf)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-tsdf"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-tsdf"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[dst_depth_id, dst_normal_id, depth_id, volume_id, params_id],
                ngpu::api::encoder::PushWords::new([count, mode]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&dst_depth.texture, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(dst_normal, TextureUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::texture(&depth_src.texture, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&volume.buffer, BufferUse::COMPUTE_STORAGE_WRITE),
                ResourceUse::buffer(&params, BufferUse::COMPUTE_STORAGE_READ),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(count.div_ceil(64))?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );
        }
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(())
    }
}

/// The params-buffer rows shared by integrate and raycast;
/// layout documented in `cv_tsdf.slang`.
#[expect(
    clippy::cast_precision_loss,
    reason = "dims and image sizes are exact in f32 at these caps"
)]
fn tsdf_rows(
    volume: &TsdfVolume<'_>,
    intrinsics: DepthIntrinsics,
    pose: &[f32; 12],
    range: [f32; 4],
    image_size: [u32; 2],
    camera_rotation: Option<&[[f32; 4]; 3]>,
    max_steps: u32,
) -> [[f32; 4]; 12] {
    let zero = [0.0; 4];
    let rotation = camera_rotation.copied().unwrap_or([zero; 3]);
    [
        [intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy],
        [
            volume.origin[0],
            volume.origin[1],
            volume.origin[2],
            volume.voxel_size,
        ],
        [
            volume.dims[0] as f32,
            volume.dims[1] as f32,
            volume.dims[2] as f32,
            volume.truncation,
        ],
        [pose[0], pose[1], pose[2], pose[3]],
        [pose[4], pose[5], pose[6], pose[7]],
        [pose[8], pose[9], pose[10], pose[11]],
        range,
        [
            image_size[0] as f32,
            image_size[1] as f32,
            1.0 / intrinsics.fx,
            1.0 / intrinsics.fy,
        ],
        rotation[0],
        rotation[1],
        rotation[2],
        #[expect(
            clippy::cast_precision_loss,
            reason = "step counts above 2^24 are a cap, not a count"
        )]
        [max_steps as f32, 0.0, 0.0, 0.0],
    ]
}
