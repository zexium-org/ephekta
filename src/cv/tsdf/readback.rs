//! Verification readback for the TSDF volume and raycast
//! maps (slice 5). The fusion path itself never reads back;
//! these exist so tests and CPU analysis can inspect small
//! volumes and views.

use std::time::Duration;

use crate::gpu::Texture;
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

use super::TsdfVolume;
use crate::cv::GrayImage;
use crate::{Ephekta, Error, PipelineKind, Result};

impl<'d> TsdfVolume<'d> {
    /// Read every voxel back as `[tsdf, weight]` pairs, x
    /// fastest (verification / CPU analysis of small
    /// volumes). Waits for earlier work on the queue first.
    ///
    /// # Errors
    ///
    /// Submit, wait, or readback failure.
    pub fn read_voxels(&self, fx: &Ephekta<'d>) -> Result<Vec<[f32; 2]>> {
        // A dummy clear as a submission ordered after the
        // integration work, so the wait covers it.
        let dummy = crate::gpu::create_buffer(
            &fx.device,
            Some("ephekta-cv-tsdf-sync"),
            4,
            4,
            BufferUsage::COPY_SRC,
        )?;
        let mut encoder = crate::gpu::encoder(&fx.device, Some("ephekta-cv-tsdf-sync"));
        crate::gpu::clear_buffer(&mut encoder, &dummy)?;
        let index = fx.queue.submit([encoder.finish()?])?;
        fx.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; self.voxel_count() as usize * 16];
        fx.queue.read_buffer(&self.buffer, 0, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<16>();
        Ok(chunks
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                let word = |i: usize| words.get(i).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
                [word(0), word(1)]
            })
            .collect())
    }
}

/// One raycast view: camera-z depth (metres, `0` = miss) and
/// camera-frame unit normals facing the camera
/// (`(0, 0, 0, 0)` = miss or invalid normal, `w = 1` on a
/// hit).
pub struct RaycastMaps<'d> {
    pub depth: GrayImage<'d>,
    pub(crate) normals: Texture<'d>,
}

impl<'d> RaycastMaps<'d> {
    #[must_use]
    pub fn size(&self) -> [u32; 2] {
        self.depth.size()
    }

    /// The normal map as an `Rgba32Float` texture
    /// (`xyz` normal, `w` hit flag).
    #[must_use]
    pub const fn normal_texture(&self) -> &Texture<'d> {
        &self.normals
    }

    /// Read the normal map back as row-major `[nx, ny, nz,
    /// hit]` pixels (verification / CPU analysis). Submitted
    /// after the raycast and waited on.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure.
    pub fn read_normals(&self, fx: &Ephekta<'d>) -> Result<Vec<[f32; 4]>> {
        let [w, h] = self.size();
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = crate::gpu::create_buffer(
            &fx.device,
            Some("ephekta-cv-raycast-readback"),
            bytes.max(16),
            16,
            BufferUsage::COPY_SRC,
        )?;
        let source_id = self
            .normals
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv raycast normals"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = crate::gpu::encoder(&fx.device, Some("ephekta-cv-raycast-readback"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-raycast-readback"));
            let mut pass = pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
            pass.set_bindings(
                &[source_id, output_id],
                ngpu::api::encoder::PushWords::new([w, h]),
            );
            pass.declare_uses(&[
                ResourceUse::texture(&self.normals, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&staging, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(w.div_ceil(16))?,
                crate::gpu::workgroups(h.div_ceil(16))?,
                crate::gpu::workgroups(1)?,
            );
        }
        let index = fx.queue.submit([encoder.finish()?])?;
        fx.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
        fx.queue.read_buffer(&staging, 0, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<16>();
        Ok(chunks
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                let word = |i: usize| words.get(i).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
                [word(0), word(1), word(2), word(3)]
            })
            .collect())
    }
}
