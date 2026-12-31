//! Verification readback for the TSDF volume and raycast
//! maps (slice 5). The fusion path itself never reads back;
//! these exist so tests and CPU analysis can inspect small
//! volumes and views.

use std::time::Duration;

use ngpu::api::{
    Access, BufferDesc, BufferFlags, BufferKind, ResourceAccess, ResourceUse, Texture,
};

use super::TsdfVolume;
use crate::cv::GrayImage;
use crate::{Ephekta, Error, PipelineKind, Result};

impl TsdfVolume {
    /// Read every voxel back as `[tsdf, weight]` pairs, x
    /// fastest (verification / CPU analysis of small
    /// volumes). Waits for earlier work on the queue first.
    ///
    /// # Errors
    ///
    /// Submit, wait, or readback failure.
    pub fn read_voxels(&self, fx: &Ephekta) -> Result<Vec<[f32; 2]>> {
        // A dummy clear as a submission ordered after the
        // integration work, so the wait covers it.
        let dummy = fx.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-tsdf-sync"),
            size: 4,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::COPY_SRC,
        })?;
        let mut encoder = fx
            .device
            .create_command_encoder(Some("ephekta-cv-tsdf-sync"));
        encoder.clear_buffer(&dummy, 0, None);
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
pub struct RaycastMaps {
    pub depth: GrayImage,
    pub(crate) normals: Texture,
}

impl RaycastMaps {
    #[must_use]
    pub fn size(&self) -> [u32; 2] {
        self.depth.size()
    }

    /// The normal map as an `Rgba32Float` texture
    /// (`xyz` normal, `w` hit flag).
    #[must_use]
    pub const fn normal_texture(&self) -> &Texture {
        &self.normals
    }

    /// Read the normal map back as row-major `[nx, ny, nz,
    /// hit]` pixels (verification / CPU analysis). Submitted
    /// after the raycast and waited on.
    ///
    /// # Errors
    ///
    /// Missing bindless id, submit, or readback failure.
    pub fn read_normals(&self, fx: &Ephekta) -> Result<Vec<[f32; 4]>> {
        let [w, h] = self.size();
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = fx.device.create_buffer(&BufferDesc {
            label: Some("ephekta-cv-raycast-readback"),
            size: bytes.max(16),
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?;
        let source_id = self
            .normals
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("cv raycast normals"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = fx
            .device
            .create_command_encoder(Some("ephekta-cv-raycast-readback"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-cv-raycast-readback"));
            pass.set_pipeline(&fx.pipelines.get(PipelineKind::Readback)?);
            pass.set_bindings(&[source_id, output_id], &[w, h]);
            pass.declare_uses(&[
                ResourceUse::texture(&self.normals, Access::READ | Access::SAMPLED),
                ResourceUse::buffer(&staging, Access::WRITE),
            ]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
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
