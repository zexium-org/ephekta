//! Triangle meshes extruded from an image's outline on the GPU.
//!
//! [`crate::Ephekta::extrude`] builds the side walls with marching
//! squares and a BVH over them, without reading anything back. The
//! caller rasterizes [`Mesh::geometry`] for primary visibility and
//! hands the mesh to [`crate::Plane::surface`] so that shadow and
//! reflection rays hit it.

use crate::gpu::{Buffer, Texture};
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

use crate::{Ephekta, Error, PipelineKind, Result};

/// Wall segments a mesh holds; outline segments past this are dropped.
const SEGMENTS: u32 = 1 << 17;
/// Pixels per marching squares cell.
const CELL: u32 = 2;
/// `float4` records of [`Mesh::geometry`].
const RECORDS: u64 = 5 + SEGMENTS as u64 * 3;

/// What to extrude.
#[derive(Clone)]
pub struct Extrusion<'d> {
    /// Frame-sized premultiplied RGBA; its outline shapes the walls
    /// and its pixels color the mesh.
    pub image: Texture<'d>,
    /// Rows of the homography from image NDC to the local xy plane.
    pub rows: [[f32; 3]; 3],
    /// Column-major model-view-projection of the local space.
    pub mvp: [f32; 16],
    /// Half the thickness in local z units.
    pub half_depth: f32,
    /// Alpha from which a pixel is inside the outline.
    pub threshold: f32,
    /// Brightness of the walls.
    pub shade: f32,
    /// Alpha of the walls.
    pub opacity: f32,
}

/// An extruded mesh. Screen positions are homogeneous,
/// `(x * w, y * w, w)` for screen pixel `(x, y)` at view depth `w`, so a
/// rasterizer clips them.
#[derive(Clone)]
pub struct Mesh<'d> {
    pub(crate) image: Texture<'d>,
    pub(crate) geometry: Buffer<'d>,
    pub(crate) nodes: Buffer<'d>,
}

impl<'d> Mesh<'d> {
    /// Vertices of the triangle list the walls and the two faces expand
    /// to; unused walls form degenerate triangles.
    pub const VERTEX_COUNT: u32 = SEGMENTS * 6 + 12;

    /// `float4` records a vertex shader expands, see `shader/mesh.slang`.
    #[must_use]
    pub const fn geometry(&self) -> &Buffer<'d> {
        &self.geometry
    }

    /// The image the mesh was extruded from.
    #[must_use]
    pub const fn image(&self) -> &Texture<'d> {
        &self.image
    }
}

impl<'d> Ephekta<'d> {
    fn mesh_buffer(&self, label: &'static str, bytes: u64, stride: u32) -> Result<Buffer<'d>> {
        crate::gpu::create_buffer(
            &self.device,
            Some(label),
            bytes,
            stride,
            BufferUsage::COPY_DST,
        )
    }

    /// The pyramid is only needed while building, so meshes share it.
    fn mesh_heap(&self, leaves: u32) -> Result<Buffer<'d>> {
        let bytes = u64::from(leaves) * 8;
        let mut slot = self.mesh_heap.borrow_mut();
        if let Some(heap) = slot.as_ref().filter(|heap| heap.size() >= bytes) {
            return Ok(heap.clone());
        }
        Ok(slot
            .insert(self.mesh_buffer("ephekta-mesh-heap", bytes, 4)?)
            .clone())
    }

    /// Extrude `spec` into a mesh, reusing the buffers of `reuse`.
    ///
    /// # Errors
    ///
    /// Non-finite values, or buffer, pipeline or submission failure.
    pub fn extrude(&self, spec: &Extrusion<'d>, reuse: Option<Mesh<'d>>) -> Result<Mesh<'d>> {
        let finite = spec
            .rows
            .iter()
            .flatten()
            .chain(&spec.mvp)
            .chain(&[spec.half_depth, spec.threshold, spec.shade, spec.opacity])
            .all(|v| v.is_finite());
        if !finite {
            return Err(Error::InvalidLayer("extrusions need finite values"));
        }
        let [width, height] = [spec.image.width(), spec.image.height()];
        // One cell of margin on each side closes outlines at the border.
        let columns = width.div_ceil(CELL) + 2;
        let rows = height.div_ceil(CELL) + 2;
        let side = columns.max(rows).next_power_of_two();
        let leaves = side
            .checked_mul(side)
            .ok_or(Error::InvalidLayer("image too large to extrude"))?;

        let mesh = match reuse {
            Some(mesh) => Mesh {
                image: spec.image.clone(),
                ..mesh
            },
            None => Mesh {
                image: spec.image.clone(),
                geometry: self.mesh_buffer("ephekta-mesh-geometry", RECORDS * 16, 16)?,
                nodes: self.mesh_buffer("ephekta-mesh-nodes", u64::from(SEGMENTS) * 64, 16)?,
            },
        };
        let heap = self.mesh_heap(leaves)?;

        let [m0, m1, m2] = spec.rows;
        #[expect(clippy::cast_precision_loss)]
        let lanes: Vec<u8> = spec
            .mvp
            .iter()
            .copied()
            .chain([m0, m1, m2].iter().flat_map(|&[x, y, z]| [x, y, z, 0.0]))
            .chain([width as f32, height as f32, spec.half_depth, spec.threshold])
            .chain([CELL as f32, columns as f32, rows as f32, side as f32])
            .chain([spec.shade, spec.opacity, 0.0, 0.0])
            .flat_map(f32::to_le_bytes)
            .collect();
        let params = self.mesh_buffer("ephekta-mesh-params", lanes.len() as u64, 16)?;
        self.queue.write_buffer_sync(&params, 0, &lanes)?;

        let missing = || Error::MissingBindlessId("mesh");
        let ids = [
            spec.image
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or_else(missing)?,
            params
                .bindless_id(ResourceAccess::Read)
                .ok_or_else(missing)?,
            heap.bindless_id(ResourceAccess::Write)
                .ok_or_else(missing)?,
            mesh.geometry
                .bindless_id(ResourceAccess::Write)
                .ok_or_else(missing)?,
            mesh.nodes
                .bindless_id(ResourceAccess::Write)
                .ok_or_else(missing)?,
        ];
        let pipeline = self.pipelines.get(PipelineKind::Mesh)?;
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-mesh"));
        let mut dispatch = |mode: u32, first: u32, threads: u32| -> Result<()> {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-mesh"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(&ids[..], ngpu::api::encoder::PushWords::new([mode, first]));
            let both = BufferUse::COMPUTE_STORAGE_WRITE;
            pass.declare_uses(&[
                ResourceUse::texture(&spec.image, TextureUse::COMPUTE_SAMPLED_READ),
                ResourceUse::buffer(&params, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&heap, both),
                ResourceUse::buffer(&mesh.geometry, both),
                ResourceUse::buffer(&mesh.nodes, both),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(threads.div_ceil(64))?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );
            Ok(())
        };
        // Each level holds as many nodes as its first index.
        let levels = |count: u32| {
            std::iter::successors(Some(count / 2), |n| Some(n / 2)).take_while(|&n| n > 0)
        };
        dispatch(0, 0, leaves)?;
        for first in levels(leaves) {
            dispatch(1, first, first)?;
        }
        dispatch(2, 0, SEGMENTS)?;
        for first in levels(SEGMENTS) {
            dispatch(3, first, first)?;
        }
        let _ = self.queue.submit([encoder.finish()?])?;
        Ok(mesh)
    }
}
