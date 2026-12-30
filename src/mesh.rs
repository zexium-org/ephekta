//! Triangle meshes extruded from an image's outline on the GPU.
//!
//! [`crate::Ephekta::extrude`] builds the side walls with marching
//! squares and a BVH over them, without reading anything back. The
//! caller rasterizes [`Mesh::vertices`] for primary visibility and
//! hands the mesh to [`crate::Plane::surface`] so that shadow and
//! reflection rays hit it.

use ngpu::api::{
    Access, Buffer, BufferDesc, BufferFlags, BufferKind, ResourceAccess, ResourceUse, Texture,
};

use crate::{Ephekta, Error, PipelineKind, Result};

/// Wall segments a mesh holds; outline segments past this are dropped.
const SEGMENTS: u32 = 1 << 17;
/// Pixels per marching squares cell.
const CELL: u32 = 2;
/// Lane pairs per vertex, see `shader/mesh.slang`.
const VERTEX_BYTES: u64 = 32;

/// What to extrude.
#[derive(Clone)]
pub struct Extrusion {
    /// Frame-sized premultiplied RGBA; its outline shapes the walls
    /// and its pixels color the mesh.
    pub image: Texture,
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

/// An extruded mesh: vertex positions are screen pixels times view
/// depth, and the view depth.
#[derive(Clone)]
pub struct Mesh {
    pub(crate) image: Texture,
    pub(crate) vertices: Buffer,
    pub(crate) nodes: Buffer,
    heap: Buffer,
    /// Cells along one side of the square Morton grid.
    side: u32,
}

impl Mesh {
    /// Vertices of the triangle list in [`Self::vertices`]; unused
    /// ones form degenerate triangles.
    pub const VERTEX_COUNT: u32 = SEGMENTS * 6 + 12;

    /// Two `float4` per vertex: `(x * w, y * w, w, shade)` for screen
    /// pixel `(x, y)` at view depth `w`, homogeneous so a rasterizer
    /// clips it; the shade is negative on the textured front and back
    /// faces. Then
    /// `(image x, image y, opacity, 0)`.
    #[must_use]
    pub const fn vertices(&self) -> &Buffer {
        &self.vertices
    }

    /// The image the mesh was extruded from.
    #[must_use]
    pub const fn image(&self) -> &Texture {
        &self.image
    }
}

impl Ephekta {
    fn mesh_buffer(&self, label: &'static str, bytes: u64, stride: u32) -> Result<Buffer> {
        Ok(self.device.create_buffer(&BufferDesc {
            label: Some(label),
            size: bytes,
            kind: BufferKind::Scattered,
            element_stride: Some(stride),
            flags: BufferFlags::COPY_DST,
        })?)
    }

    /// Extrude `spec` into a mesh, reusing the buffers of `reuse`.
    ///
    /// # Errors
    ///
    /// Non-finite values, or buffer, pipeline or submission failure.
    pub fn extrude(&self, spec: &Extrusion, reuse: Option<Mesh>) -> Result<Mesh> {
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

        let mesh = match reuse.filter(|mesh| mesh.side == side) {
            Some(mesh) => Mesh {
                image: spec.image.clone(),
                ..mesh
            },
            None => Mesh {
                image: spec.image.clone(),
                vertices: self.mesh_buffer(
                    "ephekta-mesh-vertices",
                    u64::from(Mesh::VERTEX_COUNT) * VERTEX_BYTES,
                    16,
                )?,
                nodes: self.mesh_buffer("ephekta-mesh-nodes", u64::from(SEGMENTS) * 64, 16)?,
                heap: self.mesh_buffer("ephekta-mesh-heap", u64::from(leaves) * 8, 4)?,
                side,
            },
        };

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
        self.queue.write_buffer(&params, 0, &lanes)?;

        let missing = || Error::MissingBindlessId("mesh");
        let ids = [
            spec.image
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or_else(missing)?,
            params
                .bindless_id(ResourceAccess::Read)
                .ok_or_else(missing)?,
            mesh.heap
                .bindless_id(ResourceAccess::Write)
                .ok_or_else(missing)?,
            mesh.vertices
                .bindless_id(ResourceAccess::Write)
                .ok_or_else(missing)?,
            mesh.nodes
                .bindless_id(ResourceAccess::Write)
                .ok_or_else(missing)?,
        ];
        let pipeline = self.pipelines.get(PipelineKind::Mesh)?;
        let mut encoder = self.device.create_command_encoder(Some("ephekta-mesh"));
        let mut dispatch = |mode: u32, first: u32, threads: u32| {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-mesh"));
            pass.set_pipeline(&pipeline);
            pass.set_bindings(&ids, &[mode, first]);
            let both = Access::READ | Access::WRITE;
            pass.declare_uses(&[
                ResourceUse::texture(&spec.image, Access::READ | Access::SAMPLED),
                ResourceUse::buffer(&params, Access::READ),
                ResourceUse::buffer(&mesh.heap, both),
                ResourceUse::buffer(&mesh.vertices, both),
                ResourceUse::buffer(&mesh.nodes, both),
            ]);
            pass.dispatch_workgroups(threads.div_ceil(64), 1, 1);
        };
        // Each level holds as many nodes as its first index.
        let levels = |count: u32| {
            std::iter::successors(Some(count / 2), |n| Some(n / 2)).take_while(|&n| n > 0)
        };
        dispatch(0, 0, leaves);
        for first in levels(leaves) {
            dispatch(1, first, first);
        }
        dispatch(2, 0, SEGMENTS);
        for first in levels(SEGMENTS) {
            dispatch(3, first, first);
        }
        self.queue.submit([encoder.finish()?])?;
        Ok(mesh)
    }
}
