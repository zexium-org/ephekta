//! Ray-traced compositing of depth planes.
//!
//! A plane is a frame-sized premultiplied image lying at a depth, so
//! text, shapes and video cast shadows through their own alpha. Rays
//! are intersected with the planes in compute, so no `RAY_QUERY`
//! hardware is needed. The pass also produces the depth and velocity
//! textures that [`crate::Effect::DepthOfField`] and
//! [`crate::Effect::MotionBlur`] read.

use crate::gpu::Texture;
use ngpu::api::encoder::{BufferUse, ResourceUse, TextureUse};
use ngpu::api::resource::ResourceAccess;

use crate::graph::Pass;
use crate::{Blend, Error, Frame, FrameOp, Light, Mesh, PipelineKind, Result, SharedTexture};

/// Largest number of planes one pass composites.
pub const MAX_PLANES: usize = 128;

/// Depth written where no solid plane covers a pixel.
pub const FAR_DEPTH: f32 = 60_000.0;

/// Solid geometry of a plane, in place of the flat sheet.
#[derive(Clone)]
pub struct Surface<'d> {
    /// What rays toward other planes hit.
    pub mesh: Mesh<'d>,
    /// Frame-sized depth of the visible surface per pixel (R).
    pub depth: Texture<'d>,
}

/// One image in the scene.
#[derive(Clone)]
pub struct Plane<'d> {
    /// Frame-sized premultiplied RGBA.
    pub image: Texture<'d>,
    /// Depth at the frame center in pixels; smaller is nearer.
    pub depth: f32,
    /// Depth change per pixel in x and y.
    pub slope: [f32; 2],
    pub blend: Blend,
    /// Screen velocity in pixels per frame: `matrix * pixel + offset`.
    pub velocity: ([[f32; 2]; 2], [f32; 2]),
    /// Strength of the image as a light source.
    pub emissive: f32,
    /// Mirror reflection weight in `0..=1`.
    pub reflectivity: f32,
    /// Makes the plane solid; `depth` and `slope` are then unused.
    pub surface: Option<Surface<'d>>,
}

impl<'d> Plane<'d> {
    #[must_use]
    pub const fn new(image: Texture<'d>, depth: f32) -> Self {
        Self {
            image,
            depth,
            slope: [0.0; 2],
            blend: Blend::Normal,
            velocity: ([[0.0; 2]; 2], [0.0; 2]),
            emissive: 0.0,
            reflectivity: 0.0,
            surface: None,
        }
    }

    pub(crate) fn validate(&self, size: [u32; 2]) -> Result<()> {
        let [matrix_x, matrix_y] = self.velocity.0;
        let finite = [self.depth, self.emissive, self.reflectivity]
            .iter()
            .chain(&self.slope)
            .chain(&matrix_x)
            .chain(&matrix_y)
            .chain(&self.velocity.1)
            .all(|v| v.is_finite());
        let frame_sized = |texture: &Texture<'d>| [texture.width(), texture.height()] == size;
        let fits = frame_sized(&self.image)
            && self.surface.as_ref().is_none_or(|surface| {
                frame_sized(&surface.depth) && frame_sized(&surface.mesh.image)
            });
        if !finite || !fits {
            return Err(Error::InvalidLayer(
                "planes need finite values and the frame size",
            ));
        }
        Ok(())
    }

    /// `slots` are the bindless slots of the image and, for a solid
    /// plane, of its depth, geometry and nodes.
    #[expect(clippy::cast_precision_loss)]
    fn pack(&self, image: u32, surface: Option<[u32; 4]>) -> [[f32; 4]; 5] {
        let ([row_x, row_y], offset) = self.velocity;
        let blend = self.blend.code() as f32;
        [
            [self.depth, self.slope[0], self.slope[1], blend],
            [row_x[0], row_x[1], row_y[0], row_y[1]],
            [offset[0], offset[1], self.emissive, self.reflectivity],
            surface.map_or([image as f32, -1.0, 0.0, 0.0], |[depth, ..]| {
                [image as f32, depth as f32, 0.0, 0.0]
            }),
            surface.map_or([0.0; 4], |[_, source, geometry, nodes]| {
                [source as f32, geometry as f32, nodes as f32, 0.0]
            }),
        ]
    }
}

/// Lights of a plane scene. Without it the planes composite unlit.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneLighting {
    /// At most eight.
    pub lights: Vec<Light>,
    /// Linear RGB added to every surface; also the reflection miss color.
    pub ambient: [f32; 3],
    /// Shadow rays per light with a radius, `1..=64`.
    pub shadow_samples: u32,
    /// Rays toward each emissive plane, `1..=256`.
    pub emissive_samples: u32,
}

impl PlaneLighting {
    pub(crate) fn validate(&self) -> Result<()> {
        for light in &self.lights {
            light.validate()?;
        }
        if self.lights.len() > 8 || !self.ambient.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidLighting);
        }
        Ok(())
    }
}

/// Textures written by a plane pass, for effects of the same frame.
#[derive(Clone)]
pub struct PlaneBuffers<'d> {
    /// Depth of the nearest solid plane per pixel (R).
    pub depth: Texture<'d>,
    /// Velocity of that plane in pixels per frame (RG).
    pub velocity: Texture<'d>,
}

/// A recorded plane pass and the textures it writes.
pub struct PlaneScene<'d> {
    planes: Vec<Plane<'d>>,
    lighting: Option<PlaneLighting>,
    depth: SharedTexture<'d>,
    velocity: SharedTexture<'d>,
}

impl<'d> Frame<'d, '_> {
    /// Ray-trace and composite depth planes into the working image,
    /// replacing it; record it before layers and effects. The
    /// returned textures feed depth of field and motion blur.
    ///
    /// # Errors
    ///
    /// More than [`MAX_PLANES`], a plane of another size, invalid
    /// values or lights, or texture creation failure.
    pub fn planes(
        &mut self,
        planes: &[Plane<'d>],
        lighting: Option<PlaneLighting>,
    ) -> Result<PlaneBuffers<'d>> {
        if planes.len() > MAX_PLANES {
            return Err(Error::InvalidLayer("too many planes"));
        }
        for plane in planes {
            plane.validate(self.current_size)?;
        }
        if let Some(lighting) = &lighting {
            lighting.validate()?;
        }
        let depth = self.acquire("ephekta-planes-depth", self.current_size)?;
        let velocity = self.acquire("ephekta-planes-velocity", self.current_size)?;
        let buffers = PlaneBuffers {
            depth: depth.texture().clone(),
            velocity: velocity.texture().clone(),
        };
        self.ops.push(FrameOp::Planes(Box::new(PlaneScene {
            planes: planes.to_vec(),
            lighting,
            depth,
            velocity,
        })));
        self.graph.push(Pass::Lighting);
        Ok(buffers)
    }

    /// The plane buffer of `planes.slang`.
    fn plane_lanes(planes: &[Plane<'d>]) -> Result<Vec<[f32; 4]>> {
        let mut lanes: Vec<[f32; 4]> = Vec::with_capacity(planes.len() * 5);
        let slot = |texture: &Texture<'d>| {
            texture
                .bindless_id(ResourceAccess::Read, 0)
                .map(ngpu::api::encoder::PushWord::into_word)
                .ok_or(Error::MissingBindlessId("plane"))
        };
        let buffer_slot = |buffer: &crate::gpu::Buffer<'d>| {
            Self::buffer_id(buffer, ResourceAccess::Read, "mesh")
                .map(ngpu::api::encoder::PushWord::into_word)
        };
        for plane in planes {
            let surface = plane
                .surface
                .as_ref()
                .map(|surface| -> Result<[u32; 4]> {
                    Ok([
                        slot(&surface.depth)?,
                        slot(&surface.mesh.image)?,
                        buffer_slot(&surface.mesh.geometry)?,
                        buffer_slot(&surface.mesh.nodes)?,
                    ])
                })
                .transpose()?;
            lanes.extend(plane.pack(slot(&plane.image)?, surface));
        }
        Ok(lanes)
    }

    pub(crate) fn encode_planes(
        &self,
        encoder: &mut crate::gpu::CommandEncoder<'d>,
        scene: &PlaneScene<'d>,
    ) -> Result<SharedTexture<'d>> {
        let size = [
            scene.depth.texture().width(),
            scene.depth.texture().height(),
        ];
        let [w, h] = size;
        let count = u32::try_from(scene.planes.len()).map_err(|_| Error::InvalidEffect)?;
        let [groups_x, groups_y] = [w.div_ceil(16), h.div_ceil(16)];
        // The shader reads each image through its raw slot, which skips
        // ngpu's lease validation. The slots stay valid because `scene`
        // owns the images until the frame is submitted.
        let lanes = Self::plane_lanes(&scene.planes)?;
        let lighting = scene.lighting.as_ref();
        let light_lanes: Vec<[f32; 4]> = lighting
            .iter()
            .flat_map(|l| l.lights.iter().flat_map(Light::pack))
            .collect();
        let light_count = lighting.map_or(0, |l| l.lights.len());
        let ambient = lighting.map_or([0.0; 3], |l| l.ambient);
        #[expect(clippy::cast_precision_loss)]
        let params = [
            [w as f32, h as f32, count as f32, light_count as f32],
            [
                0.0,
                lighting.map_or(0, |l| l.shadow_samples.clamp(1, 64)) as f32,
                lighting.map_or(0, |l| l.emissive_samples.clamp(1, 256)) as f32,
                if lighting.is_some() { 1.0 } else { 0.0 },
            ],
            [ambient[0], ambient[1], ambient[2], FAR_DEPTH],
        ];
        let planes_buf = self.packed_buffer("ephekta-planes", &lanes)?;
        let lights_buf = self.packed_buffer("ephekta-plane-lights", &light_lanes)?;
        let params_buf = self.packed_buffer("ephekta-plane-params", &params)?;
        let output = self.acquire("ephekta-planes-color", size)?;
        let ids = [
            output
                .texture()
                .bindless_id(ResourceAccess::Write, 0)
                .ok_or(Error::MissingBindlessId("planes color"))?,
            scene
                .depth
                .texture()
                .bindless_id(ResourceAccess::Write, 0)
                .ok_or(Error::MissingBindlessId("planes depth"))?,
            scene
                .velocity
                .texture()
                .bindless_id(ResourceAccess::Write, 0)
                .ok_or(Error::MissingBindlessId("planes velocity"))?,
            Self::buffer_id(&planes_buf, ResourceAccess::Read, "planes")?,
            Self::buffer_id(&lights_buf, ResourceAccess::Read, "plane lights")?,
            Self::buffer_id(&params_buf, ResourceAccess::Read, "plane params")?,
        ];
        self.note_pass();
        let pass = crate::gpu::begin_compute(&mut *encoder, Some("ephekta-planes"));
        let mut pass = pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Planes)?);
        pass.set_bindings(&ids[..], ngpu::api::encoder::PushWords::EMPTY);
        let mut uses = vec![
            ResourceUse::texture(output.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(scene.depth.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::texture(scene.velocity.texture(), TextureUse::COMPUTE_STORAGE_WRITE),
            ResourceUse::buffer(&planes_buf, BufferUse::COMPUTE_STORAGE_READ),
            ResourceUse::buffer(&lights_buf, BufferUse::COMPUTE_STORAGE_READ),
            ResourceUse::buffer(&params_buf, BufferUse::COMPUTE_STORAGE_READ),
        ];
        for plane in &scene.planes {
            let read = TextureUse::COMPUTE_SAMPLED_READ;
            uses.push(ResourceUse::texture(&plane.image, read));
            if let Some(surface) = &plane.surface {
                uses.extend([
                    ResourceUse::texture(&surface.depth, read),
                    ResourceUse::texture(&surface.mesh.image, read),
                    ResourceUse::buffer(&surface.mesh.geometry, BufferUse::COMPUTE_STORAGE_READ),
                    ResourceUse::buffer(&surface.mesh.nodes, BufferUse::COMPUTE_STORAGE_READ),
                ]);
            }
        }
        pass.declare_uses(&uses);
        self.note_dispatch(groups_x, groups_y, 1);
        pass.dispatch_workgroups(
            crate::gpu::workgroups(groups_x)?,
            crate::gpu::workgroups(groups_y)?,
            crate::gpu::workgroups(1)?,
        );
        drop(pass);
        Ok(output)
    }
}
