//! Ray-traced compositing of depth planes.
//!
//! A plane is a frame-sized premultiplied image lying at a depth, so
//! text, shapes and video cast shadows through their own alpha. Rays
//! are intersected with the planes in compute, so no `RAY_QUERY`
//! hardware is needed. The pass also produces the depth and velocity
//! textures that [`crate::Effect::DepthOfField`] and
//! [`crate::Effect::MotionBlur`] read.

use ngpu::api::{Access, ResourceAccess, ResourceUse, Texture};

use crate::graph::Pass;
use crate::{Blend, Error, Frame, FrameOp, Light, PipelineKind, Result, SharedTexture};

/// Largest number of planes one pass composites.
pub const MAX_PLANES: usize = 128;

/// Depth written where no solid plane covers a pixel.
pub const FAR_DEPTH: f32 = 60_000.0;

/// One image in the scene.
#[derive(Clone)]
pub struct Plane {
    /// Frame-sized premultiplied RGBA.
    pub image: Texture,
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
}

impl Plane {
    #[must_use]
    pub const fn new(image: Texture, depth: f32) -> Self {
        Self {
            image,
            depth,
            slope: [0.0; 2],
            blend: Blend::Normal,
            velocity: ([[0.0; 2]; 2], [0.0; 2]),
            emissive: 0.0,
            reflectivity: 0.0,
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
        if !finite || [self.image.width(), self.image.height()] != size {
            return Err(Error::InvalidLayer(
                "planes need finite values and the frame size",
            ));
        }
        Ok(())
    }

    /// `slot` is the bindless slot of the image.
    #[expect(clippy::cast_precision_loss)]
    const fn pack(&self, slot: u32) -> [[f32; 4]; 4] {
        let ([row_x, row_y], offset) = self.velocity;
        let blend = self.blend.code() as f32;
        [
            [self.depth, self.slope[0], self.slope[1], blend],
            [row_x[0], row_x[1], row_y[0], row_y[1]],
            [offset[0], offset[1], self.emissive, self.reflectivity],
            [slot as f32, 0.0, 0.0, 0.0],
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
pub struct PlaneBuffers {
    /// Depth of the nearest solid plane per pixel (R).
    pub depth: Texture,
    /// Velocity of that plane in pixels per frame (RG).
    pub velocity: Texture,
}

/// A recorded plane pass and the textures it writes.
pub struct PlaneScene {
    planes: Vec<Plane>,
    lighting: Option<PlaneLighting>,
    depth: SharedTexture,
    velocity: SharedTexture,
}

impl Frame<'_> {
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
        planes: &[Plane],
        lighting: Option<PlaneLighting>,
    ) -> Result<PlaneBuffers> {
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

    pub(crate) fn encode_planes(
        &self,
        encoder: &mut ngpu::api::CommandEncoder,
        scene: &PlaneScene,
    ) -> Result<SharedTexture> {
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
        let mut lanes: Vec<[f32; 4]> = Vec::with_capacity(scene.planes.len() * 4);
        for plane in &scene.planes {
            let id = plane
                .image
                .bindless_id(ResourceAccess::Read, 0)
                .ok_or(Error::MissingBindlessId("plane"))?;
            lanes.extend(plane.pack(id.get()));
        }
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
        let mut pass = encoder.begin_compute_pass(Some("ephekta-planes"));
        pass.set_pipeline(&self.fx.pipelines.get(PipelineKind::Planes)?);
        pass.set_bindings(&ids, &[]);
        let mut uses = vec![
            ResourceUse::texture(output.texture(), Access::WRITE),
            ResourceUse::texture(scene.depth.texture(), Access::WRITE),
            ResourceUse::texture(scene.velocity.texture(), Access::WRITE),
            ResourceUse::buffer(&planes_buf, Access::READ),
            ResourceUse::buffer(&lights_buf, Access::READ),
            ResourceUse::buffer(&params_buf, Access::READ),
        ];
        uses.extend(
            scene
                .planes
                .iter()
                .map(|plane| ResourceUse::texture(&plane.image, Access::READ | Access::SAMPLED)),
        );
        pass.declare_uses(&uses);
        self.note_dispatch(groups_x, groups_y, 1);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
        drop(pass);
        Ok(output)
    }
}
