//! Minimal frame graph: pass order only.
//! Barriers are derived by ngpu `declare_uses` at submit time, so no
//! dependency analysis happens here yet. Resource lifetime analysis will
//! be added as the pass count grows.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Pass {
    Clear,
    Composite,
    Geometry,
    Lighting,
    Post,
    Temporal,
    Upscale,
    Output,
}

#[derive(Debug, Default)]
pub struct Graph {
    passes: Vec<Pass>,
}

impl Graph {
    #[must_use]
    pub const fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn push(&mut self, pass: Pass) {
        self.passes.push(pass);
    }

    #[must_use]
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }
}
