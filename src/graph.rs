//! Internal record of a frame's pass order, kept only to verify
//! that execution follows recording order. This is deliberately
//! not public API: barriers are derived by ngpu `declare_uses` at
//! submit time, so there is no dependency analysis for a caller to
//! inspect or influence, and exposing the pass list would freeze an
//! implementation detail. (It was briefly public as `Graph`/`Pass`
//! and was internalized before the API was fixed.)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    pub const fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn push(&mut self, pass: Pass) {
        self.passes.push(pass);
    }

    /// The recorded passes, in recording order. `Clear` is first;
    /// `Output` is appended by the output encode, when it runs.
    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// Check that the recorded pass order is exactly `Clear`
    /// followed by `expected` (the passes of the recorded
    /// operations, in order). Catches a recording path that pushes
    /// an operation without its pass, or vice versa.
    pub fn verify_recording_order(&self, expected: impl Iterator<Item = Pass>) -> bool {
        let mut recorded = self.passes().iter().copied();
        recorded.next() == Some(Pass::Clear) && recorded.eq(expected)
    }
}

#[cfg(test)]
mod tests {
    use super::{Graph, Pass};

    #[test]
    fn recording_order_verifies() {
        let mut graph = Graph::new();
        graph.push(Pass::Clear);
        graph.push(Pass::Composite);
        graph.push(Pass::Post);
        graph.push(Pass::Composite);
        assert_eq!(
            graph.passes(),
            [Pass::Clear, Pass::Composite, Pass::Post, Pass::Composite]
        );
        assert!(
            graph
                .verify_recording_order([Pass::Composite, Pass::Post, Pass::Composite].into_iter())
        );
        // Wrong order, missing, and extra passes all fail.
        assert!(
            !graph
                .verify_recording_order([Pass::Post, Pass::Composite, Pass::Composite].into_iter())
        );
        assert!(!graph.verify_recording_order([Pass::Composite, Pass::Post].into_iter()));
        assert!(!graph.verify_recording_order(
            [Pass::Composite, Pass::Post, Pass::Composite, Pass::Output].into_iter()
        ));
    }

    #[test]
    fn clear_must_be_first() {
        let mut graph = Graph::new();
        graph.push(Pass::Composite);
        assert!(!graph.verify_recording_order(std::iter::once(Pass::Composite)));
        assert!(!Graph::new().verify_recording_order(std::iter::empty()));
    }
}
