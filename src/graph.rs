//! フレームグラフ最小形。pass の順序だけを持つ。
//! barrier は ngpu の `declare_uses` から submit 時に導出されるため、
//! ここでは依存解析をしない。pass 数が増えたら資源寿命解析を足す。

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    Clear,
    Composite,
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
