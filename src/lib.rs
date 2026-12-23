//! ephekta — `Zexium` と `ngpu` の間の描画・合成・エフェクト層。
//!
//! 入力は「テクスチャ + 色メタデータ」、出力も同じ。デコード・present・
//! encode は呼び出し側 (Zexium) の仕事で、ここは知らない。
//! 合成計算はリニア作業空間 (`Rgba16Float`) で行う。
//!
//! Phase 0: 骨格。空フレーム (透明黒クリア) が通る所まで。
//! レイヤ合成・色変換は Phase 1。

mod color;
mod graph;

pub use color::{ColorMeta, Matrix, Output, Primaries, Range, Transfer, WorkingSpace};
pub use graph::{Graph, Pass};
pub use ngpu;

use std::fmt;
use std::time::Duration;

use ngpu::api::{
    Access, BufferDesc, BufferFlags, BufferKind, ComputePipeline, ComputePipelineDesc, Device,
    NgpuError, PooledTexture, Queue, ResourceAccess, ResourceUse, ShaderDesc, Texture, TextureDesc,
    TextureFlags, TextureFormat, TextureKind, TexturePool,
};

/// 中間テクスチャプールの既定予算。4K `Rgba16Float` 1 枚 64MiB として 16 枚分。
pub const DEFAULT_POOL_BUDGET: u64 = 1 << 30;

/// 失敗は全てここに集約する。panic しない。
#[derive(Debug)]
pub enum Error {
    Ngpu(NgpuError),
    /// フレームサイズが 0。
    InvalidSize([u32; 2]),
    /// bindless id を取得できない (テクスチャ種別が合わない等)。
    MissingBindlessId(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ngpu(e) => write!(f, "{e}"),
            Self::InvalidSize(size) => write!(f, "invalid frame size {size:?}"),
            Self::MissingBindlessId(label) => write!(f, "no bindless id for {label}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<NgpuError> for Error {
    fn from(e: NgpuError) -> Self {
        Self::Ngpu(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// 1 フレームの記述。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameDesc {
    pub size: [u32; 2],
    pub working: WorkingSpace,
    pub output: Output,
}

impl FrameDesc {
    #[must_use]
    pub const fn new(size: [u32; 2]) -> Self {
        Self {
            size,
            working: WorkingSpace::Linear709,
            output: Output::SdrSrgb,
        }
    }
}

/// ブレンドモード (Phase 1 で実装)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Blend {
    #[default]
    Normal,
    Add,
    Screen,
    Multiply,
    Overlay,
    Lighten,
    Darken,
    AlphaMask,
    LumaMask,
}

/// レイヤ配置。平行移動・スケール・回転 (2.5D は Phase 3)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub translate: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}

impl Transform {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            translate: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
        }
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::identity()
    }
}

/// ephekta 本体。ngpu ハンドルは軽量な共有参照なので複製を保持する。
pub struct Ephekta {
    device: Device,
    queue: Queue,
    pool: TexturePool,
    clear: ComputePipeline,
    readback: ComputePipeline,
}

fn pipeline(device: &Device, label: &str, source: &str) -> Result<ComputePipeline> {
    let shader = device.create_shader(&ShaderDesc {
        label: Some(label),
        source,
        gpu_types: &[],
    })?;
    Ok(device.create_compute_pipeline(&ComputePipelineDesc {
        label: Some(label),
        shader: &shader,
    })?)
}

impl Ephekta {
    /// # Errors
    ///
    /// シェーダコンパイルやパイプライン作成に失敗した場合。
    pub fn new(device: &Device, queue: &Queue) -> Result<Self> {
        Self::with_pool_budget(device, queue, DEFAULT_POOL_BUDGET)
    }

    /// # Errors
    ///
    /// シェーダコンパイルやパイプライン作成に失敗した場合。
    pub fn with_pool_budget(device: &Device, queue: &Queue, budget_bytes: u64) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pool: TexturePool::new(device, queue, budget_bytes),
            clear: pipeline(device, "ephekta-clear", include_str!("shader/clear.slang"))?,
            readback: pipeline(
                device,
                "ephekta-readback",
                include_str!("shader/readback.slang"),
            )?,
        })
    }

    /// フレーム記録を開始する。
    ///
    /// # Errors
    ///
    /// サイズが 0 の場合。
    pub fn begin(&mut self, desc: FrameDesc) -> Result<Frame<'_>> {
        if desc.size[0] == 0 || desc.size[1] == 0 {
            return Err(Error::InvalidSize(desc.size));
        }
        let mut graph = Graph::new();
        graph.push(Pass::Clear);
        Ok(Frame {
            fx: self,
            desc,
            graph,
            layers: 0,
        })
    }
}

/// 記録中フレーム。即時記録し、内部グラフに pass を積む。
pub struct Frame<'a> {
    fx: &'a mut Ephekta,
    desc: FrameDesc,
    graph: Graph,
    layers: usize,
}

impl Frame<'_> {
    /// レイヤを 1 枚積む (Phase 1 で合成を実装。Phase 0 は記録のみ)。
    ///
    /// # Errors
    ///
    /// 現時点では失敗しない。API 形を先に固定する。
    pub fn layer(
        &mut self,
        _texture: &Texture,
        _meta: ColorMeta,
        _transform: Transform,
        _blend: Blend,
    ) -> Result<()> {
        self.layers += 1;
        self.graph.push(Pass::Composite);
        Ok(())
    }

    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers
    }

    /// フレームを確定し、作業空間テクスチャを返す。
    /// 出力変換 (ACES/AgX 等) は Phase 1。Phase 0 はリニアのまま。
    ///
    /// # Errors
    ///
    /// プール枯渇、bindless id 取得失敗、提出失敗の場合。
    pub fn finish(self) -> Result<OutputFrame> {
        let [w, h] = self.desc.size;
        let target = self.fx.pool.acquire(&TextureDesc {
            label: Some("ephekta-working"),
            width: w,
            height: h,
            format: TextureFormat::Rgba16Float,
            kind: TextureKind::DirectInterpolated,
            flags: TextureFlags::COPY_SRC,
            mip_levels: 1,
        })?;
        let target_id = target
            .texture()
            .bindless_id(ResourceAccess::Write, 0)
            .ok_or(Error::MissingBindlessId("working"))?;

        let mut encoder = self.fx.device.create_command_encoder(Some("ephekta-frame"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta"));
            // Phase 0: Clear のみ実体がある。Composite は Phase 1。
            if self.graph.passes().contains(&Pass::Clear) {
                pass.set_pipeline(&self.fx.clear);
                pass.set_bindings(&[target_id], &[w, h]);
                pass.declare_uses(&[ResourceUse::texture(target.texture(), Access::WRITE)]);
                pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            }
        }
        let index = self.fx.queue.submit([encoder.finish()?])?;
        self.fx.queue.wait_timeout(index, Duration::from_secs(30))?;

        Ok(OutputFrame {
            texture: target,
            size: self.desc.size,
            meta: self.desc.working.meta(),
        })
    }
}

/// 確定フレーム。テクスチャはプール貸し出しで、破棄で戻る。
/// 参照を複製して保持しないこと (再利用後は別内容になる)。
pub struct OutputFrame {
    texture: PooledTexture,
    size: [u32; 2],
    meta: ColorMeta,
}

impl OutputFrame {
    #[must_use]
    pub const fn texture(&self) -> &Texture {
        self.texture.texture()
    }

    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    #[must_use]
    pub const fn meta(&self) -> ColorMeta {
        self.meta
    }

    /// リニア RGBA を f32 で読み戻す (検証・プレビュー用)。
    ///
    /// # Errors
    ///
    /// bindless id 取得失敗、提出・読み戻し失敗の場合。
    pub fn read_pixels(&self, fx: &Ephekta) -> Result<Vec<[f32; 4]>> {
        let [w, h] = self.size;
        let bytes = u64::from(w) * u64::from(h) * 16;
        let staging = fx.device.create_buffer(&BufferDesc {
            label: Some("ephekta-readback"),
            size: bytes.max(16),
            kind: BufferKind::Scattered,
            element_stride: Some(16),
            flags: BufferFlags::COPY_SRC,
        })?;
        let source_id = self
            .texture()
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or(Error::MissingBindlessId("working"))?;
        let output_id = staging
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("staging"))?;
        let mut encoder = fx.device.create_command_encoder(Some("ephekta-readback"));
        {
            let mut pass = encoder.begin_compute_pass(Some("ephekta-readback"));
            pass.set_pipeline(&fx.readback);
            pass.set_bindings(&[source_id, output_id], &[w, h]);
            pass.declare_uses(&[
                ResourceUse::texture(self.texture(), Access::READ | Access::SAMPLED),
                ResourceUse::buffer(&staging, Access::WRITE),
            ]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let index = fx.queue.submit([encoder.finish()?])?;
        fx.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
        fx.queue.read_buffer(&staging, 0, &mut raw)?;
        let (pixels, _) = raw.as_chunks::<16>();
        Ok(pixels
            .iter()
            .map(|c| {
                let (words, _) = c.as_chunks::<4>();
                let mut px = [0.0f32; 4];
                for (dst, src) in px.iter_mut().zip(words) {
                    *dst = f32::from_le_bytes(*src);
                }
                px
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_meta_presets() {
        assert_eq!(ColorMeta::bt709_limited().range, Range::Limited);
        assert_eq!(
            Output::Linear.meta(WorkingSpace::Linear709),
            ColorMeta::linear709()
        );
        assert_eq!(Transform::identity().scale, [1.0, 1.0]);
    }
}
