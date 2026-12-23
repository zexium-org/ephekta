//! 空フレームが GPU で通ること (Phase 0 の検証)。
//! アダプタ無し環境では skip。CI は `EPHEKTA_REQUIRE_GPU=1` で必須化。

use ephekta::ngpu::api::{Device, Instance, RequestAdapterOptions, RuntimeDescriptor};
use ephekta::{ColorMeta, Ephekta, FrameDesc};

fn gpu() -> Option<(Device, ephekta::ngpu::api::Queue)> {
    let require = std::env::var_os("EPHEKTA_REQUIRE_GPU").is_some();
    let attempt = (|| {
        let instance = Instance::new()?;
        let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
        eprintln!("adapter: {:?}", adapter.get_info());
        let runtime = adapter.request_runtime(&RuntimeDescriptor::default())?;
        Device::new(runtime)
    })();
    match attempt {
        Ok(pair) => Some(pair),
        Err(e) => {
            assert!(!require, "no GPU: {e}");
            eprintln!("skip: no GPU: {e}");
            None
        }
    }
}

#[test]
fn empty_frame_is_transparent_black() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    let frame = fx.begin(FrameDesc::new([64, 64])).expect("begin");
    assert_eq!(frame.layer_count(), 0);
    let out = frame.finish().expect("finish");
    assert_eq!(out.size(), [64, 64]);
    assert_eq!(out.meta(), ColorMeta::linear709());
    let pixels = out.read_pixels(&fx).expect("readback");
    assert_eq!(pixels.len(), 64 * 64);
    assert!(pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
}

#[test]
fn zero_size_is_error() {
    let Some((device, queue)) = gpu() else { return };
    let mut fx = Ephekta::new(&device, &queue).expect("ephekta");
    assert!(fx.begin(FrameDesc::new([0, 64])).is_err());
}
