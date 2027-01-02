//! Shared GPU test setup.
//!
//! Tests skip without an adapter; CI sets `EPHEKTA_REQUIRE_GPU=1` so a
//! missing adapter fails there instead. The one exception is the Apple
//! Paravirtual device (hosted macOS CI): shader texture accesses do not
//! land reliably on it, so GPU tests skip there even when required. A
//! raw-Metal control with no ngpu code (direct binding, CPU-uploaded
//! texel read back through a shader) failed 32/32 on that device while
//! CPU upload + blit readback and buffer-writing kernels passed 32/32
//! (ngpu #108/#109). Every ephekta GPU test is shader texture access,
//! so none of them can be judged on that device; real hardware still
//! runs them.

use ephekta::ngpu::api::device::{AdapterRequestDesc, Device, Instance, Queue, RuntimeDesc};

/// Run `f` on a device/queue pair, or skip (returning `None`) when
/// no suitable adapter exists. The brand `'d` cannot escape, so
/// the test body lives inside the closure.
pub fn with_gpu<R>(f: impl for<'d> FnOnce(Device<'d>, Queue<'d>) -> R) -> Option<R> {
    let require = std::env::var_os("EPHEKTA_REQUIRE_GPU").is_some();
    let attempt = (|| {
        let instance = Instance::new()?;
        let adapter = instance.request_adapter(&AdapterRequestDesc::default())?;
        let info = adapter.get_info();
        eprintln!("adapter: {info:?}");
        if info.name.to_lowercase().contains("paravirtual") {
            eprintln!(
                "skip: paravirtual device {} does not land shader texture \
                 accesses reliably; GPU tests run on real hardware only",
                info.name
            );
            return Ok(None);
        }
        let runtime = adapter.request_runtime(&RuntimeDesc::default())?;
        Device::with(runtime, f).map(Some)
    })();
    match attempt {
        Ok(pair) => pair,
        Err(e) => {
            assert!(!require, "no GPU: {e}");
            eprintln!("skip: no GPU: {e}");
            None
        }
    }
}
