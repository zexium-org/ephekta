//! Every ephekta compute shader must compile and form a pipeline
//! under the canonical `cs_main` entry point ngpu pipelines request.
//!
//! ngpu's Slang compiler is no longer public API, so compilation is
//! exercised through pipeline creation on a real adapter (skipped
//! when none exists, unless `EPHEKTA_REQUIRE_GPU` is set). That
//! compiles for the adapter's target only; the other targets are
//! covered by the GPU tests on those backends. The Apple
//! Paravirtual device is not skipped here: shader compilation is
//! CPU work and does not touch its unreliable texture accesses.

use ephekta::ngpu::api::device::{AdapterRequestDesc, Device, Instance, RuntimeDesc};
use ephekta::ngpu::api::pipeline::ComputePipelineDesc;
use ephekta::ngpu::api::shader::{ComputeStage, ShaderDesc};

fn shaders() -> Vec<(&'static str, String)> {
    let geom_common = include_str!("../src/shader/geom_common.slang");
    let light_common = include_str!("../src/shader/lighting_common.slang");
    vec![
        ("clear", include_str!("../src/shader/clear.slang").into()),
        (
            "composite",
            include_str!("../src/shader/composite.slang").into(),
        ),
        ("output", include_str!("../src/shader/output.slang").into()),
        (
            "readback",
            include_str!("../src/shader/readback.slang").into(),
        ),
        (
            "geom_cull",
            format!(
                "{geom_common}{}",
                include_str!("../src/shader/geom_cull.slang")
            ),
        ),
        (
            "geom_bin_count",
            format!(
                "{geom_common}{}",
                include_str!("../src/shader/geom_bin_count.slang")
            ),
        ),
        (
            "geom_scan",
            format!(
                "{geom_common}{}",
                include_str!("../src/shader/geom_scan.slang")
            ),
        ),
        (
            "geom_bin_fill",
            format!(
                "{geom_common}{}",
                include_str!("../src/shader/geom_bin_fill.slang")
            ),
        ),
        (
            "geom_raster",
            format!(
                "{geom_common}{}",
                include_str!("../src/shader/geom_raster.slang")
            ),
        ),
        (
            "geom_resolve",
            include_str!("../src/shader/geom_resolve.slang").into(),
        ),
        ("post", include_str!("../src/shader/post.slang").into()),
        (
            "light_visibility",
            format!(
                "{light_common}{}",
                include_str!("../src/shader/lighting_visibility.slang")
            ),
        ),
        (
            "light_shade",
            format!(
                "{light_common}{}",
                include_str!("../src/shader/lighting_shade.slang")
            ),
        ),
        (
            "light_temporal",
            format!(
                "{light_common}{}",
                include_str!("../src/shader/lighting_temporal.slang")
            ),
        ),
        (
            "light_atrous",
            format!(
                "{light_common}{}",
                include_str!("../src/shader/lighting_atrous.slang")
            ),
        ),
        (
            "light_shade_rt",
            format!(
                "{light_common}{}",
                include_str!("../src/shader/lighting_rt.slang")
            ),
        ),
        (
            "temporal",
            include_str!("../src/shader/temporal.slang").into(),
        ),
        ("planar", include_str!("../src/shader/planar.slang").into()),
        ("planes", include_str!("../src/shader/planes.slang").into()),
    ]
}

fn cv_shaders() -> Vec<(&'static str, String)> {
    vec![
        ("cv", include_str!("../src/shader/cv.slang").into()),
        ("cv_nms", include_str!("../src/shader/cv_nms.slang").into()),
        ("cv_lk", include_str!("../src/shader/cv_lk.slang").into()),
        (
            "cv_warp",
            include_str!("../src/shader/cv_warp.slang").into(),
        ),
        (
            "cv_filter",
            include_str!("../src/shader/cv_filter.slang").into(),
        ),
        (
            "cv_depth",
            include_str!("../src/shader/cv_depth.slang").into(),
        ),
        (
            "cv_tsdf",
            include_str!("../src/shader/cv_tsdf.slang").into(),
        ),
        (
            "cv_hist",
            include_str!("../src/shader/cv_hist.slang").into(),
        ),
        (
            "cv_canny",
            include_str!("../src/shader/cv_canny.slang").into(),
        ),
        (
            "cv_sift",
            include_str!("../src/shader/cv_sift.slang").into(),
        ),
        (
            "cv_sift_match",
            include_str!("../src/shader/cv_sift_match.slang").into(),
        ),
        (
            "cv_region",
            include_str!("../src/shader/cv_region.slang").into(),
        ),
    ]
}

#[test]
fn all_shaders_compile_as_cs_main() {
    let require = std::env::var_os("EPHEKTA_REQUIRE_GPU").is_some();
    let attempt = (|| {
        let instance = Instance::new()?;
        let adapter = instance.request_adapter(&AdapterRequestDesc::default())?;
        eprintln!("adapter: {:?}", adapter.get_info());
        let runtime = adapter.request_runtime(&RuntimeDesc::default())?;
        Device::with(runtime, |device, _queue| {
            for (name, source) in shaders().into_iter().chain(cv_shaders()) {
                let shader = device
                    .create_shader_as::<ComputeStage>(&ShaderDesc {
                        label: Some(name),
                        source: &source,
                        gpu_types: &[],
                    })
                    .unwrap_or_else(|error| panic!("{name}: {error:?}"));
                let desc = ComputePipelineDesc {
                    label: Some(name),
                    shader: &shader,
                };
                // The RT shade shader needs the ray-query proof. On an
                // adapter without ray query it cannot form a pipeline;
                // shader compilation above still ran.
                let pipeline = if name == "light_shade_rt" {
                    match device.capability_ray_query() {
                        Some(proof) => device
                            .create_compute_pipeline::<
                                ephekta::ngpu::api::pipeline::AnySignature,
                                _,
                            >(proof, None, &desc),
                        None => continue,
                    }
                } else {
                    device.create_compute_pipeline::<ephekta::ngpu::api::pipeline::AnySignature, _>(
                        (),
                        None,
                        &desc,
                    )
                };
                pipeline.unwrap_or_else(|error| panic!("{name}: {error:?}"));
            }
        })
    })();
    if let Err(error) = attempt {
        assert!(!require, "no GPU: {error:?}");
        eprintln!("skip: no GPU: {error:?}");
    }
}
