//! Every ephekta compute shader must compile under the canonical
//! `cs_main` entry point ngpu pipelines request. This runs without a
//! GPU so a broken shader fails here instead of in the GPU tests.

use std::path::PathBuf;

use ephekta::ngpu::api::slang::{ShaderTarget, SlangCompiler, SlangStage};
use ephekta::ngpu::api::{OptimizationLevel, ShaderLibrary};

fn ngpu_std_search_path() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ephekta-ngpu-std-{}", std::process::id()));
    for (name, source) in ShaderLibrary::ngpu_std().modules() {
        let path = dir.join(format!("{name}.slang"));
        std::fs::create_dir_all(path.parent().expect("module parent")).expect("create dir");
        std::fs::write(&path, source).expect("write ngpu_std module");
    }
    dir
}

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
    let Ok(compiler) = SlangCompiler::new() else {
        eprintln!("skip: Slang compiler unavailable");
        return;
    };
    let dir = ngpu_std_search_path();
    let path = dir.to_string_lossy().into_owned();
    for (name, source) in shaders().into_iter().chain(cv_shaders()) {
        // ngpu defines NGPU_RAY_QUERY when the adapter reports ray-query
        // support; the RT shade shader only compiles with it.
        let defines: &[(&str, &str)] = if name == "light_shade_rt" {
            &[("NGPU_RAY_QUERY", "1")]
        } else {
            &[]
        };
        for target in [ShaderTarget::Spirv, ShaderTarget::Metal, ShaderTarget::Dxil] {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                &source,
                target,
                &[("cs_main", SlangStage::Compute)],
                &[&path],
                defines,
                &[],
                OptimizationLevel::Default,
            );
            if let Err(error) = result {
                // DXIL needs the DXC downstream compiler, which ngpu only
                // embeds on Windows; other targets must always compile.
                let message = format!("{error:?}");
                assert!(
                    target == ShaderTarget::Dxil
                        && (message.contains("failed to load downstream compiler")
                            || message.contains("pass-through compiler not found")),
                    "{name} {target:?}: {message}"
                );
            }
        }
    }
}
