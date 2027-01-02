//! Frame statistics and texture-pool exhaustion behavior.
//!
//! `FrameStats` counts are structural, so these assertions hold on
//! any adapter and catch pass/allocation regressions in CI. The
//! pool tests pin the documented exhaustion contract (see
//! `Ephekta::with_pool_budget`): evict retained textures to fit,
//! error only when checked-out bytes alone leave no room, never
//! wait and never exceed the budget. Skipped without an adapter /
//! on paravirtual (see `tests/common`); CI sets
//! `EPHEKTA_REQUIRE_GPU=1`.

use std::time::Duration;

use ephekta::{Effect, Ephekta, Error, FrameDesc, Output, PlanarOutputDesc, ToneMap};

mod common;

use common::with_gpu;

/// Estimated bytes of one 64x64 `Rgba16Float` pooled texture.
const FRAME_64: u64 = 64 * 64 * 8;

fn linear_desc(size: [u32; 2]) -> FrameDesc {
    FrameDesc::new(size)
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

fn grade_frame<'d>(fx: &Ephekta<'d>) -> ephekta::OutputFrame<'d> {
    let mut frame = fx.begin(linear_desc([64, 64])).expect("begin");
    frame
        .effect(Effect::Grade {
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
            saturation: 1.0,
        })
        .expect("effect");
    frame.finish().expect("finish")
}

#[test]
fn empty_frame_stats_count_clear_only() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");

        let first = fx
            .begin(linear_desc([64, 64]))
            .expect("begin")
            .finish()
            .expect("finish");
        let stats = first.stats();
        assert_eq!(stats.recorded_ops, 0);
        // Clear only: linear output returns the working texture.
        assert_eq!(stats.passes, 1);
        assert_eq!(stats.dispatches, 1);
        assert_eq!(stats.workgroups, 16);
        assert_eq!(stats.pooled_textures_acquired, 1);
        assert_eq!(stats.pooled_texture_bytes_acquired, FRAME_64);
        assert_eq!(stats.scratch_buffers, 0);
        // First finish compiles the clear pipeline.
        assert!(stats.pipelines_created >= 1, "{stats:?}");
        assert_eq!(stats.pool.budget_bytes, ephekta::DEFAULT_POOL_BUDGET);
        assert_eq!(stats.pool.live_bytes, FRAME_64);
        assert_eq!(fx.texture_pool_stats(), stats.pool);
        first.wait(&fx).expect("wait");
        drop(first);

        // Warmed up: identical structure, no new pipelines.
        let second = fx
            .begin(linear_desc([64, 64]))
            .expect("begin")
            .finish()
            .expect("finish");
        let stats = second.stats();
        assert_eq!(stats.passes, 1);
        assert_eq!(stats.dispatches, 1);
        assert_eq!(stats.pipelines_created, 0);
        second.wait(&fx).expect("wait");
    });
}

#[test]
fn effect_frame_stats_count_post_pass_and_scratch_reuse() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");

        let first = grade_frame(&fx);
        let stats = first.stats();
        assert_eq!(stats.recorded_ops, 1);
        // Clear + one post pass.
        assert_eq!(stats.passes, 2);
        assert_eq!(stats.dispatches, 2);
        assert_eq!(stats.workgroups, 32);
        // Working + post destination (which becomes the output).
        assert_eq!(stats.pooled_textures_acquired, 2);
        assert_eq!(stats.pooled_texture_bytes_acquired, 2 * FRAME_64);
        // Post params + LUT buffers, both newly created.
        assert_eq!(stats.scratch_buffers, 2);
        assert_eq!(stats.scratch_buffers_created, 2);
        assert_eq!(stats.scratch_buffers_reused, 0);
        assert!(stats.scratch_bytes > 0);
        first
            .wait_timeout(&fx, Duration::from_secs(30))
            .expect("wait first");
        drop(first);

        // Same frame again: scratch comes from the pool.
        let second = grade_frame(&fx);
        let stats = second.stats();
        assert_eq!(stats.passes, 2);
        assert_eq!(stats.scratch_buffers, 2);
        assert_eq!(stats.scratch_buffers_created, 0);
        assert_eq!(stats.scratch_buffers_reused, 2);
        second.wait(&fx).expect("wait second");
    });
}

#[test]
fn planar_stats_count_one_pass_per_plane() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        let out = fx
            .begin(FrameDesc::new([64, 64]))
            .expect("begin")
            .finish_planar(PlanarOutputDesc::nv12_bt709_limited())
            .expect("finish_planar");
        let stats = out.stats();
        assert_eq!(stats.recorded_ops, 0);
        // Clear + Y plane + UV plane.
        assert_eq!(stats.passes, 3);
        assert_eq!(stats.dispatches, 3);
        // 64x64 luma (16 workgroups) + 32x32 chroma (4).
        assert_eq!(stats.workgroups, 16 + 16 + 4);
        // Only the working texture is pooled; planes are owned.
        assert_eq!(stats.pooled_textures_acquired, 1);
        assert_eq!(stats.pool.live_bytes, 0);
        out.wait(&fx).expect("wait");
    });
}

#[test]
fn pool_exhaustion_errors_instead_of_waiting_or_exceeding() {
    let _ = with_gpu(|device, queue| {
        // Budget fits exactly one 64x64 working/output texture.
        let fx = Ephekta::with_pool_budget(&device, &queue, FRAME_64).expect("ephekta");
        let held = fx
            .begin(linear_desc([64, 64]))
            .expect("begin")
            .finish()
            .expect("first finish fits the budget");
        assert_eq!(fx.texture_pool_stats().live_bytes, FRAME_64);
        assert_eq!(fx.texture_pool_stats().budget_bytes, FRAME_64);

        // While the output is checked out, another frame cannot fit:
        // finish fails and the frame is not submitted.
        let result = fx.begin(linear_desc([64, 64])).expect("begin").finish();
        let Err(error) = result else {
            panic!("second finish must exhaust the pool");
        };
        assert!(matches!(error, Error::Ngpu(_)), "{error:?}");
        assert!(
            error.to_string().contains("texture pool exhausted"),
            "{error}"
        );
        // The budget was not exceeded to make it fit.
        let pool = fx.texture_pool_stats();
        assert!(pool.live_bytes + pool.pooled_bytes <= pool.budget_bytes);

        // Dropping the held output returns it; the next frame fits
        // again (reuse, or eviction of the retained texture).
        held.wait(&fx).expect("wait held");
        drop(held);
        assert_eq!(fx.texture_pool_stats().live_bytes, 0);
        let next = fx
            .begin(linear_desc([64, 64]))
            .expect("begin")
            .finish()
            .expect("finish after drop fits again");
        next.wait(&fx).expect("wait next");
    });
}

#[test]
fn pool_evicts_retained_textures_to_fit_new_size() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::with_pool_budget(&device, &queue, FRAME_64).expect("ephekta");
        let first = fx
            .begin(linear_desc([64, 64]))
            .expect("begin")
            .finish()
            .expect("finish");
        first.wait(&fx).expect("wait");
        drop(first);
        assert_eq!(fx.texture_pool_stats().pooled_bytes, FRAME_64);

        // A different size cannot reuse the retained texture and does
        // not fit beside it, so the retained entry is evicted rather
        // than the finish failing.
        let small = fx
            .begin(linear_desc([32, 32]))
            .expect("begin")
            .finish()
            .expect("eviction makes room");
        let pool = fx.texture_pool_stats();
        assert_eq!(pool.live_bytes, 32 * 32 * 8);
        assert_eq!(pool.pooled_bytes, 0);
        small.wait(&fx).expect("wait small");
    });
}
