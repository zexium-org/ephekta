//! Scratch-buffer reuse: per-frame params buffers return to the pool
//! after submit and are reused by later frames instead of being
//! recreated. Skipped without an adapter / on paravirtual (see
//! `tests/common`); CI sets `EPHEKTA_REQUIRE_GPU=1`.

use std::time::Duration;

use ephekta::{Effect, Ephekta, FrameDesc, Output, ToneMap};

mod common;

use common::with_gpu;

fn desc() -> FrameDesc {
    FrameDesc::new([64, 64])
        .with_output(Output::Linear)
        .with_tone_map(ToneMap::None)
}

fn grade_frame<'d>(fx: &Ephekta<'d>, saturation: f32) -> ephekta::OutputFrame<'d> {
    let mut frame = fx.begin(desc()).expect("begin");
    frame
        .effect(Effect::Grade {
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
            saturation,
        })
        .expect("effect");
    frame.finish().expect("finish")
}

#[test]
fn scratch_buffers_are_reused_across_frames() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        assert_eq!(fx.scratch_pool_stats(), (0, 0));

        let first = grade_frame(&fx, 1.0);
        first
            .wait_timeout(&fx, Duration::from_secs(30))
            .expect("wait first");
        let (count, bytes) = fx.scratch_pool_stats();
        assert!(
            count > 0 && bytes > 0,
            "pool after first frame: {count} buffers, {bytes} bytes"
        );

        // Second identical frame must reuse, not grow the pool.
        let second = grade_frame(&fx, 1.0);
        second
            .wait_timeout(&fx, Duration::from_secs(30))
            .expect("wait second");
        assert_eq!(fx.scratch_pool_stats(), (count, bytes));
    });
}

#[test]
fn in_flight_frames_do_not_share_scratch() {
    let _ = with_gpu(|device, queue| {
        let fx = Ephekta::new(&device, &queue).expect("ephekta");
        // Two frames submitted without waiting between them. If the second
        // frame reused the first frame's params buffer and overwrote it
        // before the GPU read it, results could cross-contaminate; the
        // pool only hands out entries whose fence has completed.
        let first = grade_frame(&fx, 1.0);
        let second = grade_frame(&fx, 1.0);
        for out in [first, second] {
            out.wait_timeout(&fx, Duration::from_secs(30))
                .expect("wait");
            let pixels = out.read_pixels(&fx).expect("readback");
            assert!(pixels.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
        }
    });
}
