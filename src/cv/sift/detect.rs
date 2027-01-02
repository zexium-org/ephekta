//! Extrema dispatch and orientation/descriptor dispatch
//! for SIFT (slice 7). See the parent module docs.

#![expect(
    clippy::indexing_slicing,
    reason = "descriptor slots are bounded by construction"
)]

use super::{
    Candidate, MAX_ORIENTATIONS, SIFT_DESCRIPTOR_LEN, SiftFeatures, SiftKeypoint, SiftOctave,
    SiftParams, SiftPyramid,
};
use crate::cv::GrayImage;
use crate::{Ephekta, Error, Result};

impl<'d> Ephekta<'d> {
    /// Refined extrema of one `DoG` layer of one octave.
    pub(super) fn sift_extrema(
        &self,
        planes: &SiftOctave<'d>,
        octave: u32,
        layer: u32,
        params: &SiftParams,
        capacity: u32,
    ) -> Result<Vec<Candidate>> {
        let [w, h] = planes.size;
        if w <= 2 * super::IMG_BORDER || h <= 2 * super::IMG_BORDER {
            return Ok(Vec::new());
        }
        let dog = |index: i64| -> Result<&GrayImage<'d>> {
            let clamped = index.clamp(0, i64::from(params.layers) + 1);
            planes
                .dog
                .get(usize::try_from(clamped).unwrap_or(0))
                .ok_or(Error::InvalidCv("SIFT DoG layer missing"))
        };
        let layer_i = i64::from(layer);
        let five = [
            dog(layer_i - 2)?,
            dog(layer_i - 1)?,
            dog(layer_i)?,
            dog(layer_i + 1)?,
            dog(layer_i + 2)?,
        ];
        let points = self.sift_buffer("ephekta-cv-sift-points", capacity)?;
        let counter = self.sift_dummy_counter()?;
        let dummy = self.sift_dummy_buffer()?;
        let dst = self.cv_create_gray([1, 1])?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "sizes, counts, and layer numbers are exact in f32 at the validated caps"
        )]
        let pass_params = [
            w as f32,
            h as f32,
            capacity as f32,
            layer as f32,
            0.5 * params.contrast_threshold / params.layers as f32,
            params.contrast_threshold,
            params.edge_threshold,
            params.layers as f32,
        ];
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-sift-clear"));
        crate::gpu::clear_buffer(&mut encoder, &counter)?;
        let _ = self.queue.submit([encoder.finish()?])?;
        self.sift_pass(
            &dst,
            &five,
            &points,
            &counter,
            &dummy,
            &pass_params,
            2,
            [w, h],
        )?;
        self.sift_wait()?;
        let mut raw_count = [0u8; 4];
        self.queue.read_buffer(&counter, 0, &mut raw_count)?;
        let count = u32::from_le_bytes(raw_count);
        if count > capacity {
            return Err(Error::InvalidCv(
                "too many SIFT extrema; raise contrast threshold or set max_keypoints",
            ));
        }
        let mut raw = vec![0u8; count as usize * 16];
        if !raw.is_empty() {
            self.queue.read_buffer(&points, 0, &mut raw)?;
        }
        let (chunks, _) = raw.as_chunks::<16>();
        Ok(chunks
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                let word = |i: usize| words.get(i).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
                Candidate {
                    x: word(0),
                    y: word(1),
                    layer_pos: word(2),
                    response: word(3),
                    octave,
                }
            })
            .collect())
    }

    /// Orientation assignment and descriptors for refined
    /// extrema, grouped by (octave, layer) so each dispatch
    /// reads one Gaussian plane.
    #[expect(
        clippy::too_many_lines,
        reason = "grouping, dispatch, readback, and final sort are one linear flow"
    )]
    pub(super) fn sift_describe(
        &self,
        pyramid: &SiftPyramid<'d>,
        candidates: &[Candidate],
        params: &SiftParams,
    ) -> Result<SiftFeatures> {
        let mut keypoints = Vec::new();
        let mut descriptors = Vec::new();
        // Group indices by (octave, layer), preserving the
        // strongest-first order within each group; the final
        // sort restores global order.
        let mut groups: Vec<((u32, u32), Vec<usize>)> = Vec::new();
        for (index, candidate) in candidates.iter().enumerate() {
            let key = (candidate.octave, candidate.layer());
            if let Some((_, members)) = groups.iter_mut().find(|(k, _)| *k == key) {
                members.push(index);
            } else {
                groups.push((key, vec![index]));
            }
        }
        for ((octave, layer), members) in groups {
            let planes = pyramid
                .octaves
                .get(octave as usize)
                .ok_or(Error::InvalidCv("SIFT octave missing"))?;
            let gaussian = planes
                .gaussian
                .get(layer as usize)
                .ok_or(Error::InvalidCv("SIFT gaussian layer missing"))?;
            let count = u32::try_from(members.len()).unwrap_or(u32::MAX);
            let points = self.sift_buffer("ephekta-cv-sift-kp", count)?;
            let mut raw = Vec::with_capacity(members.len() * 16);
            for &index in &members {
                let candidate = candidates
                    .get(index)
                    .ok_or(Error::InvalidCv("SIFT candidate missing"))?;
                let sigma_oct = params.layer_sigma(candidate.layer_pos);
                for value in [candidate.x, candidate.y, sigma_oct, candidate.response] {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
            }
            self.queue.write_buffer_sync(&points, 0, &raw)?;
            let slots = count * MAX_ORIENTATIONS;
            let desc = self.sift_buffer("ephekta-cv-sift-desc", slots * 33)?;
            let counter = self.sift_dummy_counter()?;
            let dst = self.cv_create_gray([1, 1])?;
            let [w, h] = planes.size;
            #[expect(
                clippy::cast_precision_loss,
                reason = "sizes and counts are exact in f32 at the validated caps"
            )]
            let pass_params = [w as f32, h as f32, count as f32, 0.0, 0.0, 0.0, 0.0, 0.0];
            self.sift_pass(
                &dst,
                &[gaussian, gaussian, gaussian, gaussian, gaussian],
                &points,
                &counter,
                &desc,
                &pass_params,
                3,
                [count, 1],
            )?;
            self.sift_wait()?;
            let mut raw = vec![0u8; slots as usize * 33 * 16];
            self.queue.read_buffer(&desc, 0, &mut raw)?;
            let (chunks, _) = raw.as_chunks::<16>();
            let word = |chunk: &[u8; 16], lane: usize| {
                let (words, _) = chunk.as_chunks::<4>();
                words
                    .get(lane)
                    .map_or(0.0, |bytes| f32::from_le_bytes(*bytes))
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "octave scale is a power of two up to 128"
            )]
            let scale = (1u32 << octave) as f32;
            for (member, &index) in members.iter().enumerate() {
                let candidate = candidates
                    .get(index)
                    .ok_or(Error::InvalidCv("SIFT candidate missing"))?;
                for slot in 0..MAX_ORIENTATIONS as usize {
                    let base = (member * MAX_ORIENTATIONS as usize + slot) * 33;
                    let header = chunks
                        .get(base)
                        .ok_or(Error::InvalidCv("SIFT descriptor slot missing"))?;
                    if word(header, 1) < 0.5 {
                        continue;
                    }
                    let mut descriptor = [0.0f32; SIFT_DESCRIPTOR_LEN];
                    for chunk_index in 0..32 {
                        let chunk = chunks
                            .get(base + 1 + chunk_index)
                            .ok_or(Error::InvalidCv("SIFT descriptor slot missing"))?;
                        for lane in 0..4 {
                            descriptor[chunk_index * 4 + lane] = word(chunk, lane);
                        }
                    }
                    keypoints.push(SiftKeypoint {
                        x: candidate.x * scale,
                        y: candidate.y * scale,
                        size: 2.0 * params.layer_sigma(candidate.layer_pos) * scale,
                        angle: word(header, 0),
                        response: candidate.response,
                        octave,
                        layer,
                    });
                    descriptors.push(descriptor);
                }
            }
        }
        // Strongest first, deterministic ties, cap applied
        // again because orientation peaks multiply entries.
        let mut paired: Vec<(SiftKeypoint, [f32; SIFT_DESCRIPTOR_LEN])> =
            keypoints.into_iter().zip(descriptors).collect();
        paired.sort_by(|a, b| {
            b.0.response
                .total_cmp(&a.0.response)
                .then(a.0.octave.cmp(&b.0.octave))
                .then(a.0.y.total_cmp(&b.0.y))
                .then(a.0.x.total_cmp(&b.0.x))
                .then(a.0.angle.total_cmp(&b.0.angle))
        });
        if params.max_keypoints > 0 {
            paired.truncate(params.max_keypoints as usize);
        }
        let (keypoints, descriptors) = paired.into_iter().unzip();
        Ok(SiftFeatures {
            keypoints,
            descriptors,
        })
    }
}
