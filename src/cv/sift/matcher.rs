//! Brute-force SIFT descriptor matching (slice 7). See
//! the parent module docs.

use std::time::Duration;

use ngpu::api::encoder::{BufferUse, ResourceUse};
use ngpu::api::resource::{BufferUsage, ResourceAccess};

use super::SIFT_DESCRIPTOR_LEN;
use crate::{Ephekta, Error, PipelineKind, Result};

/// One descriptor match: `query[query]` matched
/// `train[train]` at L2 `distance` (descriptors are the
/// 0..=255-scaled values of
/// [`Ephekta::cv_sift_detect_and_compute`], so distances
/// are in those units).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SiftMatch {
    pub query: u32,
    pub train: u32,
    pub distance: f32,
}

impl<'d> Ephekta<'d> {
    /// Match query descriptors against train descriptors by
    /// brute-force nearest neighbour on the GPU, with
    /// Lowe's ratio test: a match survives when
    /// `best < ratio^2 * second` on squared distances, as
    /// in kornia-imgproc's sift matcher. `ratio >= 1.0`
    /// disables the test; a single train descriptor always
    /// survives it. `cross_check` additionally requires
    /// each pair to be a mutual nearest neighbour (a second
    /// dispatch with the sets swapped). Matches come back
    /// in query order. This submits and waits.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCv`] for a non-finite or negative
    /// `ratio`; missing bindless id, buffer creation,
    /// pipeline, submit, or readback failure otherwise.
    pub fn cv_sift_match(
        &self,
        query: &[[f32; SIFT_DESCRIPTOR_LEN]],
        train: &[[f32; SIFT_DESCRIPTOR_LEN]],
        ratio: f32,
        cross_check: bool,
    ) -> Result<Vec<SiftMatch>> {
        if !ratio.is_finite() || ratio < 0.0 {
            return Err(Error::InvalidCv(
                "SIFT match ratio must be finite and non-negative",
            ));
        }
        if query.is_empty() || train.is_empty() {
            return Ok(Vec::new());
        }
        let forward = self.sift_match_scan(query, train)?;
        let reverse = if cross_check {
            Some(self.sift_match_scan(train, query)?)
        } else {
            None
        };
        let ratio2 = ratio * ratio;
        let mut matches = Vec::new();
        for (index, &(best_index, best, second)) in forward.iter().enumerate() {
            if best_index < 0.0 {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "best index is a non-negative train index in f32"
            )]
            let train_index = best_index as u32;
            // Kornia's spelling: a NaN distance rejects, and
            // a lone candidate (second = +inf sentinel)
            // survives.
            #[expect(
                clippy::neg_cmp_op_on_partial_ord,
                reason = "negated form rejects NaN distances, as kornia's matcher"
            )]
            if ratio2 < 1.0 && second < f32::MAX && !(best < ratio2 * second) {
                continue;
            }
            if let Some(reverse) = &reverse {
                let mutual = reverse
                    .get(train_index as usize)
                    .is_some_and(|&(rev_index, _, _)| {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "descriptor counts are exact in f32 at practical sizes"
                        )]
                        let expected = index as f32;
                        rev_index.to_bits() == expected.to_bits()
                    });
                if !mutual {
                    continue;
                }
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "query index fits u32 at practical sizes"
            )]
            matches.push(SiftMatch {
                query: index as u32,
                train: train_index,
                distance: best.sqrt(),
            });
        }
        Ok(matches)
    }

    /// One nearest-neighbour scan: per query descriptor,
    /// `(best train index or -1, best squared distance,
    /// second squared distance)`.
    fn sift_match_scan(
        &self,
        query: &[[f32; SIFT_DESCRIPTOR_LEN]],
        train: &[[f32; SIFT_DESCRIPTOR_LEN]],
    ) -> Result<Vec<(f32, f32, f32)>> {
        let upload =
            |label: &str, set: &[[f32; SIFT_DESCRIPTOR_LEN]]| -> Result<crate::gpu::Buffer<'d>> {
                let buffer = crate::gpu::create_buffer(
                    &self.device,
                    Some(label),
                    u64::try_from(set.len()).unwrap_or(1) * 512,
                    16,
                    BufferUsage::COPY_SRC,
                )?;
                let mut raw = Vec::with_capacity(set.len() * 512);
                for descriptor in set {
                    for value in descriptor {
                        raw.extend_from_slice(&value.to_le_bytes());
                    }
                }
                self.queue.write_buffer_sync(&buffer, 0, &raw)?;
                Ok(buffer)
            };
        let query_buf = upload("ephekta-cv-sift-query", query)?;
        let train_buf = upload("ephekta-cv-sift-train", train)?;
        let output = self.sift_buffer(
            "ephekta-cv-sift-match-out",
            u32::try_from(query.len()).unwrap_or(u32::MAX),
        )?;
        let query_id = query_buf
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv sift query"))?;
        let train_id = train_buf
            .bindless_id(ResourceAccess::Read)
            .ok_or(Error::MissingBindlessId("cv sift train"))?;
        let output_id = output
            .bindless_id(ResourceAccess::Write)
            .ok_or(Error::MissingBindlessId("cv sift match out"))?;
        let pipeline = self.pipelines.get(PipelineKind::CvSiftMatch)?;
        let query_count = u32::try_from(query.len()).unwrap_or(u32::MAX);
        let train_count = u32::try_from(train.len()).unwrap_or(u32::MAX);
        let mut encoder = crate::gpu::encoder(&self.device, Some("ephekta-cv-sift-match"));
        {
            let pass = crate::gpu::begin_compute(&mut encoder, Some("ephekta-cv-sift-match"));
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(
                &[query_id, train_id, output_id],
                ngpu::api::encoder::PushWords::new([query_count, train_count]),
            );
            pass.declare_uses(&[
                ResourceUse::buffer(&query_buf, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&train_buf, BufferUse::COMPUTE_STORAGE_READ),
                ResourceUse::buffer(&output, BufferUse::COMPUTE_STORAGE_WRITE),
            ]);
            pass.dispatch_workgroups(
                crate::gpu::workgroups(query_count.div_ceil(64))?,
                crate::gpu::workgroups(1)?,
                crate::gpu::workgroups(1)?,
            );
        }
        let index = self.queue.submit([encoder.finish()?])?;
        self.queue.wait_timeout(index, Duration::from_secs(30))?;
        let mut raw = vec![0u8; query.len() * 16];
        self.queue.read_buffer(&output, 0, &mut raw)?;
        let (chunks, _) = raw.as_chunks::<16>();
        Ok(chunks
            .iter()
            .map(|chunk| {
                let (words, _) = chunk.as_chunks::<4>();
                let word = |i: usize| words.get(i).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
                (word(0), word(1), word(2))
            })
            .collect())
    }
}
