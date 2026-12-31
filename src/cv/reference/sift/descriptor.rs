//! Orientation assignment and descriptor computation for
//! the CPU SIFT reference (slice 7), mirroring mode 3 of
//! `cv_sift.slang`. See the parent module docs.

use super::super::super::sift::{Candidate, MAX_ORIENTATIONS, SIFT_DESCRIPTOR_LEN, SiftParams};
use super::at;

pub(super) fn gradient_angle_deg(dx: f32, dy: f32) -> f32 {
    let angle = dy.atan2(dx) * (180.0 / std::f32::consts::PI);
    if angle < 0.0 { angle + 360.0 } else { angle }
}

/// Orientation peaks (degrees) for one extremum over its
/// Gaussian plane, at most [`MAX_ORIENTATIONS`].
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "coordinates and bins are small exact values"
)]
pub(super) fn orientations(
    plane: &[f32],
    size: [u32; 2],
    candidate: &Candidate,
    params: &SiftParams,
) -> Vec<f32> {
    let px = candidate.x.round_ties_even() as i64;
    let py = candidate.y.round_ties_even() as i64;
    let sigma_oct = params.layer_sigma(candidate.layer_pos);
    let radius = (4.5 * sigma_oct).round_ties_even() as i64;
    let sigma = 1.5 * sigma_oct;
    let exp_scale = -1.0 / (2.0 * sigma * sigma);
    let mut temphist = [0.0f32; 36];
    let y0 = (py - radius).max(1);
    let y1 = (py + radius).min(i64::from(size[1]) - 2);
    let x0 = (px - radius).max(1);
    let x1 = (px + radius).min(i64::from(size[0]) - 2);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = at(plane, size, x + 1, y) - at(plane, size, x - 1, y);
            let dy = at(plane, size, x, y - 1) - at(plane, size, x, y + 1);
            let mag = (dx * dx + dy * dy).sqrt();
            let ang = gradient_angle_deg(dx, dy);
            let mut bin = (ang * (36.0 / 360.0)).round_ties_even() as i64;
            if bin >= 36 {
                bin -= 36;
            }
            if bin < 0 {
                bin += 36;
            }
            let ddx = x - px;
            let ddy = y - py;
            let weight = ((ddx * ddx + ddy * ddy) as f32 * exp_scale).exp();
            temphist[bin as usize] += weight * mag;
        }
    }
    let mut hist = [0.0f32; 36];
    let mut omax = 0.0f32;
    for i in 0..36 {
        hist[i] = (temphist[(i + 34) % 36] + temphist[(i + 2) % 36]) * (1.0 / 16.0)
            + (temphist[(i + 35) % 36] + temphist[(i + 1) % 36]) * (4.0 / 16.0)
            + temphist[i] * (6.0 / 16.0);
        omax = omax.max(hist[i]);
    }
    let mag_thr = omax * 0.8;
    let mut angles = Vec::new();
    for j in 0..36 {
        if angles.len() >= MAX_ORIENTATIONS as usize {
            break;
        }
        let l = if j > 0 { j - 1 } else { 35 };
        let r = if j < 35 { j + 1 } else { 0 };
        if hist[j] > hist[l] && hist[j] > hist[r] && hist[j] >= mag_thr {
            let den = hist[l] - 2.0 * hist[j] + hist[r];
            let mut bin = j as f32 + 0.5 * (hist[l] - hist[r]) / den;
            if bin < 0.0 {
                bin += 36.0;
            } else if bin >= 36.0 {
                bin -= 36.0;
            }
            let mut angle = 360.0 - (360.0 / 36.0) * bin;
            if (angle - 360.0).abs() < f32::EPSILON {
                angle = 0.0;
            }
            angles.push(angle);
        }
    }
    angles
}

/// One 128-element descriptor, mirroring the shader.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "coordinates and bins are small exact values"
)]
pub(super) fn descriptor(
    plane: &[f32],
    size: [u32; 2],
    candidate: &Candidate,
    angle_deg: f32,
    params: &SiftParams,
) -> [f32; SIFT_DESCRIPTOR_LEN] {
    let px = candidate.x.round_ties_even() as i64;
    let py = candidate.y.round_ties_even() as i64;
    let sigma_oct = params.layer_sigma(candidate.layer_pos);
    let mut ori = 360.0 - angle_deg;
    if (ori - 360.0).abs() < f32::EPSILON {
        ori = 0.0;
    }
    let rad = ori * (std::f32::consts::PI / 180.0);
    let hist_width = 3.0 * sigma_oct;
    let radius = (hist_width * std::f32::consts::SQRT_2 * 2.5).round_ties_even() as i64;
    let cos_t = rad.cos() / hist_width;
    let sin_t = rad.sin() / hist_width;
    let mut hist = [0.0f32; 360];
    for i in -radius..=radius {
        let y = py + i;
        if y <= 0 || y >= i64::from(size[1]) - 1 {
            continue;
        }
        for j in -radius..=radius {
            let x = px + j;
            if x <= 0 || x >= i64::from(size[0]) - 1 {
                continue;
            }
            let c_rot = j as f32 * cos_t - i as f32 * sin_t;
            let r_rot = j as f32 * sin_t + i as f32 * cos_t;
            let rbin = r_rot + 1.5;
            let cbin = c_rot + 1.5;
            if !(rbin > -1.0 && rbin < 4.0 && cbin > -1.0 && cbin < 4.0) {
                continue;
            }
            let dx = at(plane, size, x + 1, y) - at(plane, size, x - 1, y);
            let dy = at(plane, size, x, y - 1) - at(plane, size, x, y + 1);
            let mag = (dx * dx + dy * dy).sqrt();
            let ang = gradient_angle_deg(dx, dy);
            let weight = mag * ((c_rot * c_rot + r_rot * r_rot) * (-1.0 / 8.0)).exp();
            let obin = (ang - ori) * (8.0 / 360.0);
            let r0 = rbin.floor() as i64;
            let c0 = cbin.floor() as i64;
            let mut o0 = obin.floor() as i64;
            let rf = rbin - r0 as f32;
            let cf = cbin - c0 as f32;
            let of = obin - o0 as f32;
            if o0 < 0 {
                o0 += 8;
            } else if o0 >= 8 {
                o0 -= 8;
            }
            for dr in 0..=1i64 {
                let wr = if dr == 0 { 1.0 - rf } else { rf };
                for dc in 0..=1i64 {
                    let wc = if dc == 0 { 1.0 - cf } else { cf };
                    for dob in 0..=1i64 {
                        let wo = if dob == 0 { 1.0 - of } else { of };
                        let idx = (((r0 + 1 + dr) * 6 + (c0 + 1 + dc)) * 10 + o0 + dob) as usize;
                        hist[idx] += weight * wr * wc * wo;
                    }
                }
            }
        }
    }
    let mut raw = [0.0f32; SIFT_DESCRIPTOR_LEN];
    for i in 0..4 {
        for j in 0..4 {
            let idx = ((i + 1) * 6 + (j + 1)) * 10;
            hist[idx] += hist[idx + 8];
            for k in 0..8 {
                raw[(i * 4 + j) * 8 + k] = hist[idx + k];
            }
        }
    }
    let norm: f32 = raw.iter().map(|v| v * v).sum();
    let thr = norm.sqrt() * 0.2;
    let mut norm2 = 0.0f32;
    for v in &mut raw {
        *v = v.min(thr);
        norm2 += *v * *v;
    }
    let scale = 512.0 / norm2.sqrt().max(f32::EPSILON);
    raw.map(|v| (v * scale).round_ties_even().clamp(0.0, 255.0))
}
