//! CPU reference for histogram counting, equalization,
//! CLAHE, and Canny edge detection (slice 6). Mirrors
//! `cv_hist.slang` / `cv_canny.slang` exactly, including the
//! 256-level quantization of float gray values and the
//! integer Canny pipeline.
//!
//! Algorithms adapted from kornia-rs
//! (<https://github.com/kornia/kornia-rs>), Apache-2.0; see
//! `NOTICE` in the repository root.

/// Quantize a gray value to a 256-level value: non-positive
/// and NaN are 0, at or above 1 is 255, else
/// round-half-to-even(`value * 255`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the rounded value is in 0..=255 by the guards"
)]
pub fn quantize_level(value: f32) -> u32 {
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= 1.0 {
        return 255;
    }
    (value * 255.0).round_ties_even() as u32
}

fn levels(src: &[f32]) -> Vec<u32> {
    src.iter().map(|v| quantize_level(*v)).collect()
}

/// Histogram of a row-major gray image into `num_bins` bins.
///
/// Level `l` lands in bin `(l * num_bins) / 256` (1..=256
/// bins), kornia's `compute_histogram` binning. An out-of-range
/// `num_bins` yields an empty vector; the GPU entry point
/// rejects it instead.
#[must_use]
pub fn histogram(src: &[f32], num_bins: u32) -> Vec<u32> {
    if !(1..=256).contains(&num_bins) {
        return Vec::new();
    }
    let mut hist = vec![0u32; num_bins as usize];
    for level in levels(src) {
        let bin = (level * num_bins / 256) as usize;
        if let Some(count) = hist.get_mut(bin) {
            *count += 1;
        }
    }
    hist
}

/// Equalization LUT from a 256-bin histogram: kornia's
/// `equalize_lut` (byte-exact with `cv2.equalizeHist`,
/// round-half-to-even, identity for a constant image).
fn equalize_lut(hist: &[u32; 256], total: u32) -> [u32; 256] {
    let mut cdf = [0u32; 256];
    let mut acc = 0u32;
    let mut cdf_min = 0u32;
    for (i, count) in hist.iter().enumerate() {
        acc += count;
        if let Some(slot) = cdf.get_mut(i) {
            *slot = acc;
        }
        if cdf_min == 0 && acc > 0 {
            cdf_min = acc;
        }
    }
    let mut lut = [0u32; 256];
    if total == cdf_min {
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = u32::try_from(i).unwrap_or(255);
        }
        return lut;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts are exact in f32 at image scales"
    )]
    let scale = 255.0f32 / (total - cdf_min) as f32;
    for (i, slot) in lut.iter_mut().enumerate() {
        let diff = i64::from(cdf.get(i).copied().unwrap_or(0)) - i64::from(cdf_min);
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "diff is bounded by the pixel count; result clamped"
        )]
        let v = (diff as f32 * scale).round_ties_even() as i32;
        *slot = u32::try_from(v.clamp(0, 255)).unwrap_or(0);
    }
    lut
}

/// Histogram equalization of a row-major gray image. Output
/// values are `level / 255`.
#[must_use]
#[expect(clippy::cast_precision_loss, reason = "levels are exact in f32")]
pub fn equalize_hist(src: &[f32]) -> Vec<f32> {
    let quantized = levels(src);
    let mut hist = [0u32; 256];
    for level in &quantized {
        if let Some(count) = hist.get_mut(*level as usize) {
            *count += 1;
        }
    }
    let total = u32::try_from(src.len()).unwrap_or(u32::MAX);
    let lut = equalize_lut(&hist, total);
    quantized
        .iter()
        .map(|level| lut.get(*level as usize).copied().unwrap_or(0) as f32 / 255.0)
        .collect()
}

/// Tile geometry, integer clip limit, and LUT scales derived
/// from (size, grid, clip), kornia's `clahe_geometry`.
#[derive(Debug, Clone, Copy)]
pub(in crate::cv) struct ClaheGeometry {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub clip_limit: i32,
    pub lut_scale: f32,
    pub inv_tw: f32,
    pub inv_th: f32,
}

pub(in crate::cv) fn clahe_geometry(
    size: [u32; 2],
    grid: [u32; 2],
    clip_limit: f64,
) -> Option<ClaheGeometry> {
    let [w, h] = size;
    let [tiles_x, tiles_y] = grid;
    if w == 0 || h == 0 || tiles_x == 0 || tiles_y == 0 {
        return None;
    }
    // Padding rule: only when both axes divide evenly is the
    // image used as-is; otherwise both axes pad by
    // `tiles - size % tiles`, so a divisible axis gets one
    // full extra tile.
    let (tile_w, tile_h) = if w.is_multiple_of(tiles_x) && h.is_multiple_of(tiles_y) {
        (w / tiles_x, h / tiles_y)
    } else {
        (
            (w + (tiles_x - w % tiles_x)) / tiles_x,
            (h + (tiles_y - h % tiles_y)) / tiles_y,
        )
    };
    let tile_area = u64::from(tile_w) * u64::from(tile_h);
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "kornia's f64 clip derivation; validated finite by callers"
    )]
    let clip = if clip_limit > 0.0 {
        ((clip_limit * tile_area as f64 / 256.0) as i32).max(1)
    } else {
        0
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "tile sizes are exact in f32 at the validated caps"
    )]
    Some(ClaheGeometry {
        tiles_x,
        tiles_y,
        tile_w,
        tile_h,
        clip_limit: clip,
        lut_scale: 255.0f32 / tile_area as f32,
        inv_tw: 1.0f32 / tile_w as f32,
        inv_th: 1.0f32 / tile_h as f32,
    })
}

const fn reflect_101(p: i64, len: i64) -> i64 {
    if len <= 1 {
        return 0;
    }
    let period = 2 * len - 2;
    let m = p.rem_euclid(period);
    if m < len { m } else { period - m }
}

/// CLAHE of a row-major gray image.
///
/// Per-tile clipped histograms over the reflect-101-extended
/// image, tile LUTs, bilinear blend with explicit `fma` in
/// kornia's order.
/// `clip_limit <= 0` disables clipping. Output values are
/// `level / 255`. An invalid grid yields an empty vector;
/// the GPU entry point rejects it instead.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "coordinates and levels are exact in f32/i32 at image scales"
)]
pub fn clahe(src: &[f32], size: [u32; 2], clip_limit: f64, grid: [u32; 2]) -> Vec<f32> {
    let Some(g) = clahe_geometry(size, grid, clip_limit) else {
        return Vec::new();
    };
    let [w, h] = size;
    let quantized = levels(src);
    let level_at = |x: u32, y: u32| -> u32 {
        let sx = reflect_101(i64::from(x), i64::from(w)) as u32;
        let sy = reflect_101(i64::from(y), i64::from(h)) as u32;
        quantized.get((sy * w + sx) as usize).copied().unwrap_or(0)
    };
    // Per-tile LUTs, tile-major.
    let mut luts = vec![0u32; (g.tiles_x * g.tiles_y * 256) as usize];
    for ty in 0..g.tiles_y {
        for tx in 0..g.tiles_x {
            let mut hist = [0i32; 256];
            for ly in 0..g.tile_h {
                for lx in 0..g.tile_w {
                    let level = level_at(tx * g.tile_w + lx, ty * g.tile_h + ly);
                    if let Some(count) = hist.get_mut(level as usize) {
                        *count += 1;
                    }
                }
            }
            if g.clip_limit > 0 {
                let mut clipped = 0i32;
                for bin in &mut hist {
                    if *bin > g.clip_limit {
                        clipped += *bin - g.clip_limit;
                        *bin = g.clip_limit;
                    }
                }
                let batch = clipped / 256;
                let mut residual = clipped - batch * 256;
                for bin in &mut hist {
                    *bin += batch;
                }
                if residual != 0 {
                    let step = (256 / residual).max(1);
                    let mut i = 0i32;
                    while i < 256 && residual > 0 {
                        if let Some(bin) = hist.get_mut(i as usize) {
                            *bin += 1;
                        }
                        i += step;
                        residual -= 1;
                    }
                }
            }
            let base = ((ty * g.tiles_x + tx) * 256) as usize;
            let mut sum = 0i32;
            for (i, bin) in hist.iter().enumerate() {
                sum += bin;
                let v = (sum as f32 * g.lut_scale).round_ties_even() as i32;
                if let Some(slot) = luts.get_mut(base + i) {
                    *slot = v.clamp(0, 255) as u32;
                }
            }
        }
    }
    // Bilinear blend of the four surrounding tile LUTs.
    let lut_at = |tx: u32, ty: u32, level: u32| -> f32 {
        luts.get(((ty * g.tiles_x + tx) * 256 + level) as usize)
            .copied()
            .unwrap_or(0) as f32
    };
    let mut dst = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let tyf = (y as f32).mul_add(g.inv_th, -0.5);
        let ty1 = tyf.floor() as i32;
        let ya = tyf - ty1 as f32;
        let ya1 = 1.0 - ya;
        let iy1 = ty1.max(0) as u32;
        let iy2 = (ty1 + 1).min(g.tiles_y as i32 - 1) as u32;
        for x in 0..w {
            let txf = (x as f32).mul_add(g.inv_tw, -0.5);
            let tx1 = txf.floor() as i32;
            let xa = txf - tx1 as f32;
            let xa1 = 1.0 - xa;
            let ix1 = tx1.max(0) as u32;
            let ix2 = (tx1 + 1).min(g.tiles_x as i32 - 1) as u32;
            let level = quantized.get((y * w + x) as usize).copied().unwrap_or(0);
            let i1 = lut_at(ix1, iy1, level).mul_add(xa1, lut_at(ix2, iy1, level) * xa);
            let i2 = lut_at(ix1, iy2, level).mul_add(xa1, lut_at(ix2, iy2, level) * xa);
            let res = i1.mul_add(ya1, i2 * ya);
            dst.push(res.round_ties_even().clamp(0.0, 255.0) / 255.0);
        }
    }
    dst
}

/// Threshold preparation shared by the GPU entry point and
/// the reference: swap if reversed, L2 clamp to 32767 and
/// square, floor. Mirrors kornia/cv2.
pub(in crate::cv) fn canny_thresholds(low: f32, high: f32, l2_gradient: bool) -> (i32, i32) {
    let (mut lo, mut hi) = (f64::from(low), f64::from(high));
    if lo > hi {
        std::mem::swap(&mut lo, &mut hi);
    }
    if l2_gradient {
        lo = lo.min(32767.0);
        hi = hi.min(32767.0);
        if lo > 0.0 {
            lo *= lo;
        }
        if hi > 0.0 {
            hi *= hi;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "floor then saturating cast, as kornia"
    )]
    (lo.floor() as i32, hi.floor() as i32)
}

/// Canny edge detection of a row-major gray image.
///
/// Integer Sobel gradients (replicate borders), L1 or L2
/// magnitude, `OpenCV`'s fixed-point sector NMS with its
/// tie-breaks, and hysteresis reachability from strong
/// pixels over weak candidates. Thresholds are in 0..=255
/// Sobel-magnitude units. Output is 1.0 on edges, 0.0
/// elsewhere.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "levels and magnitudes are small integers"
)]
pub fn canny(
    src: &[f32],
    size: [u32; 2],
    low_thresh: f32,
    high_thresh: f32,
    l2_gradient: bool,
) -> Vec<f32> {
    let [width, height] = size;
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let (low, high) = canny_thresholds(low_thresh, high_thresh, l2_gradient);
    let quantized = levels(src);
    let level_at = |x: i64, y: i64| -> i32 {
        let cx = x.clamp(0, i64::from(width) - 1) as u32;
        let cy = y.clamp(0, i64::from(height) - 1) as u32;
        quantized
            .get((cy * width + cx) as usize)
            .copied()
            .unwrap_or(0) as i32
    };
    let mut mag = vec![0i32; (width * height) as usize];
    let mut grad = vec![(0i32, 0i32); (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let (x, y) = (i64::from(x), i64::from(y));
            let p00 = level_at(x - 1, y - 1);
            let p01 = level_at(x, y - 1);
            let p02 = level_at(x + 1, y - 1);
            let p10 = level_at(x - 1, y);
            let p12 = level_at(x + 1, y);
            let p20 = level_at(x - 1, y + 1);
            let p21 = level_at(x, y + 1);
            let p22 = level_at(x + 1, y + 1);
            let dx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
            let dy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
            let index = (y as u32 * width + x as u32) as usize;
            if let Some(slot) = grad.get_mut(index) {
                *slot = (dx, dy);
            }
            if let Some(slot) = mag.get_mut(index) {
                *slot = if l2_gradient {
                    dx * dx + dy * dy
                } else {
                    dx.abs() + dy.abs()
                };
            }
        }
    }
    let mag_at = |x: i64, y: i64| -> i32 {
        if x < 0 || y < 0 || x >= i64::from(width) || y >= i64::from(height) {
            return 0;
        }
        mag.get((y as u32 * width + x as u32) as usize)
            .copied()
            .unwrap_or(0)
    };
    // Labels: 0 candidate, 1 non-edge, 2 edge.
    let mut label = vec![1u8; (width * height) as usize];
    let mut stack: Vec<usize> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            let m = mag.get(index).copied().unwrap_or(0);
            if m <= low {
                continue;
            }
            let (xs, ys) = grad.get(index).copied().unwrap_or((0, 0));
            let (x, y) = (i64::from(x), i64::from(y));
            let ax = xs.abs();
            let y15 = ys.abs() << 15;
            let tg22x = ax * 13573;
            let is_max = if y15 < tg22x {
                m > mag_at(x - 1, y) && m >= mag_at(x + 1, y)
            } else if y15 > tg22x + (ax << 16) {
                m > mag_at(x, y - 1) && m >= mag_at(x, y + 1)
            } else {
                let s = if (xs ^ ys) < 0 { -1 } else { 1 };
                m > mag_at(x - s, y - 1) && m > mag_at(x + s, y + 1)
            };
            if is_max {
                if m > high {
                    if let Some(slot) = label.get_mut(index) {
                        *slot = 2;
                    }
                    stack.push(index);
                } else if let Some(slot) = label.get_mut(index) {
                    *slot = 0;
                }
            }
        }
    }
    hysteresis(&mut label, size, stack);
    label
        .iter()
        .map(|l| if *l == 2 { 1.0 } else { 0.0 })
        .collect()
}

/// Hysteresis stack flood over candidates (reachability).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "indices are bounded by the image size"
)]
fn hysteresis(label: &mut [u8], size: [u32; 2], mut stack: Vec<usize>) {
    let [width, height] = size;
    while let Some(index) = stack.pop() {
        let (x, y) = (
            i64::from(index as u32 % width),
            i64::from(index as u32 / width),
        );
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= i64::from(width) || ny >= i64::from(height) {
                    continue;
                }
                let n = (ny as u32 * width + nx as u32) as usize;
                if label.get(n) == Some(&0) {
                    if let Some(slot) = label.get_mut(n) {
                        *slot = 2;
                    }
                    stack.push(n);
                }
            }
        }
    }
}
