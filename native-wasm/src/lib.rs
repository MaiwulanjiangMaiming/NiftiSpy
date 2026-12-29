mod painter;
use wasm_bindgen::prelude::*;
use std::cmp::{max, min};
#[path = "../../native/src/volume.rs"]
mod volume;
use volume::{extract_slice_impl, parse_header_impl, voxel_value, Axis, Header};

// Match the JS painter exactly. Its first argument is the normalized
// window's lower edge, not the center. Keep all arithmetic in f64 through
// byte conversion, including partial vectors and narrow windows.
fn apply_window_level_simd(data: &[f32], lo: f64, width: f64, min: f64, max: f64) -> Vec<u8> {
    let range = if width == 0.0 || width.is_nan() { 1.0 } else { width };
    let span = max - min;
    let span = if span == 0.0 || span.is_nan() { 1.0 } else { span };
    let mut out = vec![0u8; data.len()];
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        while i + 2 <= data.len() {
            let v = f64x2(data[i] as f64, data[i + 1] as f64);
            let norm = f64x2_div(f64x2_sub(v, f64x2_splat(min)), f64x2_splat(span));
            let t = f64x2_div(f64x2_sub(norm, f64x2_splat(lo)), f64x2_splat(range));
            let bytes = f64x2_add(f64x2_mul(t, f64x2_splat(255.0)), f64x2_splat(0.5));
            // Rust float-to-u8 casts saturate and map NaN to 0.
            out[i] = f64x2_extract_lane::<0>(bytes) as u8;
            out[i + 1] = f64x2_extract_lane::<1>(bytes) as u8;
            i += 2;
        }
    }
    while i < data.len() {
        let norm = (data[i] as f64 - min) / span;
        out[i] = (((norm - lo) / range) * 255.0 + 0.5) as u8;
        i += 1;
    }
    out
}

// ── SIMD bilinear resample ──────────────────────────────────────────────

fn resample_slice_simd(data: &[f32], src_width: usize, src_height: usize, dst_width: usize, dst_height: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_width * dst_height];
    let x_ratio = if dst_width > 0 && src_width > 0 { src_width as f32 / dst_width as f32 } else { 1.0 };
    let y_ratio = if dst_height > 0 && src_height > 0 { src_height as f32 / dst_height as f32 } else { 1.0 };

    // Process 4 pixels at a time for SIMD auto-vectorization
    let mut y = 0;
    while y < dst_height {
        let mut x = 0;
        while x + 4 <= dst_width {
            // Batch 4 x-coordinates — compiler can auto-vectorize
            for dx in 0..4 {
                let xi = x + dx;
                let src_x = xi as f32 * x_ratio;
                let src_y = y as f32 * y_ratio;
                let x0 = (src_x as usize).min(src_width - 1);
                let y0 = (src_y as usize).min(src_height - 1);
                let x1 = (x0 + 1).min(src_width - 1);
                let y1 = (y0 + 1).min(src_height - 1);
                let xf = src_x - x0 as f32;
                let yf = src_y - y0 as f32;
                let v00 = data[y0 * src_width + x0];
                let v10 = data[y0 * src_width + x1];
                let v01 = data[y1 * src_width + x0];
                let v11 = data[y1 * src_width + x1];
                let v0 = v00 * (1.0 - xf) + v10 * xf;
                let v1 = v01 * (1.0 - xf) + v11 * xf;
                out[y * dst_width + xi] = v0 * (1.0 - yf) + v1 * yf;
            }
            x += 4;
        }
        while x < dst_width {
            let src_x = x as f32 * x_ratio;
            let src_y = y as f32 * y_ratio;
            let x0 = (src_x as usize).min(src_width - 1);
            let y0 = (src_y as usize).min(src_height - 1);
            let x1 = (x0 + 1).min(src_width - 1);
            let y1 = (y0 + 1).min(src_height - 1);
            let xf = src_x - x0 as f32;
            let yf = src_y - y0 as f32;
            let v00 = data[y0 * src_width + x0];
            let v10 = data[y0 * src_width + x1];
            let v01 = data[y1 * src_width + x0];
            let v11 = data[y1 * src_width + x1];
            let v0 = v00 * (1.0 - xf) + v10 * xf;
            let v1 = v01 * (1.0 - xf) + v11 * xf;
            out[y * dst_width + x] = v0 * (1.0 - yf) + v1 * yf;
            x += 1;
        }
        y += 1;
    }
    out
}

#[cfg_attr(not(feature = "window-only"), wasm_bindgen)]
pub fn wasm_parse_header(data: &[u8]) -> Option<String> {
    parse_header_impl(data).and_then(|h| serde_json::to_string(&h).ok())
}

#[cfg_attr(not(feature = "window-only"), wasm_bindgen)]
pub fn wasm_extract_slice(data: &[u8], header_json: &str, axis: &str, index: usize) -> Option<Vec<u8>> {
    let header: Header = serde_json::from_str(header_json).ok()?;
    let axis_enum = match axis {
        "axial" => Axis::Axial,
        "coronal" => Axis::Coronal,
        "sagittal" => Axis::Sagittal,
        _ => return None,
    };
    let (slice, _w, _h) = extract_slice_impl(data, &header, axis_enum, index)?;
    // Return as raw bytes (f32 little-endian)
    let mut out = Vec::with_capacity(slice.len() * 4);
    for v in &slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Some(out)
}

#[cfg_attr(not(feature = "window-only"), wasm_bindgen)]
pub fn wasm_extract_preview(data: &[u8]) -> Option<String> {
    let header = parse_header_impl(data)?;
    let axial_idx = header.nz / 2;
    let coronal_idx = header.ny / 2;
    let sagittal_idx = header.nx / 2;

    let (axial, aw, ah) = extract_slice_impl(data, &header, Axis::Axial, axial_idx)?;
    let (coronal, cw, ch) = extract_slice_impl(data, &header, Axis::Coronal, coronal_idx)?;
    let (sagittal, sw, sh) = extract_slice_impl(data, &header, Axis::Sagittal, sagittal_idx)?;

    // Find min/max across all slices
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for slice in [&axial, &coronal, &sagittal] {
        for v in slice {
            if !v.is_finite() { continue; }
            if *v < min_val { min_val = *v; }
            if *v > max_val { max_val = *v; }
        }
    }
    if !min_val.is_finite() { min_val = 0.0; max_val = 1.0; }
    if min_val == max_val { max_val = min_val + 1.0; }

    // Return as JSON with base64-encoded slice data
    let result = serde_json::json!({
        "header": header,
        "axial": {
            "data": base64_encode_f32(&axial),
            "width": aw,
            "height": ah,
        },
        "coronal": {
            "data": base64_encode_f32(&coronal),
            "width": cw,
            "height": ch,
        },
        "sagittal": {
            "data": base64_encode_f32(&sagittal),
            "width": sw,
            "height": sh,
        },
        "min": min_val,
        "max": max_val,
    });
    Some(result.to_string())
}

#[wasm_bindgen]
pub fn wasm_apply_window_level(data: &[f32], window_low: f64, window_width: f64, global_min: f64, global_max: f64) -> Vec<u8> {
    apply_window_level_simd(data, window_low, window_width, global_min, global_max)
}

#[cfg_attr(not(feature = "window-only"), wasm_bindgen)]
pub fn wasm_resample_slice(data: &[f32], src_width: usize, src_height: usize, dst_width: usize, dst_height: usize) -> Vec<u8> {
    let out = resample_slice_simd(data, src_width, src_height, dst_width, dst_height);
    let mut bytes = Vec::with_capacity(out.len() * 4);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

#[cfg_attr(not(feature = "window-only"), wasm_bindgen)]
pub fn wasm_get_volume_stats(data: &[u8], header_json: &str) -> Option<String> {
    let header: Header = serde_json::from_str(header_json).ok()?;
    let n = header.validated_frame(data.len())?;

    // Streaming pass: Welford's online algorithm
    let sample_step = max(1, n / 200000);
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut count = 0usize;
    let mut samples = Vec::new();

    for i in (0..n).step_by(sample_step) {
        let v = voxel_value(data, &header, i) as f64;
        if !v.is_finite() { continue; }
        if v < min_val { min_val = v; }
        if v > max_val { max_val = v; }
        count += 1;
        let delta = v - mean;
        mean += delta / count as f64;
        let delta2 = v - mean;
        m2 += delta * delta2;
        samples.push(v);
    }

    if count == 0 { return None; }
    if min_val == max_val {
        max_val = min_val + 1.0;
    }

    let variance = if count > 1 { m2 / (count - 1) as f64 } else { 0.0 };
    let std_val = variance.sqrt();

    // Histogram
    let num_bins = 256;
    let range = max_val - min_val;
    let mut histogram = vec![0u32; num_bins];
    for &v in &samples {
        let bin = if range > 0.0 {
            min(num_bins - 1, ((v - min_val) / range * num_bins as f64) as usize)
        } else { 0 };
        histogram[bin] += 1;
    }

    // Percentiles
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p1 = samples[samples.len() / 100].min(max_val).max(min_val);
    let p5 = samples[samples.len() / 20].min(max_val).max(min_val);
    let p95 = samples[samples.len() * 19 / 20].min(max_val).max(min_val);
    let p99 = samples[samples.len() * 99 / 100].min(max_val).max(min_val);

    let result = serde_json::json!({
        "min": min_val, "max": max_val, "mean": mean, "std": std_val,
        "p1": p1, "p5": p5, "p95": p95, "p99": p99,
        "histogram": histogram,
    });
    Some(result.to_string())
}

// ── SIMD feature detection ────────────────────────────────────────────

#[wasm_bindgen]
pub fn wasm_has_simd() -> bool {
    // This function returns true if the WASM module was compiled with SIMD support.
    // The browser must support WASM SIMD (V8, SpiderMonkey, JavaScriptCore all do since 2021).
    #[cfg(target_feature = "simd128")]
    { true }
    #[cfg(not(target_feature = "simd128"))]
    { false }
}

// ── Helper: base64 encode f32 array ────────────────────────────────────

fn base64_encode_f32(data: &[f32]) -> String {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    // Simple base64 encoding (no external dependency)
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    let chunks = bytes.chunks(3);
    for chunk in chunks {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(CHARS[((triple >> 18) & 0x3F) as usize] as char);
        out.push(CHARS[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(CHARS[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(CHARS[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}
