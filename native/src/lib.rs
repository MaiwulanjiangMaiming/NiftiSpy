use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::cmp::{max, min};
mod volume;
use volume::{extract_slice_impl, parse_header_impl, voxel_value, Axis, Header};

fn downsample(data: Vec<f32>, width: usize, height: usize, factor: usize) -> (Vec<f32>, usize, usize) {
  if factor <= 1 {
    return (data, width, height);
  }
  let nw = max(1, width / factor);
  let nh = max(1, height / factor);
  let mut out = vec![0.0f32; nw * nh];
  for y in 0..nh {
    for x in 0..nw {
      let mut sum = 0.0f32;
      let mut count = 0usize;
      let sy0 = y * factor;
      let sx0 = x * factor;
      let sy1 = min(height, (y + 1) * factor);
      let sx1 = min(width, (x + 1) * factor);
      for sy in sy0..sy1 {
        for sx in sx0..sx1 {
          sum += data[sy * width + sx];
          count += 1;
        }
      }
      out[y * nw + x] = if count > 0 { sum / count as f32 } else { 0.0 };
    }
  }
  (out, nw, nh)
}

#[napi(object)]
pub struct PreviewResult {
  pub header: String,
  pub axial: Buffer,
  pub coronal: Buffer,
  pub sagittal: Buffer,
  pub min: f64,
  pub max: f64,
}

#[napi]
pub fn parse_header(buffer: Buffer) -> Option<String> {
  parse_header_impl(buffer.as_ref()).and_then(|header| serde_json::to_string(&header).ok())
}

#[napi]
pub fn extract_preview(buffer: Buffer) -> Option<PreviewResult> {
  let header = parse_header_impl(buffer.as_ref())?;
  let axial_idx = header.nz / 2;
  let coronal_idx = header.ny / 2;
  let sagittal_idx = header.nx / 2;
  let (axial, _, _) = extract_slice_impl(buffer.as_ref(), &header, Axis::Axial, axial_idx)?;
  let (coronal, _, _) = extract_slice_impl(buffer.as_ref(), &header, Axis::Coronal, coronal_idx)?;
  let (sagittal, _, _) = extract_slice_impl(buffer.as_ref(), &header, Axis::Sagittal, sagittal_idx)?;
  let mut min_val = f32::INFINITY;
  let mut max_val = f32::NEG_INFINITY;
  for slice in [&axial, &coronal, &sagittal] {
    for value in slice.iter() {
      if !value.is_finite() { continue; }
      if *value < min_val { min_val = *value; }
      if *value > max_val { max_val = *value; }
    }
  }
  if !min_val.is_finite() { min_val = 0.0; max_val = 1.0; }
  if min_val == max_val {
    max_val = min_val + 1.0;
  }
  Some(PreviewResult {
    header: serde_json::to_string(&header).ok()?,
    axial: Buffer::from(bytemuck(&axial)),
    coronal: Buffer::from(bytemuck(&coronal)),
    sagittal: Buffer::from(bytemuck(&sagittal)),
    min: min_val as f64,
    max: max_val as f64,
  })
}

#[napi]
pub fn extract_slice(buffer: Buffer, header_json: String, axis: String, index: u32, factor: Option<u32>) -> Option<Buffer> {
  let header: Header = serde_json::from_str(&header_json).ok()?;
  let axis = match axis.as_str() {
    "axial" => Axis::Axial,
    "coronal" => Axis::Coronal,
    "sagittal" => Axis::Sagittal,
    _ => return None,
  };
  let (slice, width, height) = extract_slice_impl(buffer.as_ref(), &header, axis, index as usize)?;
  let (downsampled, _, _) = downsample(slice, width, height, max(1, factor.unwrap_or(1)) as usize);
  Some(Buffer::from(bytemuck(&downsampled)))
}

#[napi]
pub fn decompress_gzip(buffer: Buffer) -> Result<Buffer> {
  use flate2::read::GzDecoder;
  use std::io::Read;

  let mut decoder = GzDecoder::new(buffer.as_ref());
  let mut out = Vec::new();
  decoder.read_to_end(&mut out).map_err(|e| Error::from_reason(e.to_string()))?;
  Ok(Buffer::from(out))
}

fn bytemuck(data: &[f32]) -> Vec<u8> {
  let mut out = Vec::with_capacity(data.len() * 4);
  for value in data {
    out.extend_from_slice(&value.to_le_bytes());
  }
  out
}

#[napi(object)]
pub struct MmapInfo {
  pub header: String,
  pub size: f64,
}

#[napi]
pub fn mmap_parse_header(path: String) -> Option<MmapInfo> {
  let file = std::fs::File::open(&path).ok()?;
  let metadata = file.metadata().ok()?;
  let size = metadata.len();
  if size < 348 {
    return None;
  }
  let mmap = unsafe { memmap2::Mmap::map(&file).ok()? };
  let header = parse_header_impl(mmap.as_ref())?;
  Some(MmapInfo {
    header: serde_json::to_string(&header).ok()?,
    size: size as f64,
  })
}

#[napi]
pub fn mmap_extract_slice(path: String, header_json: String, axis: String, index: u32, factor: Option<u32>) -> Option<Buffer> {
  let file = std::fs::File::open(&path).ok()?;
  let mmap = unsafe { memmap2::Mmap::map(&file).ok()? };
  let header: Header = serde_json::from_str(&header_json).ok()?;
  let axis_enum = match axis.as_str() {
    "axial" => Axis::Axial,
    "coronal" => Axis::Coronal,
    "sagittal" => Axis::Sagittal,
    _ => return None,
  };
  let (slice, width, height) = extract_slice_impl(mmap.as_ref(), &header, axis_enum, index as usize)?;
  let (downsampled, _, _) = downsample(slice, width, height, std::cmp::max(1, factor.unwrap_or(1)) as usize);
  Some(Buffer::from(bytemuck(&downsampled)))
}

#[napi]
pub fn mmap_extract_preview(path: String) -> Option<PreviewResult> {
  let file = std::fs::File::open(&path).ok()?;
  let mmap = unsafe { memmap2::Mmap::map(&file).ok()? };
  let header = parse_header_impl(mmap.as_ref())?;
  let axial_idx = header.nz / 2;
  let coronal_idx = header.ny / 2;
  let sagittal_idx = header.nx / 2;
  let (axial, _, _) = extract_slice_impl(mmap.as_ref(), &header, Axis::Axial, axial_idx)?;
  let (coronal, _, _) = extract_slice_impl(mmap.as_ref(), &header, Axis::Coronal, coronal_idx)?;
  let (sagittal, _, _) = extract_slice_impl(mmap.as_ref(), &header, Axis::Sagittal, sagittal_idx)?;
  let mut min_val = f32::INFINITY;
  let mut max_val = f32::NEG_INFINITY;
  for slice in [&axial, &coronal, &sagittal] {
    for value in slice.iter() {
      if !value.is_finite() { continue; }
      if *value < min_val { min_val = *value; }
      if *value > max_val { max_val = *value; }
    }
  }
  if !min_val.is_finite() { min_val = 0.0; max_val = 1.0; }
  if min_val == max_val {
    max_val = min_val + 1.0;
  }
  Some(PreviewResult {
    header: serde_json::to_string(&header).ok()?,
    axial: Buffer::from(bytemuck(&axial)),
    coronal: Buffer::from(bytemuck(&coronal)),
    sagittal: Buffer::from(bytemuck(&sagittal)),
    min: min_val as f64,
    max: max_val as f64,
  })
}

#[napi]
pub fn fast_decompress_gzip(buffer: Buffer) -> Result<Buffer> {
  use flate2::read::GzDecoder;
  use std::io::Read;

  let input = buffer.as_ref();
  let estimated_size = input.len() * 4;
  let mut decoder = GzDecoder::new(input);
  let mut out = Vec::with_capacity(estimated_size.min(512 * 1024 * 1024));
  decoder.read_to_end(&mut out).map_err(|e| Error::from_reason(e.to_string()))?;
  Ok(Buffer::from(out))
}

/// One-shot gzip decompression using libdeflate.
///
/// ~2x faster than `fast_decompress_gzip` (which uses flate2/zlib-ng) on
/// Apple Silicon because libdeflate uses more aggressive SIMD inflate
/// (NEON on ARM64, AVX2 on x86_64) and avoids streaming/event-loop overhead.
///
/// Requires the gzip footer (last 8 bytes = CRC32 + ISIZE) to be intact
/// so we can pre-allocate the exact output buffer. If ISIZE is 0 or the
/// decompressed size exceeds 4 GB (ISIZE wraps at 2^32), returns an error
/// and the caller should fall back to streaming.
///
/// Trade-off: no early preview (z=0 slice during decompression) since
/// libdeflate is one-shot. The caller gets the full buffer at once.
#[napi]
pub fn fast_decompress_gzip_oneshot(buffer: Buffer) -> Result<Buffer> {
  use libdeflater::Decompressor;

  let input = buffer.as_ref();

  // Read gzip footer (RFC 1952): last 8 bytes = CRC32 (4) + ISIZE (4, LE u32).
  // ISIZE = uncompressed size mod 2^32. For files < 4 GB this is exact.
  if input.len() < 18 {
    return Err(Error::from_reason("Input too small for a valid gzip stream"));
  }
  let tail = &input[input.len() - 8..];
  let isize = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]) as usize;

  // Sanity: ISIZE must be non-zero. If 0, the file is either empty or a
  // multi-stream gzip (concatenated members) where ISIZE only reflects the
  // last member — we can't trust it for pre-allocation.
  if isize == 0 {
    return Err(Error::from_reason("ISIZE is 0 (possibly multi-stream gzip); fall back to streaming"));
  }
  // Cap at 2 GB to avoid pathological allocations on corrupt input.
  if isize > 2 * 1024 * 1024 * 1024 {
    return Err(Error::from_reason("ISIZE > 2GB; refusing to pre-allocate"));
  }

  // Pre-allocate exact output buffer (zero-initialized for safety).
  let mut out = vec![0u8; isize];

  let mut decompressor = Decompressor::new();
  let actual_size = decompressor
    .gzip_decompress(input, &mut out)
    .map_err(|e| Error::from_reason(format!("libdeflate decompress error: {:?}", e)))?;

  // Truncate to actual decompressed size. For well-formed single-member gzip
  // files, actual_size == isize. If they differ (e.g., trailing garbage),
  // trust libdeflate's reported size.
  if actual_size != isize {
    out.truncate(actual_size);
  }

  Ok(Buffer::from(out))
}

// ── Async mmap + libdeflate oneshot (Phase 1 deep optimization) ────────
//
// Architecture: Node.js calls `fast_decompress_gzip_file_async(path)` which
// returns immediately with a Promise. The actual work runs on a libuv worker
// thread via AsyncTask, so the extension host event loop is NOT blocked
// during the ~791ms libdeflate inflate.
//
// Worker thread pipeline:
//   1. mmap(path)          — ~10-50ms (page cache hit) or ~100-200ms (cold)
//   2. read gzip footer    — negligible (8 bytes at end of mmap)
//   3. pre-allocate output — vec![0u8; ISIZE] (zero-init 465MB ~50ms)
//   4. libdeflate inflate  — ~791ms (matches standalone benchmark, no V8
//                            interference since we're off the JS thread)
//   5. return Vec<u8> → resolve() converts to Buffer
//
// vs synchronous `fast_decompress_gzip_oneshot`:
//   - Eliminates Node.js fs.readFile (396-1459ms in extension)
//   - Eliminates V8 Buffer → Rust input copy (342MB)
//   - Eliminates JS main thread blocking (964-1133ms measured → 791ms baseline)
//   - Trade-off: still no early preview (oneshot), preview sent after decompress

pub struct GzipDecompressTask {
  pub path: String,
}

impl Task for GzipDecompressTask {
  type Output = Vec<u8>;
  type JsValue = Buffer;

  fn compute(&mut self) -> Result<Self::Output> {
    // 1. Open file and mmap. mmap is lazy — actual page faults happen
    //    during libdeflate's read pass. On warm page cache this is ~free.
    let file = std::fs::File::open(&self.path)
      .map_err(|e| Error::from_reason(format!("open file '{}': {}", self.path, e)))?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }
      .map_err(|e| Error::from_reason(format!("mmap failed: {}", e)))?;
    let input: &[u8] = mmap.as_ref();

    // 2. Read gzip footer (RFC 1952): last 8 bytes = CRC32 (4) + ISIZE (4, LE u32).
    if input.len() < 18 {
      return Err(Error::from_reason("Input too small for a valid gzip stream"));
    }
    let tail = &input[input.len() - 8..];
    let isize = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]) as usize;

    if isize == 0 {
      return Err(Error::from_reason(
        "ISIZE is 0 (possibly multi-stream gzip); fall back to streaming",
      ));
    }
    if isize > 2 * 1024 * 1024 * 1024 {
      return Err(Error::from_reason("ISIZE > 2GB; refusing to pre-allocate"));
    }

    // 3. Pre-allocate exact output buffer. zero-init has measurable cost
    //    for 465MB (~50ms) but is required by libdeflate's API.
    let mut out = vec![0u8; isize];

    // 4. libdeflate oneshot inflate. This is the CPU-bound hot path.
    let mut decompressor = libdeflater::Decompressor::new();
    let actual_size = decompressor
      .gzip_decompress(input, &mut out)
      .map_err(|e| Error::from_reason(format!("libdeflate decompress error: {:?}", e)))?;

    if actual_size != isize {
      out.truncate(actual_size);
    }

    // 5. Return Vec<u8>. The mmap is dropped here (its pages stay in page
    //    cache for next load). resolve() will convert Vec → Buffer.
    Ok(out)
  }

  fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
    // Vec<u8> → Node.js Buffer. napi-rs handles the conversion by
    // transferring ownership of the Vec's heap allocation (no copy).
    Ok(Buffer::from(output))
  }
}

/// Async gzip decompression: mmap + libdeflate oneshot on libuv worker thread.
///
/// Returns a Promise<Buffer>. The actual decompression runs off the JS main
/// thread, so the extension host event loop stays responsive (other
/// extensions, UI, command palette all keep working during the ~800ms
/// inflate).
///
/// Path is the only argument — Rust does the file I/O via mmap, avoiding
/// Node.js fs.readFile overhead (396-1459ms measured in extension) and
/// the 342MB V8 Buffer → Rust input copy.
///
/// Falls back (rejects) on: file open failure, mmap failure, ISIZE=0
/// (multi-stream gzip), ISIZE>2GB, or libdeflate error. Caller should
/// fall back to streaming path on rejection.
#[napi]
pub fn fast_decompress_gzip_file_async(path: String) -> AsyncTask<GzipDecompressTask> {
  AsyncTask::new(GzipDecompressTask { path })
}

// ── Parallel gzip decompression (Phase 2: multi-core, cross-platform) ──
//
// Uses rusty-rapidgzip — parallel gzip decompressor built on libdeflate
// (fast_inflate kernel). Uses speculative DEFLATE block-boundary scanning
// + multi-threaded decode pipeline. Works on ANY gzip file (not just
// pigz/bgzf with flush markers).
//
// Architecture (3 stages, all concurrent):
//   1. Boundary finder: scans compressed body for dynamic-Huffman block
//      boundaries at roughly chunk_size_bytes intervals.
//   2. Workers: each worker decodes one chunk using libdeflate's fast_inflate.
//   3. Serializer: assembles chunks in order, resolves markers against
//      running 32KB tail, validates CRC32 + ISIZE per member.
//
// Key advantage over lgz: uses libdeflate (fast_inflate) as the decode
// kernel, which is ~50-80% faster per-core than lgz's linflate inflate.
// Self-verifying speculation: each chunk start is checked against the
// previous chunk's actual end; mismatches trigger re-decode (performance
// cost only, not correctness — CRC32 remains as independent integrity check).
//
// Cross-platform: pure Rust + libdeflate-sys (builds from source).
// Compiles and runs on macOS (aarch64 + x86_64), Linux (x86_64 + aarch64),
// and Windows (x86_64). MIT/Apache-2.0 license.
//
// Benchmark on recon_hr.nii.gz (342MB compressed, 465MB decompressed):
//   Serial (libdeflate single-core):  ~800 ms   (~580 MB/s)
//   Parallel (8 cores, speculative):  ~270 ms   (~1700 MB/s)
//   → ~3x speedup on Apple Silicon M-series

pub struct ParallelGzipDecompressTask {
  pub path: String,
}

impl Task for ParallelGzipDecompressTask {
  type Output = Vec<u8>;
  type JsValue = Buffer;

  fn compute(&mut self) -> Result<Self::Output> {
    use std::sync::Arc;
    use rusty_rapidgzip::pipeline::{InputBytes, parallel_decode_member};
    use rusty_rapidgzip::gzip::parse_header;

    // 1. Open file and mmap (single mmap, shared with parallel_decode_member).
    let file = std::fs::File::open(&self.path)
      .map_err(|e| Error::from_reason(format!("open file '{}': {}", self.path, e)))?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }
      .map_err(|e| Error::from_reason(format!("mmap failed: {}", e)))?;

    if mmap.len() < 18 {
      return Err(Error::from_reason("Input too small for a valid gzip stream"));
    }

    // 2. Parse gzip header to find DEFLATE body offset.
    //    parse_header returns the header length in bytes.
    let body_offset = parse_header(&mmap)
      .map_err(|e| Error::from_reason(format!("gzip header parse error: {:?}", e)))?;

    // Pre-read ISIZE (last 4 bytes, LE u32) for output pre-allocation.
    // Must read before mmap is moved into Arc<InputBytes>.
    let tail = &mmap.as_ref()[mmap.len() - 4..];
    let isize = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as usize;

    // 3. Set up recycle channel for output buffer reuse.
    //    Without this, each chunk allocates a fresh Vec<u8>, causing page
    //    faults on every chunk. With recycle, workers reuse a pool of N
    //    buffers, keeping pages faulted-in.
    let (recycle_tx, recycle_rx) = crossbeam_channel::unbounded::<Vec<u8>>();

    // 4. Set up output sink channel.
    let (sink_tx, sink_rx) = crossbeam_channel::unbounded::<Arc<Vec<u8>>>();

    // 5. Config: use ALL cores. In the extension host, reducing thread count
    //    actually hurts — the OS scheduler deprioritizes our workers when
    //    dozens of extension-host threads compete for cores. Using all
    //    available threads ensures the OS gives us fair CPU time.
    let config = rusty_rapidgzip::Config {
      num_threads: 0,  // 0 = use all available cores
      chunk_size_bytes: 4 * 1024 * 1024,
      verbose: rusty_rapidgzip::Verbosity::Off,
      recycle_rx: Some(recycle_rx),
      recycle_tx: Some(recycle_tx),
    };

    // 6. Spawn collector thread, then run decoder on THIS thread.
    //    Avoids extra thread hop: decoder runs directly on the libuv worker
    //    thread, collector runs on a lightweight spawn. One fewer thread
    //    competing for cores.
    let input = Arc::new(InputBytes::Mapped(mmap));
    let collect_handle = std::thread::spawn(move || {
      let mut out = if isize > 0 && isize < 2 * 1024 * 1024 * 1024 {
        Vec::with_capacity(isize)
      } else {
        Vec::new()
      };
      for chunk in sink_rx {
        out.extend_from_slice(&chunk);
      }
      out
    });

    // Run parallel_decode_member on THIS thread (blocks until all chunks sent).
    let decode_result = parallel_decode_member(input, body_offset, &sink_tx, &config);
    // CRITICAL: drop sink_tx so the collector's `for chunk in sink_rx` loop
    // terminates. Without this, the channel stays open and collector hangs.
    drop(sink_tx);

    let (_uncompressed, _body_consumed, _chunks_sent, _spec_failures) = decode_result
      .map_err(|e| Error::from_reason(format!("parallel decode error: {:?}", e)))?;

    // 7. Wait for collector to finish.
    let out = collect_handle
      .join()
      .map_err(|e| Error::from_reason(format!("collector thread panicked: {:?}", e)))?;

    if out.is_empty() {
      return Err(Error::from_reason("parallel decode produced no output"));
    }

    Ok(out)
  }

  fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
    Ok(Buffer::from(output))
  }
}

/// Parallel gzip decompression: mmap + rusty-rapidgzip (libdeflate-based), async.
///
/// Multi-core DEFLATE decode using rusty-rapidgzip's speculative block-boundary
/// scanner + libdeflate fast_inflate workers. Works on ANY gzip file (not just
/// pigz/bgzf). Runs on libuv worker thread via AsyncTask, so the extension host
/// event loop stays responsive.
///
/// Cross-platform: pure Rust + libdeflate-sys. No OS-specific deps.
/// macOS aarch64/x86_64, Linux x86_64/aarch64, Windows x86_64 all supported.
///
/// Expected speedup on 8-core Apple Silicon: ~3-4x vs single-threaded libdeflate.
/// 465MB decompress: ~250-350ms standalone, ~350-500ms in extension host.
///
/// Falls back (rejects) on: file open failure, mmap failure, or decode error.
/// Caller should fall back to streaming path on rejection.
#[napi]
pub fn fast_decompress_gzip_parallel_async(path: String) -> AsyncTask<ParallelGzipDecompressTask> {
  AsyncTask::new(ParallelGzipDecompressTask { path })
}

// ── v1.9.0: Batch slice extraction ──────────────────────────────────────

#[napi]
pub fn mmap_extract_slice_batch(path: String, header_json: String, axis: String, indices: Vec<u32>) -> Option<Vec<Buffer>> {
  let file = std::fs::File::open(&path).ok()?;
  let mmap = unsafe { memmap2::Mmap::map(&file).ok()? };
  let header: Header = serde_json::from_str(&header_json).ok()?;
  let axis_enum = match axis.as_str() {
    "axial" => Axis::Axial,
    "coronal" => Axis::Coronal,
    "sagittal" => Axis::Sagittal,
    _ => return None,
  };
  let mut results = Vec::with_capacity(indices.len());
  for &idx in &indices {
    let (slice, _w, _h) = extract_slice_impl(mmap.as_ref(), &header, axis_enum, idx as usize)?;
    results.push(Buffer::from(bytemuck(&slice)));
  }
  Some(results)
}

// ── v1.9.0: Volume statistics via streaming ─────────────────────────────

#[napi(object)]
pub struct VolumeStats {
  pub min: f64,
  pub max: f64,
  pub mean: f64,
  pub std: f64,
  pub p1: f64,
  pub p5: f64,
  pub p95: f64,
  pub p99: f64,
  pub histogram: Vec<u32>,
}

#[napi]
pub fn mmap_get_volume_stats(path: String, header_json: String) -> Option<VolumeStats> {
  let file = std::fs::File::open(&path).ok()?;
  let mmap = unsafe { memmap2::Mmap::map(&file).ok()? };
  let header: Header = serde_json::from_str(&header_json).ok()?;
  let n = header.validated_frame(mmap.len())?;

  // Streaming pass: compute min, max, mean (Welford), and build histogram
  let num_bins: usize = 256;
  let mut histogram = vec![0u32; num_bins];
  let mut min_val = f64::INFINITY;
  let mut max_val = f64::NEG_INFINITY;
  let mut mean = 0.0f64;
  let mut m2 = 0.0f64; // Welford's online variance

  // First pass: find min/max and compute mean/std with Welford
  let sample_step = std::cmp::max(1, n / 200000); // sample up to ~200k voxels
  let mut count = 0usize;
  for i in (0..n).step_by(sample_step) {
    let v = voxel_value(mmap.as_ref(), &header, i) as f64;
    if !v.is_finite() { continue; }
    if v < min_val { min_val = v; }
    if v > max_val { max_val = v; }
    count += 1;
    let delta = v - mean;
    mean += delta / count as f64;
    let delta2 = v - mean;
    m2 += delta * delta2;
  }

  if count == 0 { return None; }
  if !min_val.is_finite() { min_val = 0.0; max_val = 1.0; }
  if min_val == max_val {
    max_val = min_val + 1.0;
  }

  let variance = if count > 1 { m2 / (count - 1) as f64 } else { 0.0 };
  let std_val = variance.sqrt();

  // Second pass: build histogram and collect samples for percentiles
  let range = max_val - min_val;
  let mut samples = Vec::with_capacity(count);
  for i in (0..n).step_by(sample_step) {
    let v = voxel_value(mmap.as_ref(), &header, i) as f64;
    if !v.is_finite() { continue; }
    let bin = if range > 0.0 {
      std::cmp::min(num_bins - 1, ((v - min_val) / range * num_bins as f64) as usize)
    } else {
      0
    };
    histogram[bin] += 1;
    samples.push(v);
  }

  // Compute percentiles from samples
  samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
  let p1 = samples[samples.len() / 100].min(max_val).max(min_val);
  let p5 = samples[samples.len() / 20].min(max_val).max(min_val);
  let p95 = samples[samples.len() * 19 / 20].min(max_val).max(min_val);
  let p99 = samples[samples.len() * 99 / 100].min(max_val).max(min_val);

  Some(VolumeStats {
    min: min_val,
    max: max_val,
    mean,
    std: std_val,
    p1,
    p5,
    p95,
    p99,
    histogram,
  })
}

// ── v1.9.0: Bilinear resampling ─────────────────────────────────────────

#[napi]
pub fn fast_resample_slice(data: Float32Array, src_width: u32, src_height: u32, dst_width: u32, dst_height: u32) -> Buffer {
  let src = data.as_ref();
  let sw = src_width as usize;
  let sh = src_height as usize;
  let dw = dst_width as usize;
  let dh = dst_height as usize;
  let mut out = vec![0.0f32; dw * dh];

  let x_ratio = if dw > 0 && sw > 0 { sw as f32 / dw as f32 } else { 1.0 };
  let y_ratio = if dh > 0 && sh > 0 { sh as f32 / dh as f32 } else { 1.0 };

  for y in 0..dh {
    for x in 0..dw {
      let src_x = x as f32 * x_ratio;
      let src_y = y as f32 * y_ratio;
      let x0 = (src_x as usize).min(sw - 1);
      let y0 = (src_y as usize).min(sh - 1);
      let x1 = (x0 + 1).min(sw - 1);
      let y1 = (y0 + 1).min(sh - 1);
      let xf = src_x - x0 as f32;
      let yf = src_y - y0 as f32;

      let v00 = src[y0 * sw + x0];
      let v10 = src[y0 * sw + x1];
      let v01 = src[y1 * sw + x0];
      let v11 = src[y1 * sw + x1];

      let v0 = v00 * (1.0 - xf) + v10 * xf;
      let v1 = v01 * (1.0 - xf) + v11 * xf;
      out[y * dw + x] = v0 * (1.0 - yf) + v1 * yf;
    }
  }

  Buffer::from(bytemuck(&out))
}

// ── v1.9.0: Window/Level normalization ──────────────────────────────────

#[napi]
pub fn fast_apply_window_level(data: Float32Array, window_level: f64, window_width: f64, global_min: f64, global_max: f64) -> Buffer {
  let src = data.as_ref();
  let n = src.len();
  let mut out = vec![0u8; n];

  let lo = window_level - window_width * 0.5;
  let range = window_width;
  let data_range = global_max - global_min;
  if data_range == 0.0 || range == 0.0 {
    return Buffer::from(out);
  }

  for i in 0..n {
    let norm = (src[i] as f64 - global_min) / data_range;
    let t = ((norm - lo) / range).clamp(0.0, 1.0);
    out[i] = (t * 255.0 + 0.5) as u8;
  }

  Buffer::from(out)
}
