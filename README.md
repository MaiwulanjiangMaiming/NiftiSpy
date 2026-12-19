<div align="center">

<img src="Icon.png" width="180" alt="NiftiSpy Logo">

# NiftiSpy

**High-performance NIfTI viewer for VS Code**

[![VS Code Marketplace](https://img.shields.io/badge/VS%20Code%20Marketplace-NiftiSpy-007ACC?logo=visualstudiocode)](https://marketplace.visualstudio.com/items?itemName=MaiwulanjiangMaiming.niftispy)
[![Open VSX Version](https://img.shields.io/open-vsx/v/maiwulanjiangmaiming/niftispy?color=2C2255&label=Open%20VSX)](https://open-vsx.org/extension/maiwulanjiangmaiming/niftispy)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-NiftiSpy-181717?logo=github)](https://github.com/MaiwulanjiangMaiming/NiftiSpy)

</div>

Open NIfTI, NumPy, NRRD, MetaImage, MRC, DICOM and FreeSurfer volumes directly inside VS Code. The extension is optimized for both local files and VS Code Remote / SSH workflows, with fast preview-first loading, worker-based decoding, slice-on-demand fetches, a client-side slice cache with predictive prefetch, and optional native acceleration.

## Highlights

- Fast initial preview for large volumes
- 4D time navigation across slices, readouts, projection and comparison
- Calibrated measurements on the active image, slice and frame
- Axial, coronal, sagittal, and 3D MIP views (grab-to-rotate virtual trackball)
- Intensity-based image registration (To MNI / Align to reference) with resolution-preserving overlay & side-by-side compare
- Remote-friendly loading through a local proxy
- Remote slice transport v2: native int8/int16 planes plus gzip on the tunnel, client LRU cache, and direction-aware prefetch with stale-request cancellation
- Gzipped binary preview frames for faster first images on slow links
- Debounced full-volume loading to avoid slowdowns during rapid switching
- Canvas-first rendering for broad compatibility, with WebGL fast paths
- HTTP/1.1 local proxy with concurrent range-request slice fetching
- IndexedDB disk cache for remote file slices
- Progressive LOD loading for .nii.gz files
- GZIP random-access index for on-demand slice extraction
- Zarr v2 metadata inspector (read-only; volume rendering not wired yet)
- Optional Rust native acceleration (mmap, fast decompress)
- Window/level, zoom, pan, crosshair, orientation labels, and compare mode

## Supported Files

NiftiSpy opens source files read-only. Choose the header for paired files and the individual array for Zarr.

| Format | File to open | Supported data |
| --- | --- | --- |
| NIfTI-1 / NIfTI-2 | `.nii`, `.nii.gz`, `.hdr` | Scalar volumes through 4D, including paired headers with a sibling `.img` or `.IMG`. |
| Analyze 7.5 | `.hdr` | Paired scalar images. Keep the matching `.img` or `.IMG` beside the header. |
| NumPy | `.npy`, `.npz` | Nonempty 1D–4D numeric or Boolean arrays. NPY v1–v3 and stored or deflated NPZ members. |
| NRRD | `.nrrd`, `.nhdr` | Scalar 1D–4D, time last. Raw, gzip or ASCII, with attached data or one external file. |
| ITK MetaImage | `.mha`, `.mhd` | Scalar 2D–4D. Raw or zlib-compressed binary, or uncompressed ASCII, with attached data or one external file. |
| MRC / MRC2014 | `.mrc`, `.mrcs` | Orthogonal cells, modes 0, 1, 2 and 6. Stacks open along Z. |
| FreeSurfer | `.mgh`, `.mgz` | Big-endian scalar volumes, including multiple frames and gzip compression. |
| DICOM | `.dcm`, `.dicom`, `.ima` | One uncompressed monochrome file, single frame or a classic multi-frame stack. |
| Zarr v2 | `.zarray` inside an array directory | Metadata only. |

NIfTI, Analyze, NRRD and MetaImage support signed and unsigned 8-, 16- and 32-bit integers and 32- and 64-bit floating-point values. For vector images or interleaved channels, export each component as a separate scalar volume.

### NumPy arrays and archives

NiftiSpy maps the fastest-varying axis to X. A C-order array with shape `(2, 3, 4, 5)` has two frames, three slices, four rows and five columns. The equivalent Fortran-order shape is `(5, 4, 3, 2)`. NumPy files supply no patient orientation or physical spacing.

- Supported dtypes include Boolean, signed and unsigned 8-, 16-, 32- and 64-bit integers, and float16, float32 and float64. Complex, structured and object arrays are unsupported.
- 64-bit integers must fall within ±(2⁵³ − 1). The reader keeps them in float64. Preview and slice paths that use float32 can round large labels or high-precision values.
- For `scan.npz`, NiftiSpy prefers a supported `scan.npy` member. Otherwise it picks the first supported 2D–4D array in archive order, falling back to a 1D array. Export a specific member as `.npy` to choose it explicitly. ZIP64 archives are unsupported.

### Detached files and spatial metadata

Open the header and keep its data file at the path specified relative to that header. For a `.raw` file, **Open With… → NiftiSpy (raw + header)** looks for a sibling `.nhdr`, `.mhd`, `.nrrd` or `.mha` that references it. A standalone raw payload lacks the dimensions and datatype required to open it.

NRRD uses direction vectors for spacing and a declared RAS or LPS space for anatomical orientation. MetaImage uses the ITK transform and origin. FreeSurfer uses the RAS geometry when its validity flag is set. MRC uses the cell sampling grid, axis mapping and origin, retaining distances in ångströms.

Compressed, byte-swapped or converted data may require a temporary file on the extension host for on-demand slicing. Setting `niftispy.remoteCacheBudgetMB` to `0` disables reuse of converted files on subsequent opens. Per-open temporary files may still be needed.

### DICOM

The reader supports implicit or explicit VR little endian and explicit VR big endian. It decodes signed and unsigned 8-, 16- and 32-bit containers with right-aligned stored bits, plus float and double pixel data. It applies top-level rescale slope and intercept, reads pixel and slice spacing, and converts patient orientation and position from LPS to RAS when available.

Classic multi-frame files open as a Z stack with common geometry. MONOCHROME1 display inversion is not applied automatically. For a series directory, compressed transfer syntax, color image or enhanced DICOM with shared or per-frame functional groups, convert to a scalar NIfTI volume first.

### Zarr metadata preview

Expand the array directory in Explorer and open its `.zarray` file, including for arrays nested inside a `.zarr` group. If it opens as text, choose **Reopen Editor With… → NiftiSpy (Zarr metadata)**.

The inspector reports every axis, chunk shape, grid, dtype, storage order and compressor. The logical chunk count includes partial edge chunks and may exceed the number of files stored on disk. To view voxels, export the array to `.npy` or `.nii.gz`.

## Install

### Marketplace

Search for **NiftiSpy** in the VS Code Extensions view.

### Open VSX

Install from [Open VSX](https://open-vsx.org/extension/maiwulanjiangmaiming/niftispy).

### From Source

```bash
git clone https://github.com/MaiwulanjiangMaiming/NiftiSpy.git
cd NiftiSpy
npm ci
npm run build
```

Press `F5` in VS Code to launch the Extension Development Host.

## Optional Native Acceleration

The extension works without any native module. If you want the optional Rust fast path for hotspot parsing / extraction:

```bash
npm run build:native
```

This builds the Rust crate and copies the resulting binding to `native/index.node`.

The packaged extension picks a native binary by architecture and OS. Eligible gzip files can use a parallel decompressor. Setting `niftispy.nativeAcceleration` to `off` prevents new native host calls. Both `auto` and `force` respect format eligibility and size thresholds. If no binding loads, `force` shows a warning once and decoding continues in JavaScript.

The optional webview WASM windowing kernel runs independently of the host module. The status bar adds WASM only after a webview initializes it. The checked-in inline module is enough for regular builds. Regeneration with `npm run build:wasm` requires Rust, the `wasm32-unknown-unknown` target and wasm-pack.

## Usage

1. Open a `.nii`, `.nii.gz`, `.hdr`, or `.npy` file.
2. The custom viewer opens automatically.
3. Scroll to change slices.
4. Use `Ctrl + Scroll` to zoom.
5. Drag to pan when zoomed in.
6. Click to set the crosshair.
7. Use `+ Add Image` for overlay or side-by-side comparison.

For 4D data, use **Time T** to change the displayed frame. In comparison mode the reference drives time, with the other image capped at its last frame. Click two points in measurement mode for a length or drag a rectangle for an area. Measurements stay on the image, frame and plane where they were made. NIfTI spatial dimensions with a declared unit are converted to millimetres. Uncalibrated NumPy grids use voxels, MRC uses Å and unknown spatial units are labelled `unit`.

In **Compare**, select exactly two images. The first click shows a world-coordinate overlay, the second shows the images side by side and the third returns to one image. Alignment is held in the viewer for its reference image. Verify orientation and landmarks before relying on a transform. The extension does not rewrite the source voxel data.

### Controls

| Action | Input |
| --- | --- |
| Scroll slices | Mouse wheel |
| Zoom | `Ctrl + Scroll` |
| Pan | Drag |
| Set crosshair | Click |
| Maximize a view | `A / C / S / M` buttons |
| Auto contrast | `Auto` |
| Reset view | `Reset` |
| Export PNG | Camera button. Exports the maximized slice or initialized MIP, otherwise axial. |

## Loading Pipeline

NiftiSpy uses a preview-first pipeline so large images become viewable quickly before the full volume is ready:

1. The extension host opens the custom editor and sends viewer config to the webview.
2. Local and remote files are normalized through `LocalFileProxy` for preview extraction, slice endpoints, and caching.
3. The webview shows an initial preview using direct binary slice payloads or HTTP preview fallback.
4. Full-volume loading runs in workers and is debounced during rapid image switching.
5. Slice requests, cached volumes, and cleanup logic reduce repeated decode and transfer cost.

Remote-SSH single-file NIfTI (`.nii` and `.nii.gz`) uses the host connection for previews, exact planes and optional full-volume data. The viewer can start before a forwarded HTTP port is available.

- **Scrolling.** For gzip files with `enableLOD`, the host samples a navigation volume of up to 3 MiB from timepoint zero. A plane marked **Preview** interpolates between sampled planes. Numeric readouts and export wait for exact data. After roughly 75 ms without input, the viewer requests the selected plane at full resolution. Cached exact planes take precedence. Other timepoints and missing grids use on-demand reads.
- **Loading.** Adaptive mode may download up to 192 MiB of remote gzip in the background when the header fits the memory limit. The expanded limit is 512 MiB or 64 MiB per GiB of browser-reported memory, whichever is smaller. A known slow link keeps files above 2 MiB on demand. Set `fullVolumePolicy` to `manual` to control full downloads.
- **Caching.** The host prepares seekable gzip data in a private cache. The first open after upgrading may rebuild old entries. Large decoded volumes above 64 MiB skip the browser's persistent whole-volume cache. Run `npm run bench:planes` to benchmark contiguous coronal and sagittal reads locally.
- **Native planes instead of expanded Float32.** The host asks the proxy for the native int8/int16 plane and gzips it for the tunnel (2–4× fewer bytes than Float32 before compression; the proxy only keeps the compressed body when it is smaller). The webview inflates and expands it with `decodeRawSlice`. Float32 sources still fall back to gzipped Float32.
- **Client-side LRU cache.** Recently displayed planes are kept in the webview, so scrolling back and the full-resolution upgrade after a scroll burst hit memory instead of another SSH round trip. The cache is bounded by decoded bytes and entries, is cleared when the image/transport changes, and is seeded with the planes the initial preview already downloaded.
- **Direction-aware predictive prefetch.** After the visible plane resolves, the viewer plans a nearest-first window ahead of the wheel using the measured link budget (roughly 150 ms of bandwidth, capped at 4 planes). A reversal or a jump cancels prefetches that are no longer ahead. The host aborts the corresponding loopback request, and the proxy's response-close hook stops the extraction.
- **Explicit cancellation.** Every relay request carries an id; superseded wheel ticks send `sliceCancel`, so a fast scroll no longer leaves the remote host decompressing planes nobody will render.
- **Compressed first preview.** The initial preview is encoded once into the same binary frame format `/preview-bin` uses, gzipped at level 1, and decoded on the webview's stream thread pool. The frame is sent only when compression actually saves at least 8%; small frames stay raw.

Local measurements of the production proxy/relay pipeline feed a link model. On a synthetic 512×512×96 int16 volume, one center axial plane uses 1024 KiB as Float32, 512 KiB as native int16 and about 216 KiB as native int16 + gzip. At 60 ms RTT and 20 Mbps, the benchmark estimates about 479 ms and 148 ms per plane for Float32 and compressed int16 respectively. The uncompressed binary preview frame is about 1,409 KiB including its header. Gzip reduces it to about 392 KiB on this fixture. Run `npm run bench:slice -- 512 96 60 20` to reproduce the numbers for another link.

The **Load full volume** button explicitly requests all frames. With `niftispy.fullVolumePolicy` set to `manual`, remote previews stay in slice mode until that button or a tool such as MIP, Compare or registration requests the entire image. Local files and direct extension-host reads can still use the normal loading path. Some virtual file systems require the host to read the whole source. Reopen files after changing the policy.

If port forwarding is unavailable, the host can still relay the preview and slices. Each image has its own transfer and cancellation state. A missing block or a truncated file produces an error. Closing the image releases its host resources.

The first preview skips uniform background planes, then advances to the center plane and complete orthogonal views. Verified center previews and coarse volumes are persisted for repeat opens. Background previews stop changing the view after the user scrolls.

- `niftispy.remoteCacheBudgetMB`: remote disk budget, default **4096 MiB**; older entries are evicted by access time. Set **0** to disable reusable host disk caches for subsequent loads. The host can still keep an index in RAM and create private temporary files for conversions. This setting leaves pre-existing cache files, the memory cache and the webview’s IndexedDB storage intact.
- `niftispy.remoteCacheDirectory`: optional directory on the extension host. The default is a managed directory under the host's temporary directory. Original images are never modified; read-only or space-limited hosts retain the index fallback.

Run `npm run bench:host -- 256 512` to profile a synthetic 256 MiB volume through the production host implementation. Reports include useful first preview, complete orthogonal preview, warm reopen, slice bytes, compression and server timings. These local measurements exclude actual SSH latency and bandwidth.

Run `npm run bench:slice -- 512 96 60 20` to profile the remote slice transport on a synthetic 512×512×96 int16 volume with a 60 ms RTT / 20 Mbps link model. It reports native, Float32, and gzip wire sizes, host-side relay time, the gzipped preview frame size, and projected per-slice latency with and without two-plane prefetch.


## Architecture

```text
VS Code Extension Host
  ├── extension.ts
  ├── NiiEditorProvider.ts      (slice relay + request cancellation)
  ├── VolumeCache.ts
  ├── proxy/hostRelay.ts        (keep-alive relay, raw/gzip envelopes)
  ├── proxy/previewTransport.ts (compressed preview frames)
  └── LocalFileProxy.ts
        ├── /header
        ├── /preview
        ├── /preview-bin
        ├── /slice
        └── /file

Webview
  ├── viewer.ts                 (slice state, cache, prefetch, rendering)
  ├── viewer/hostSlices.ts      (LRU + prefetch planner + wire decoder)
  ├── worker.ts
  └── nii-parser.ts

Optional Native Path
  ├── native/src/lib.rs
  └── src/nativeBridge.ts
```

## Configuration

The extension contributes these settings:

| Setting | Default | Description |
| --- | --- | --- |
| `niftispy.proxyPort` | `0` | HTTP proxy port, `0` means auto-assign |
| `niftispy.volumeCacheBudgetMB` | `1024` | Host memory budget for fully decoded volumes (MiB); reload to apply |
| `niftispy.defaultColormap` | `gray` | Initial colormap |
| `niftispy.enableLOD` | `true` | Enables preview / LOD flow for gzip volumes |
| `niftispy.previewMode` | `binary` | Preview transport format |
| `niftispy.renderBackend` | `auto` | `auto` and `canvas` use Canvas. Select `webgl` for GPU slices. |
| `niftispy.fullVolumePolicy` | `adaptive` | When full-volume loading is triggered |
| `niftispy.nativeAcceleration` | `auto` | Optional host module policy |
| `niftispy.showPerfReport` | `false` | Initial debug mode. The workspace remembers later status bar toggles. |
| `niftispy.remoteCacheBudgetMB` | `4096` | Host gzip cache budget in MiB. See cache behaviour above. |

## Development

### Build

```bash
npm run build
```

### Watch

```bash
npm run watch
```

### Tests

```bash
npx tsc --noEmit
npm run lint
npm run format:check
npm test
```

For independent reader comparisons against NumPy, NiBabel, pydicom and SimpleITK, see [the offline format checks](scripts/qa/README.md).

### Benchmarks

```bash
npm run bench:load
npm run bench:multi
npm run bench:remote
npm run bench:slice -- 512 96 60 20
```

### Package

Install the VS Code packaging CLI (`@vscode/vsce`) on PATH. The local packaging check used version 3.9.1.

```bash
npm run package
```

## Repo Hygiene

- `native/target/` and `native/index.node` are ignored to keep the repository clean
- `.vscodeignore` excludes development-only assets from the VSIX package
- Native acceleration is optional, so source builds remain usable without Rust

## Version

- Project version `3.3.0`

For release notes, see [CHANGELOG.md](CHANGELOG.md).

## Acknowledgments

This project was built upon and inspired by the following open-source projects. We are deeply grateful for their excellent work:

- **[ITK-SNAP](http://www.itksnap.org/)** — An open-source software application for segmenting structures in 3D medical images. Our orientation handling, coordinate mapping (`voxelToWorld` / `worldToVoxel`), and anatomical direction label logic are based on ITK-SNAP's `ImageCoordinateGeometry` and `GenericSliceModel` implementations. Licensed under GPL.

- **[niivue](https://github.com/niivue/niivue)** — A lightweight web-based NIfTI viewer. Our NIfTI parsing approach and webview rendering architecture were inspired by niivue's design. Licensed under BSD-2-Clause.

---

## License

[MIT](LICENSE) © Maiwulanjiang Maiming
