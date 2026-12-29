# Cross-check volume formats

From the repository root, install the project dependencies with `npm ci`. In a Python 3.10+ environment run

```sh
python3 -m pip install numpy nibabel 'pydicom>=3' SimpleITK
python3 scripts/qa/check_formats.py
```

The Python script creates small synthetic images and reference planes under a fresh temporary directory. Node uses the project's esbuild to run the TypeScript readers. Both fixtures and the temporary materialization cache are removed on exit. The check runs offline after dependencies are installed. It never opens VS Code, reads user images or contacts a remote host.

Each of the memory and disk paths checks 96 NumPy files (3D/4D, C/Fortran layouts, eight numeric encodings, NPY and stored/deflated NPZ), including every slice on all three axes at every timepoint. Another 13 files exercise DICOM, MGH/MGZ, MetaImage, NRRD/NHDR, MRC and multi-array NPZ. The script also checks explicit errors for three unsupported layouts and exact source values for integer labels. Mismatches exit with a nonzero status. GPU output and network transport are outside this check.

## Optional native module

Run `npm run build:native` followed by `npm run test:native` from the repository root with Rust and CMake installed. For a staged module use `node scripts/qa/check-native.js <path-to-node-file>`. The script creates and removes a temporary fixture directory. It checks 32 synthetic headers and 384 planes against the TypeScript parser and sampler, including NIfTI-1/2, both byte orders and eight scalar types. It also checks mmap reads, batch reads, the last UInt16, truncated files, inconsistent widths and both asynchronous gzip implementations.

Use `npm run build:native -- --stage` to build the platform-specific file used by the VSIX. This replaces the matching tracked binary. With the matching Rust target installed on macOS, `CARGO_BUILD_TARGET=x86_64-apple-darwin` selects Intel and `CARGO_BUILD_TARGET=aarch64-apple-darwin` selects Apple silicon. Use a Node runtime of the same architecture to load a staged module.

Run `cargo test --locked --manifest-path native-wasm/Cargo.toml --features window-only` to exercise the shared Rust reader and the painter without an extension host. Run `npm run build:wasm` to refresh embedded outputs after changing Rust sources and `npm test` to check the packed pixel kernel against JavaScript.

Use `node scripts/verify-parallel.js` to compare both native gzip decoders with Node zlib, or `node scripts/bench-rusty-rapidgzip.js` to time them after verification. Both commands use a temporary 256 × 256 × 128 UInt16 image by default. Pass a local `.nii.gz` path as the first argument to read that file instead. The staged host binding takes priority over `native/index.node`. The benchmark alternates run order and reports median time and throughput for six warm filesystem reads per method. Throughput uses decompressed bytes. Results do not include SSH or rendering.
