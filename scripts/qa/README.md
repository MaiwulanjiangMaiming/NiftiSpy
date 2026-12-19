# Cross-check volume formats

From the repository root, install the project dependencies with `npm ci`. In a Python 3.10+ environment run

```sh
python3 -m pip install numpy nibabel 'pydicom>=3' SimpleITK
python3 scripts/qa/check_formats.py
```

The Python script creates small synthetic images and reference planes under a fresh temporary directory. Node uses the project's esbuild to run the TypeScript readers. Both fixtures and the temporary materialization cache are removed on exit. The check runs offline after dependencies are installed. It never opens VS Code, reads user images or contacts a remote host.

Each of the memory and disk paths checks 96 NumPy files (3D/4D, C/Fortran layouts, eight numeric encodings, NPY and stored/deflated NPZ), including every slice on all three axes at every timepoint. Another 13 files exercise DICOM, MGH/MGZ, MetaImage, NRRD/NHDR, MRC and multi-array NPZ. The script also checks explicit errors for three unsupported layouts and exact source values for integer labels. Mismatches exit with a nonzero status. GPU output and network transport are outside this check.
