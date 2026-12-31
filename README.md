<h1 align="center">
  <img src="https://raw.githubusercontent.com/MaiwulanjiangMaiming/NiftiSpy/main/Icon.png" alt="NiftiSpy Logo" width="104" />
  <br />
  NiftiSpy
</h1>

<p align="center">
  <a href="https://marketplace.visualstudio.com/items?itemName=MaiwulanjiangMaiming.niftispy"><img src="https://img.shields.io/badge/VS%20Code-Marketplace-007ACC" alt="VS Code Marketplace" height="20" /></a>
  <a href="https://open-vsx.org/extension/maiwulanjiangmaiming/niftispy"><img src="https://img.shields.io/open-vsx/v/maiwulanjiangmaiming/niftispy?label=Open%20VSX&amp;color=5B4397" alt="Open VSX version" height="20" /></a>
  <a href="https://github.com/MaiwulanjiangMaiming/NiftiSpy"><img src="https://img.shields.io/badge/GitHub-NiftiSpy-181717?logo=github" alt="GitHub repository" height="20" /></a>
  <a href="https://github.com/MaiwulanjiangMaiming/NiftiSpy/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License: MITNC-1.0" height="20" /></a>
</p>

<p align="center"><a href="https://github.com/MaiwulanjiangMaiming/NiftiSpy/blob/main/docs/README.zh-CN.md">中文指南</a></p>

**Open NIfTI and NumPy volumes in VS Code, locally or over Remote-SSH.** Scroll through three linked views, follow a voxel across 4D frames, and overlay a result on the original scan. Your source files stay read-only.

![NiftiSpy showing a gray matter map over a T1 template in the axial, coronal and sagittal views, with a rotatable 3D projection](docs/images/niftispy-overlay.png)

## Open your first scan

1. Install **NiftiSpy** from Extensions. In a Remote-SSH window, choose **Install in SSH** for the connected host.
2. Open a `.nii.gz`, `.nii`, `.npy` or `.npz` file in Explorer. If another editor opens, right-click the file and choose **Open With… → NiftiSpy**.
3. Scroll over a slice. Click a point to find it in the other two views and read its value in **Pointer Info**. For a 4D scan, move **Time T** to inspect the same location in another frame.

| To do this | Use |
| --- | --- |
| Zoom and pan | Hold Ctrl or ⌘ while scrolling, then drag to pan. |
| Enlarge a view | Click **A**, **C**, **S** or **M** in the panel. Click again to restore the grid. |
| Adjust contrast | Try **Auto Contrast**, then fine-tune window width **W** and level **L**. |
| Rotate the 3D view | Drag inside **3D MIP** (maximum intensity projection). |
| Measure distance or area | Select the ruler. Click two points for length or drag a rectangle for area. |
| Save a PNG | Maximize the view you want, then click the camera. |
| Reset the views | Click **Reset** or press Alt + R. |

## Compare a result with its reference

Open the reference, choose **+ Add Image**, then check exactly two images in the sidebar. Click **Compare** to overlay them. Adjust **Opacity** and **Color** to see where they differ.

Click the same button again for a side-by-side view. A third click returns to one image.

![The same axial position in the MNI T1 template and its gray matter probability map, with linked crosshairs](docs/images/niftispy-compare.png)

If the images need registration, use **Align…** in the overlay controls. **To MNI** and **Custom Template…** register the active image to a template. Check the result against landmarks. Alignment stays in the viewer.

## Work over Remote-SSH

Start browsing while the volume loads. NiftiSpy caches recent slices and prefetches nearby slices and timepoints as you move.

- **Preview** marks a sampled image. Wait for full resolution before reading values, measuring or exporting.
- **Load full volume** brings all frames into memory and enables full 3D export.
- On a slow connection, set `niftispy.fullVolumePolicy` to `manual` to choose when the full download starts.

## Which file should I open?

| Data | Open in Explorer |
| --- | --- |
| NIfTI-1/2 or Analyze | `.nii`, `.nii.gz` or the `.hdr` beside its `.img` |
| NumPy | `.npy` or `.npz`. For `scan.npz`, the viewer looks for a supported `scan.npy` first, then a volume. |
| NRRD or MetaImage | `.nrrd`, `.nhdr`, `.mha` or `.mhd`. Keep external data at the path specified by the header. |
| FreeSurfer or MRC | `.mgh`, `.mgz`, `.mrc` or `.mrcs` |
| DICOM | One uncompressed monochrome `.dcm`, `.dicom` or `.ima` file. Convert a series to NIfTI first. |
| Zarr v2 | `.zarray` for metadata only |

[Format details and settings](docs/guide.md) · [Remote benchmarks](docs/performance-3.4.md) · [Release notes](CHANGELOG.md) · [Report an issue](https://github.com/MaiwulanjiangMaiming/NiftiSpy/issues)

## More extensions by Maiwulanjiang Maiming

| Extension | When to use it | Install |
| --- | --- | --- |
| [MatrixSpy](https://github.com/MaiwulanjiangMaiming/MatrixSpy) | Inspect MATLAB `.mat` files and export real-valued volumes as `.npy` to open in NiftiSpy. | [VS Code](https://marketplace.visualstudio.com/items?itemName=MaiwulanjiangMaiming.matrixspy) · [Open VSX](https://open-vsx.org/extension/maiwulanjiangmaiming/matrixspy) |
| [Project Manager X Pro](https://github.com/MaiwulanjiangMaiming/Project-Manager-X) | Group workspaces by tag, switch projects and track tasks and milestones. | [VS Code](https://marketplace.visualstudio.com/items?itemName=MaiwulanjiangMaiming.project-manager-x) · [Open VSX](https://open-vsx.org/extension/maiwulanjiangmaiming/project-manager-x) |

## License

Original work in this project is available under [MIT + NO CLAUDE (MITNC-1.0)](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE). This license grants no rights to Anthropic, its affiliates or other excluded parties defined in Section 2. Independent users may choose their own tools for their own purposes.

[Earlier releases](https://github.com/MaiwulanjiangMaiming/NiftiSpy/blob/f3ad8d152249458957abdd700103cf6bdcb83be6/LICENSE) retain their original terms. Third-party components keep their own licenses.

[Full license](LICENSE) · [Acknowledgments](docs/guide.md#acknowledgments)

Screenshots use the [ICBM 152 2009a T1 template and gray matter map from Nilearn](https://github.com/nilearn/nilearn/tree/main/nilearn/datasets/data). Copyright © 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
