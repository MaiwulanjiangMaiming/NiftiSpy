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

<p align="center"><a href="https://github.com/MaiwulanjiangMaiming/NiftiSpy/blob/main/README.md">English</a></p>

**在 VS Code 里直接查看本地或 Remote-SSH 服务器上的 NIfTI 和 NumPy 影像。** 点击一个体素，就能在三个切面定位它，切换时间帧观察变化，还能把处理结果叠到原图上。查看、测量和配准都不会改动源文件。

![NiftiSpy 在轴位、冠状位和矢状位上叠加 T1 模板与灰质概率图，右下角为可旋转的 3D 投影](images/niftispy-overlay.png)

## 打开第一份影像

1. 在扩展商店搜索 **NiftiSpy** 并安装。如果用 Remote-SSH，连接后在远程窗口把扩展安装到对应的 SSH 主机。
2. 在资源管理器里打开 `.nii.gz`、`.nii`、`.npy` 或 `.npz`。如果文件被其他编辑器接管，右键选择 **打开方式… → NiftiSpy**。
3. 把鼠标移到任一切面上，滚轮切片。单击感兴趣的位置，在 **Pointer Info** 查看坐标和数值。查看 4D 数据时，拖动 **Time T** 就能追踪同一位置在不同时间帧的变化。

| 想做什么 | 怎么操作 |
| --- | --- |
| 缩放、平移 | 按住 Ctrl 或 ⌘ 滚动缩放，放大后拖动平移。 |
| 单独看一个视图 | 点击面板里的 **A / C / S / M**，再点一次恢复四视图。 |
| 调整对比度 | 点击 **Auto Contrast**，再用 **W** 调窗宽、**L** 调窗位。 |
| 旋转 3D 投影 | 在 **3D MIP** 面板内拖动，改变最大强度投影的观察角度。 |
| 测长度或面积 | 点击直尺，依次点两个位置测距离，拖出矩形测面积。 |
| 导出 PNG | 先最大化想导出的视图，再点击相机。 |
| 恢复视图 | 点击 **Reset** 或按 Alt + R。 |

## 把处理结果和原图放在一起看

先打开参考图，点 **+ Add Image** 加入第二份影像。在侧栏勾选两张图，点击 **Compare** 进入叠加模式。用 **Opacity** 调透明度，用 **Color** 改变叠加层的配色。

再点一次同一个按钮就能左右对照，第三次点击回到单图。下图左边是 T1 模板，右边是同一层的灰质概率图。

![同一轴位切片上的 T1 模板和灰质概率图，十字线标出对应位置](images/niftispy-compare.png)

两张图对不齐时，可以在叠加模式点 **Align…** 做配准。要把当前影像配准到模板，选 **To MNI** 或 **Custom Template…**。配准结果保存在查看器中，使用前请核对方向和解剖标志。

## 在 Remote-SSH 上查看大文件

首张预览出现后就能开始浏览。NiftiSpy 会缓存最近看过的切片，并按滚动方向提前读取附近的切片和时间帧。

- 画面带有 **Preview** 标记时，显示的是采样预览。等原分辨率切片到达后再读数、测量或导出。
- 点击 **Load full volume** 加载全部时间帧。导出完整 3D 投影前也需要这一步。
- 网络较慢时，在设置里把 `niftispy.fullVolumePolicy` 改为 `manual`，自己决定何时下载整卷。

## 不同格式该打开哪个文件

| 数据格式 | 打开的文件 |
| --- | --- |
| NIfTI-1/2、Analyze | `.nii`、`.nii.gz`，或者与 `.img` 配对的 `.hdr` |
| NumPy | `.npy`、`.npz`。打开 `scan.npz` 时优先选可读取的同名 `scan.npy`，其次选三维体数据。 |
| NRRD、MetaImage | `.nrrd`、`.nhdr`、`.mha`、`.mhd`。外部数据文件需放在头文件指定的路径。 |
| FreeSurfer、MRC | `.mgh`、`.mgz`、`.mrc`、`.mrcs` |
| DICOM | 单个未压缩的灰度 `.dcm`、`.dicom` 或 `.ima` 文件。多文件序列请先转为 NIfTI。 |
| Zarr v2 | 打开 `.zarray` 查看元数据。暂不显示体素。 |

[格式限制和设置](guide.md) · [远程性能实测](performance-3.4.md) · [更新记录](../CHANGELOG.md) · [反馈问题](https://github.com/MaiwulanjiangMaiming/NiftiSpy/issues)

## 我的其他 VS Code 扩展

| 扩展 | 什么时候用 | 安装 |
| --- | --- | --- |
| [MatrixSpy](https://github.com/MaiwulanjiangMaiming/MatrixSpy) | 查看 MATLAB `.mat` 变量，把实数体数据导出为 `.npy` 后用 NiftiSpy 打开。 | [VS Code](https://marketplace.visualstudio.com/items?itemName=MaiwulanjiangMaiming.matrixspy) · [Open VSX](https://open-vsx.org/extension/maiwulanjiangmaiming/matrixspy) |
| [Project Manager X Pro](https://github.com/MaiwulanjiangMaiming/Project-Manager-X) | 给工作区打标签、快速切换项目，跟踪任务和里程碑。 | [VS Code](https://marketplace.visualstudio.com/items?itemName=MaiwulanjiangMaiming.project-manager-x) · [Open VSX](https://open-vsx.org/extension/maiwulanjiangmaiming/project-manager-x) |

## 许可

本项目的原创内容采用 [MIT + NO CLAUDE（MITNC-1.0）](https://github.com/the-shop/mitnc/blob/v1.0/LICENSE)。本许可不向 Anthropic、其关联公司及第 2 条所列的其他排除方授予权利。独立用户仍可为自己的用途选择工具。

[此前已授权的版本](https://github.com/MaiwulanjiangMaiming/NiftiSpy/blob/f3ad8d152249458957abdd700103cf6bdcb83be6/LICENSE)继续适用原许可，第三方组件保留各自的许可。

[许可全文](../LICENSE) · [致谢](guide.md#acknowledgments)

截图使用 [Nilearn 提供的 ICBM 152 2009a T1 模板和灰质概率图](https://github.com/nilearn/nilearn/tree/main/nilearn/datasets/data)。Copyright © 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
