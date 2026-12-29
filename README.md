<div align="center">

# meissa-RAW-core

**以光学的诚实，重塑每一粒光子。**

纯 Rust 编写、零 C/C++ 依赖的新一代 RAW 解码与预处理引擎。  
从传感器原始 Bayer 信号出发，直抵纯净、高密度、高动态范围的标准 **Linear DNG 1.4**。

![Pure Rust](https://img.shields.io/badge/Pure-Rust-CE422B?style=flat-square&logo=rust&logoColor=white)
![Zero C/C++ Deps](https://img.shields.io/badge/C%2FC%2B%2B%20Deps-Zero-2E8B57?style=flat-square)
![Output](https://img.shields.io/badge/Output-Linear%20DNG%201.4-0165DD?style=flat-square)
![License](https://img.shields.io/badge/License-MIT--NC-555555?style=flat-square)

</div>

---

## 核心哲学

传统 RAW 管线习惯用复杂的插值去“猜”缺失的色彩，再用激进的模糊去掩盖伪彩。  
**meissa-RAW-core** 选择回到物理本身：

- **尊重原始采样**：保留暗部零均值负噪声与未缩放的传感器线性响应，拒绝无谓的跨边涂抹。
- **双轨自由**：导出层坚持无损标准的 **Linear DNG 1.4**，预览层默认呈现带有胶片厚度的 **OkLab 减色法色彩密度**。
- **极致工程**：纯 Rust 并发管线（`rayon`），零外部 C/C++ 运行时，跨平台开箱即用。

---

## 引擎矩阵

| 模块 | 定位 | 核心能力 |
| :--- | :--- | :--- |
| **Solis（曜核）** | `2×2` 质心对齐合色 | 摒弃常规全分辨率猜色与高斯色度模糊，提供 `CentroidAligned`（默认）、`LumaGuided` 与 `Exact` 三种对齐模式，直出锐利纯净的半分辨率 RGB |
| **Corona（日冕）** | 隔行双曝光 HDR 融合 | 自动识别双曝光交错行，完成标定、边缘定向插值与三区融合，单次快门重建全分辨率高动态范围 |
| **SubtractiveFilmic** | OkLab 减色法显影 | 在色彩匹配与高光滚降后，以 `L' = L - 1.85·C²` 与柔和 S 曲线模拟胶片染料密度——高饱和更沉稳厚重，白点与中性灰严格锚定 |
| **RAW Denoise & RCD** | 全分辨率降噪与重建 | 内置纯 Rust VST 降噪与 `RCD` 高质量去马赛克，支持 `tract-onnx` 即插即用加载开源 ONNX 模型，以及去马赛克前高光修复 |
| **Lensfun** | 原生光学校正 | 直接解析开源镜头数据库 XML，完成暗角、畸变与横向色差（TCA）修正 |
| **Linear DNG 1.4** | 无损行业交付 | 支持 16-bit 整型与 32-bit 浮点，完整保留色彩矩阵、白平衡与 EXIF，无缝进入 Lightroom、Capture One、Darktable 与 DaVinci Resolve |

---

## 曜核 · Solis

<p align="center">
  <img src="docs/assets/solis.svg" alt="Solis 2x2 CentroidAligned architecture" width="100%" />
</p>

每一颗输出像素，都源自忠实的 `2×2` Bayer 单元：

- **`CentroidAligned`（默认）**：以 `(9, 3, 3, 1) / 16` 最小代价双线性重采样，将 R 与 B 精准平移至绿通道质心，消除相位错位彩边并降低 R/B 彩噪，**默认关闭色度低通模糊（`chroma_lowpass = 0.0`）**，杜绝跨边渗色。
- **`LumaGuided`（可选）**：在白平衡色差域执行方向梯度自适应的质心对齐，中性锐边与细密纹理上色彩边缘更加收敛。
- **`Exact`（可选）**：严格不跨格的 `[R, (G1 + G2) / 2, B]` 物理直出，零插值、零邻域耦合。

<p align="center">
  <img src="docs/assets/solis_rms_compare.png" alt="RCD 2x2 vs Solis CentroidAligned RMS comparison" width="100%" />
</p>

<p align="center">
  <sub>Nikon D7100 实拍 · 同色彩与曝光（Standard sRGB）公平对比 &nbsp;|&nbsp; 左：<b>RCD 2×2</b>（<code>RMS 12.93</code>） &nbsp;/&nbsp; 右：<b>Solis CentroidAligned</b>（<code>RMS 13.90</code>，高频锐度 <b>+7.5%</b>）</sub>
</p>

---

## 日冕 · Corona

<p align="center">
  <img src="docs/assets/corona.svg" alt="Corona dual-exposure HDR fusion diagram" width="100%" />
</p>

如日冕般同时掌控炽烈高光与幽微暗部——自动检测双曝光行相位与 EV 跨度，通过黑电平校准、边缘定向插值与平滑融合消除条带伪影，将极端大光比场景凝练为一张全分辨率 HDR Linear DNG。

---

## 极速接入

```toml
[dependencies]
meissa-core = { git = "https://github.com/shixyuu/meissa-RAW-core", tag = "v0.1.0" }
```

```rust
use std::path::Path;
use meissa_core::{ProcessConfig, Processor};

let report = Processor::new().process_file(
    Path::new("input.NEF"),
    Path::new("output.dng"),
    &ProcessConfig::default(),
)?;
println!("{:?} -> {} ({}x{})", report.effective_mode, report.output_path.display(), report.output_width, report.output_height);
```

---

<div align="center">

配套桌面端与命令行工具请见 **[Meissa Photo Lab](https://github.com/shixyuu/Meissa-Photo-Lab)**  
基于 **[MITNC-1.1](LICENSE)**（MIT + No Capture License）发布

</div>
