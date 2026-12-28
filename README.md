<div align="center">

# meissa-RAW-core

**纯净、高速的纯 Rust RAW 解码与预处理引擎**

零 C/C++ 依赖，把相机原始传感器数据变成更干净、动态范围更高的标准 **Linear DNG 1.4**。

![Pure Rust](https://img.shields.io/badge/Pure-Rust-CE422B?style=flat-square&logo=rust&logoColor=white)
![Zero C/C++ Deps](https://img.shields.io/badge/C%2FC%2B%2B%20Deps-Zero-2E8B57?style=flat-square)
![Output](https://img.shields.io/badge/Output-Linear%20DNG%201.4-0165DD?style=flat-square)
![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-555555?style=flat-square)

</div>

---

## 这个解码器能做什么？

- **多格式 RAW 解码** — 直接读取 CR2、CR3、DNG、NEF、ARW、ORF、RW2、PEF 等 Bayer RAW 文件，完整保留白平衡、色彩矩阵与 EXIF。
- **超级像素（Super Pixel）** — 把 2×2 原始像素直接合成为纯净线性 RGB，从源头避免伪彩与摩尔纹。
- **魔灯双 ISO（Dual ISO）** — 自动识别 Magic Lantern 双曝光行并融合为一张高动态范围全分辨率 Linear DNG。
- **RAW 域降噪与高光重建** — 内置零依赖经典降噪引擎，也支持即插即用加载开源 ONNX 模型，并在去马赛克前修复单通道高光溢出。
- **Lensfun 光学校正** — 原生解析开源镜头数据库，自动完成暗角、畸变与横向色差（TCA）修正。
- **标准 Linear DNG 1.4 输出** — 支持 16-bit 整型与 32-bit 浮点，可直接导入 Lightroom、Capture One、Darktable 或 DaVinci Resolve。

---

## 超级像素（Super Pixel）

<p align="center">
  <img src="docs/assets/superpixel.svg" alt="Bayer Super Pixel diagram" width="100%" />
</p>

适合追求**极致纯净色彩、无摩尔纹、低噪点**的静态风光、产品翻拍或高感素材——牺牲一半边长分辨率，换取没有任何“猜色”痕迹的真实 RGB。

<p align="center">
  <img src="docs/assets/superpixel_rms_compare.png" alt="RCD 2x2 vs Super Pixel CentroidAligned RMS comparison" width="100%" />
</p>

*(同色彩与曝光下实拍对比：左 `RCD 2×2` 标准 sRGB `RMS 12.93` ｜ 右 `Super Pixel CentroidAligned` 标准 sRGB `RMS 13.90`，高频锐度约 `+7.5%`；预览默认叠加 OkLab 减色法 S 曲线，导出 Linear DNG 仍保持无损标准。)*

---

## 双 ISO（Dual ISO）

<p align="center">
  <img src="docs/assets/dual_iso.svg" alt="Magic Lantern Dual ISO diagram" width="100%" />
</p>

适合大光比逆光、日出日落等极端场景——单次快门同时保住天空高光与纯净暗部。  
*(注：`Super Pixel` 与 `Dual ISO` 在物理路径上互斥，避免隔行双曝光被直接降采样。)*

---

## 一行接入

```toml
[dependencies]
meissa-core = { git = "https://github.com/shixyuu/meissa-RAW-core", tag = "v0.1.0" }
```

配套桌面端与命令行工具请见 **[Meissa Photo Lab](https://github.com/shixyuu/Meissa-Photo-Lab)**。  
采用 **MIT / Apache-2.0** 双许可开源。
