<div align="center">

# meissa-RAW-core

**100% 纯 Rust RAW 前期预处理核心库**

作为 [Meissa Photo Lab](https://github.com/shixyuu/Meissa-Photo-Lab) 的独立成像内核发布，<br/>
提供零 C/C++ 依赖的 RAW 解码、Super Pixel、RAW Denoise、Magic Lantern Dual ISO、Lensfun 光学校正与 Linear DNG 1.4 输出。

![Pure Rust](https://img.shields.io/badge/Pure-Rust-CE422B?style=flat-square&logo=rust&logoColor=white)
![Zero C/C++ Deps](https://img.shields.io/badge/C%2FC%2B%2B%20Deps-Zero-2E8B57?style=flat-square)
![Output](https://img.shields.io/badge/Output-Linear%20DNG%201.4-0165DD?style=flat-square)
![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-555555?style=flat-square)

</div>

---

## 作为依赖引入

Crate 包名保持为 `meissa-core`，通过 Git 依赖引入（推荐锁定版本 tag）：

```toml
[dependencies]
# 默认开启 onnx feature（纯 Rust tract-onnx）
meissa-core = { git = "https://github.com/shixyuu/meissa-RAW-core", tag = "v0.1.0" }

# 如需不带 ONNX 推理的轻量纯经典构建
# meissa-core = { git = "https://github.com/shixyuu/meissa-RAW-core", tag = "v0.1.0", default-features = false }
```

## 核心模块

| 模块 | 路径 | 说明 |
| :--- | :--- | :--- |
| **RAW 解码** | `src/raw.rs` | 基于 `rawler 0.8` 的多格式 Bayer CFA 解码、分相位光学黑边、白平衡、色彩矩阵与 EXIF |
| **Super Pixel** | `src/superpixel.rs` | 2×2 Bayer 合并（`Exact` / `CentroidAligned`）、绿平衡、坏点抑制与 WB 归一化色度低通 |
| **RAW Denoise** | `src/denoise/` | 泊松-高斯噪声估计、4ch GAT + 联合 NLM 经典引擎，以及可插拔纯 Rust `tract-onnx` 推理（`onnx` feature） |
| **Dual ISO** | `src/dual_iso/` | Magic Lantern Dual ISO 自动检测、IRLS 标定、缺失行插值、三区域 HDR 融合与色差平滑 |
| **去马赛克与高光** | `src/demosaic/` | RCD / Malvar 去马赛克与 Inpaint-Opposed 单通道高光重建 |
| **Lensfun 光学** | `src/lensfun/` | `quick-xml` v1/v2 数据库解析、暗角校正与单次 Lanczos-3 / Bicubic 畸变 + TCA 重采样 |
| **预览与直方图** | `src/preview.rs` | 相机到 sRGB 矩阵归一化、高光滚降预览渲染与 RGB/Luma 直方图 |
| **Linear DNG 1.4** | `src/dng/` | `U16`（可选 TPDF 抖动）/ `F32`、无压缩 / Deflate、`NoiseProfile` (`51041`)、EXIF 与预览缩略图 |

> **互斥约束**：`Super Pixel` 与 `Dual ISO` 在 `ProcessConfig::validate()` 中强制互斥；`Auto` 模式会自动将 Dual ISO 路由至 `DualIsoFullRes`，单 ISO 路由至 `SuperPixel`。

## 本地测试

```bash
# 默认完整测试（含 onnx feature）
cargo test
cargo clippy --all-targets -- -D warnings

# 纯经典构建（无 ONNX）
cargo test --no-default-features
cargo clippy --all-targets --no-default-features -- -D warnings
```

自定义 ONNX 模型导出模板见 [`scripts/export_onnx_template.py`](scripts/export_onnx_template.py)。

## 许可

本项目采用 **MIT / Apache-2.0** 双许可开源。
