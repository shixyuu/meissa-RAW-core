#!/usr/bin/env python3
"""Template for exporting open-source PyTorch RAW denoise/demosaic models to Meissa ONNX format.

Supported Meissa tensor contracts (NCHW float32, canonical RGGB packing):

1. Bayer4ChJointDemosaic (DemosaicNet / RawNIND joint style):
   - Input:  [1, 4, H/2, W/2] (or [1, 5, H/2, W/2] with constant equiv_sigma map)
   - Output: [1, 3, H, W] (RGB in white-balanced space)

2. Bayer4ChDenoise (NAFNet-RAW / SIDD-RAW style):
   - Input:  [1, 4, H/2, W/2] (or [1, 5, H/2, W/2] with constant equiv_sigma map)
   - Output: [1, 4, H/2, W/2] (clean RGGB planes, fed into RCD demosaicing)

3. LinearRgbDenoise (TreeNet / RawForge linear RGB style):
   - Input:  [1, 3, H, W] (or [1, 4, H, W] with constant equiv_sigma map)
   - Output: [1, 3, H, W] (clean RGB)

Example:
    python3 scripts/export_onnx_template.py --out model.onnx --layout Bayer4ChJointDemosaic
"""

import argparse
import json
from pathlib import Path


def export_model(model, out_path: Path, layout: str, has_noise_map: bool, tile_size: int, overlap: int):
    import torch

    base_ch = 3 if layout == "LinearRgbDenoise" else 4
    in_ch = base_ch + (1 if has_noise_map else 0)
    dummy = torch.zeros(1, in_ch, tile_size, tile_size, dtype=torch.float32)

    torch.onnx.export(
        model.eval(),
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        do_constant_folding=True,
    )

    manifest = {
        "layout": layout,
        "has_noise_map": has_noise_map,
        "apply_wb": True,
        "transfer": "Linear",
        "tile_size": tile_size,
        "tile_overlap": overlap,
        "noise_scale": 1.0,
    }
    manifest_path = out_path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {out_path} and sidecar manifest {manifest_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("raw_model.onnx"))
    parser.add_argument(
        "--layout",
        choices=["Bayer4ChJointDemosaic", "Bayer4ChDenoise", "LinearRgbDenoise"],
        default="Bayer4ChJointDemosaic",
    )
    parser.add_argument("--has-noise-map", action="store_true")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=16)
    args = parser.parse_args()

    raise SystemExit(
        "Replace this placeholder with your PyTorch model (e.g. DemosaicNet / RawNIND / NAFNet) "
        f"and call export_model(model, {str(args.out)!r}, {args.layout!r}, "
        f"{args.has_noise_map}, {args.tile_size}, {args.overlap})."
    )


if __name__ == "__main__":
    main()
