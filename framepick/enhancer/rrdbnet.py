"""Pure-PyTorch RRDBNet implementation and one-time official Real-ESRGAN model setup.

Loads official RealESRGAN_x2plus.pth and RealESRGAN_x4plus.pth weights without
requiring the legacy `basicsr` or `realesrgan` packages (which conflict with
Python 3.13 / modern torchvision / numpy 2.x), and exports fixed-tile ONNX graphs
for fast offline GPU (DirectML/CUDA) and CPU inference via ONNX Runtime.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REALESRGAN_MODELS_DIR = PROJECT_ROOT / "models" / "realesrgan"

# Official Tencent / Xintao Real-ESRGAN photographic pretrained weights (Apache/BSD)
OFFICIAL_REALESRGAN_MODELS: dict[str, dict[str, object]] = {
    "RealESRGAN_x2plus": {
        "scale": 2,
        "pth_name": "RealESRGAN_x2plus.pth",
        "onnx_name": "RealESRGAN_x2plus_tile256.onnx",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "min_bytes": 50_000_000,
        "description": "Official Real-ESRGAN 2x photographic model (RRDBNet 23-block, conservative detail)",
    },
    "RealESRGAN_x4plus": {
        "scale": 4,
        "pth_name": "RealESRGAN_x4plus.pth",
        "onnx_name": "RealESRGAN_x4plus_tile256.onnx",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "min_bytes": 50_000_000,
        "description": "Official Real-ESRGAN 4x photographic model (RRDBNet 23-block, supersampled detail)",
    },
}

DEFAULT_TILE_SIZE = 256
DEFAULT_TILE_OVERLAP = 16


def build_rrdbnet(scale: int = 4, num_feat: int = 64, num_block: int = 23, num_grow_ch: int = 32):
    """Build exact official Real-ESRGAN RRDBNet architecture using pure PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self, nf: int = 64, gc: int = 32) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
            self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
            self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, nf: int, gc: int = 32) -> None:
            super().__init__()
            self.rdb1 = ResidualDenseBlock(nf, gc)
            self.rdb2 = ResidualDenseBlock(nf, gc)
            self.rdb3 = ResidualDenseBlock(nf, gc)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, sc: int, nf: int, nb: int, gc: int) -> None:
            super().__init__()
            self.scale = sc
            in_nc = 3 * 4 if sc == 2 else 3
            self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
            self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.scale == 2:
                feat = F.pixel_unshuffle(x, 2)
            else:
                feat = x
            feat = self.conv_first(feat)
            body_feat = self.conv_body(self.body(feat))
            feat = feat + body_feat
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            out = self.conv_last(self.lrelu(self.conv_hr(feat)))
            return out

    return RRDBNet(scale, num_feat, num_block, num_grow_ch)


def download_weight(model_key: str, models_dir: Path = REALESRGAN_MODELS_DIR) -> Path:
    meta = OFFICIAL_REALESRGAN_MODELS[model_key]
    dest = Path(models_dir) / str(meta["pth_name"])
    min_bytes = int(meta["min_bytes"])  # type: ignore[arg-type]
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pth.part")
    url = str(meta["url"])
    print(f"Downloading {model_key} from {url}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "FramePickAI/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with open(tmp, "wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    print(
                        f"\r  {model_key}: {done/(1024*1024):.1f} / {total/(1024*1024):.1f} MB ({done*100/total:.1f}%)",
                        end="",
                        flush=True,
                    )
        print(flush=True)
    os.replace(tmp, dest)
    if dest.stat().st_size < min_bytes:
        raise RuntimeError(f"Downloaded weight {dest} is unexpectedly small ({dest.stat().st_size} bytes)")
    return dest


def export_onnx_model(
    model_key: str,
    models_dir: Path = REALESRGAN_MODELS_DIR,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> Path:
    """Convert official .pth weight into a fixed-tile ONNX model for DirectML & CPU."""
    import torch

    meta = OFFICIAL_REALESRGAN_MODELS[model_key]
    scale = int(meta["scale"])  # type: ignore[arg-type]
    onnx_path = Path(models_dir) / str(meta["onnx_name"])
    if onnx_path.is_file() and onnx_path.stat().st_size >= 50_000_000:
        return onnx_path

    pth_path = download_weight(model_key, models_dir=models_dir)
    print(f"Exporting {model_key} to ONNX (fixed tile {tile_size}x{tile_size})...", flush=True)

    state = torch.load(str(pth_path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]

    model = build_rrdbnet(scale=scale)
    model.load_state_dict(state, strict=True)
    model.eval()

    dummy = torch.zeros(1, 3, tile_size, tile_size, dtype=torch.float32)
    tmp_onnx = onnx_path.with_suffix(".onnx.part")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(tmp_onnx),
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    os.replace(tmp_onnx, onnx_path)
    print(f"[DONE] Exported {onnx_path} ({onnx_path.stat().st_size/(1024*1024):.1f} MB)", flush=True)
    return onnx_path


def setup_all_models(models_dir: Path = REALESRGAN_MODELS_DIR) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key in OFFICIAL_REALESRGAN_MODELS:
        paths[key] = export_onnx_model(key, models_dir=models_dir)
    return paths


if __name__ == "__main__":
    keys = sys.argv[1:] or list(OFFICIAL_REALESRGAN_MODELS.keys())
    for k in keys:
        export_onnx_model(k)
