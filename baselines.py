"""
Compute bilinear and bicubic baselines and metrics versus original.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils import ensure_dir, ssim_metric


def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))


def psnr_np(mse_value: float, max_val: float = 255.0) -> float:
    if mse_value <= 1e-12:
        return 99.0
    return 10.0 * np.log10((max_val ** 2) / mse_value)


def resize(image: Image.Image, size, resample) -> Image.Image:
    return image.resize(size, resample=resample)


def run(args):
    ensure_dir(args.output_dir)
    image = Image.open(args.image_path).convert("RGB")
    orig = np.array(image)

    target_small = (args.target_width, args.target_height)
    target_full = image.size

    bilinear_small = resize(image, target_small, Image.BILINEAR)
    bicubic_small = resize(image, target_small, Image.BICUBIC)

    bilinear_up = resize(bilinear_small, target_full, Image.BILINEAR)
    bicubic_up = resize(bicubic_small, target_full, Image.BICUBIC)

    # Save compressed (200x120) and reconstructed images for clarity
    bilinear_small.save(Path(args.output_dir) / "bilinear_compressed.png")
    bicubic_small.save(Path(args.output_dir) / "bicubic_compressed.png")
    bilinear_up.save(Path(args.output_dir) / "bilinear_recon.png")
    bicubic_up.save(Path(args.output_dir) / "bicubic_recon.png")

    # Report metrics on the same [0,1] scale as the model pipeline.
    orig01 = orig.astype(np.float32) / 255.0
    bilinear01 = np.array(bilinear_up).astype(np.float32) / 255.0
    bicubic01 = np.array(bicubic_up).astype(np.float32) / 255.0

    mse_bilinear = mse_np(orig01, bilinear01)
    mse_bicubic = mse_np(orig01, bicubic01)
    psnr_bilinear = psnr_np(mse_bilinear, max_val=1.0)
    psnr_bicubic = psnr_np(mse_bicubic, max_val=1.0)

    # SSIM (convert to torch tensors in [0,1])
    orig_t = torch.from_numpy(orig01).permute(2, 0, 1).unsqueeze(0)
    bilinear_up_t = torch.from_numpy(bilinear01).permute(2, 0, 1).unsqueeze(0)
    bicubic_up_t = torch.from_numpy(bicubic01).permute(2, 0, 1).unsqueeze(0)
    ssim_bilinear = ssim_metric(bilinear_up_t, orig_t, max_val=1.0)
    ssim_bicubic = ssim_metric(bicubic_up_t, orig_t, max_val=1.0)

    print(f"Bilinear MSE: {mse_bilinear:.6f}, PSNR: {psnr_bilinear:.2f} dB, SSIM: {ssim_bilinear:.4f}")
    print(f"Bicubic  MSE: {mse_bicubic:.6f}, PSNR: {psnr_bicubic:.2f} dB, SSIM: {ssim_bicubic:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Bilinear/Bicubic baselines and metrics.")
    parser.add_argument("--image_path", type=str, default="original.png", help="Original full-size RGB image")
    parser.add_argument("--target_width", type=int, default=200, help="Compressed width (default 200)")
    parser.add_argument("--target_height", type=int, default=120, help="Compressed height (default 120)")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Folder to save baseline outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
