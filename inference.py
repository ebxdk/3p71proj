"""
Run trained autoencoder on the full image to get compressed and reconstructed outputs.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from model import Autoencoder
from utils import ensure_dir, load_image_tensor, save_tensor_image, mse_metric, psnr_metric, ssim_metric


def infer_by_patches(model, img, patch=128, overlap=0):
    """
    Patch-wise inference to match patch-trained distribution.
    img: (1,3,H,W) in [0,1]
    Returns: recon (1,3,H,W)
    """
    assert img.dim() == 4 and img.size(0) == 1
    _, C, H, W = img.shape
    stride = patch - overlap
    if stride <= 0:
        raise ValueError("overlap must be < patch_size")

    pad_h = (stride - (H - patch) % stride) % stride if H > patch else max(0, patch - H)
    pad_w = (stride - (W - patch) % stride) % stride if W > patch else max(0, patch - W)
    img_pad = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")
    _, _, Hp, Wp = img_pad.shape

    out = torch.zeros((1, C, Hp, Wp), device=img.device)
    weight = torch.zeros((1, 1, Hp, Wp), device=img.device)

    model.eval()
    with torch.no_grad():
        for y in range(0, Hp - patch + 1, stride):
            for x in range(0, Wp - patch + 1, stride):
                tile = img_pad[:, :, y : y + patch, x : x + patch]
                recon_tile, _ = model(tile)  # model forward returns (recon, compressed)
                out[:, :, y : y + patch, x : x + patch] += recon_tile
                weight[:, :, y : y + patch, x : x + patch] += 1.0

    out = out / weight.clamp_min(1.0)
    out = out[:, :, :H, :W]  # crop back to original size
    return out


def run_inference(args):
    device = torch.device(args.device)
    model = Autoencoder(base_channels=args.base_channels, compression_factor=args.compression_factor).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    img_tensor = load_image_tensor(args.image_path, device)
    ensure_dir(args.output_dir)
    compressed_path = Path(args.output_dir) / "compressed.png"
    recon_path = Path(args.output_dir) / "reconstructed.png"
    recon_patch_path = Path(args.output_dir) / "reconstructed_patch.png"
    metrics_path = Path(args.output_dir) / "metrics.json"

    with torch.no_grad():
        compressed = model.encode(img_tensor)  # (1,3,120,200) in [0,1]

    compressed_rgb = compressed[0].clamp(0.0, 1.0)
    save_tensor_image(compressed_rgb, str(compressed_path))

    # Decode from the saved compressed PNG to match the required pipeline.
    # This forces the reconstruction to depend only on the 200x120 RGB compressed image.
    compressed_disk = load_image_tensor(str(compressed_path), device)
    with torch.no_grad():
        recon_from_png = model.decode(compressed_disk, img_tensor.shape[-2:])
    recon_img = recon_from_png[0].clamp(0.0, 1.0)

    if args.patch_inference:
        # Optional extra: patch-wise reconstruction (does NOT change the official pipeline result).
        recon_full = infer_by_patches(model, img_tensor, patch=args.patch_size, overlap=args.overlap)
        recon_patch = recon_full[0].clamp(0.0, 1.0)
        save_tensor_image(recon_patch, str(recon_patch_path))

    save_tensor_image(recon_img, str(recon_path))

    # Metrics against the original
    mse_val = mse_metric(recon_img.cpu(), img_tensor[0].cpu())
    psnr_val = psnr_metric(mse_val, max_val=1.0)
    ssim_val = ssim_metric(recon_img.cpu(), img_tensor[0].cpu(), max_val=1.0)

    metrics = {
        "compressed_shape_hw": list(compressed_rgb.shape[-2:]),
        "compression_factor": args.compression_factor,
        "mse": mse_val,
        "psnr": psnr_val,
        "ssim": ssim_val,
        "patch_inference": args.patch_inference,
        "patch_size": args.patch_size if args.patch_inference else None,
        "overlap": args.overlap if args.patch_inference else None,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Compressed saved to {compressed_path} with shape {compressed_rgb.shape[-2:]} (H,W)")
    print(f"Reconstructed saved to {recon_path} with shape {recon_img.shape[-2:]} (H,W)")
    if args.patch_inference:
        print(f"Patch reconstruction saved to {recon_patch_path}")
    print(f"MSE: {mse_val:.6f}, PSNR: {psnr_val:.2f} dB, SSIM: {ssim_val:.4f}")
    print(f"Metrics written to {metrics_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Inference for autoencoder image compression.")
    parser.add_argument("--image_path", type=str, default="original.png", help="Full-size RGB image path")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt", help="Path to trained weights")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Folder to save images")
    parser.add_argument("--base_channels", type=int, default=16)
    parser.add_argument(
        "--compression_factor",
        type=int,
        default=10,
        help="Downscale factor for bottleneck (default 10 => 2000x1200 -> 200x120).",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--patch_size", type=int, default=128, help="Patch size for patch-wise inference")
    parser.add_argument("--overlap", type=int, default=0, help="Overlap (pixels) between patches for blending")
    parser.add_argument(
        "--patch_inference",
        action="store_true",
        help="Optional extra: also run patch-wise reconstruction (official metrics still use PNG-decoded pipeline).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
