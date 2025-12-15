import os
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_image_tensor(image_path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    tensor = to_tensor(img).unsqueeze(0).to(device)
    return tensor


def save_tensor_image(tensor: torch.Tensor, out_path: str) -> None:
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    image = to_pil(tensor)
    ensure_dir(str(Path(out_path).parent))
    image.save(out_path)


def mse_metric(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.mean((x - y) ** 2).item())


def psnr_metric(mse_value: float, max_val: float = 1.0) -> float:
    if mse_value <= 1e-12:
        return 99.0
    return 10.0 * torch.log10(torch.tensor((max_val ** 2) / mse_value)).item()


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device=None, dtype=None) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    return window


def ssim_metric(
    x: torch.Tensor,
    y: torch.Tensor,
    max_val: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """
    Compute SSIM for a single image or batch.
    Expects x, y in shape (C,H,W) or (N,C,H,W) with values in [0, max_val].
    """
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if y.dim() == 3:
        y = y.unsqueeze(0)
    if x.shape != y.shape:
        raise ValueError("SSIM expects x and y with the same shape")

    channel = x.size(1)
    device = x.device
    dtype = x.dtype

    window = _gaussian_window(window_size, sigma, device=device, dtype=dtype)
    window = window.expand(channel, 1, window_size, window_size)

    padding = window_size // 2
    mu_x = F.conv2d(x, window, padding=padding, groups=channel)
    mu_y = F.conv2d(y, window, padding=padding, groups=channel)

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x = F.conv2d(x * x, window, padding=padding, groups=channel) - mu_x2
    sigma_y = F.conv2d(y * y, window, padding=padding, groups=channel) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=padding, groups=channel) - mu_xy

    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x2 + mu_y2 + C1) * (sigma_x + sigma_y + C2)
    ssim_map = numerator / (denominator + 1e-12)
    return float(ssim_map.mean().item())


