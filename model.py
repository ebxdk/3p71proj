import torch
import torch.nn as nn
import torch.nn.functional as F


class Autoencoder(nn.Module):
    def __init__(self, base_channels: int = 16, compression_factor: int = 10):
        super().__init__()
        if compression_factor < 1:
            raise ValueError("compression_factor must be >= 1")
        self.compression_factor = compression_factor
        self.enc1 = nn.Conv2d(3, base_channels, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)
        self.enc3 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        # Project bottleneck to 3 channels (compressed representation)
        self.bottleneck_proj = nn.Conv2d(base_channels * 4, 3, kernel_size=1)

        # Expand compressed 3-channel back to feature maps for decoding
        self.bottleneck_expand = nn.Conv2d(3, base_channels * 4, kernel_size=3, padding=1)
        self.dec1 = nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1)
        self.dec2 = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        self.dec3 = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

        self.act = nn.ReLU(inplace=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        z = self.act(self.enc1(x))
        z = self.act(self.enc2(z))
        z = self.act(self.enc3(z))

        target_h = max(1, h // self.compression_factor)
        target_w = max(1, w // self.compression_factor)
        # On some MPS builds, adaptive pooling requires divisibility. Use interpolate instead.
        z = F.interpolate(z, size=(target_h, target_w), mode="bilinear", align_corners=False)
        compressed = torch.sigmoid(self.bottleneck_proj(z))
        return compressed

    def decode(self, compressed: torch.Tensor, output_size: torch.Size) -> torch.Tensor:
        x = self.act(self.bottleneck_expand(compressed))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.dec1(x))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.dec2(x))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.dec3(x))
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        x = torch.sigmoid(self.out_conv(x))
        return x

    def forward(self, x: torch.Tensor):
        orig_size = x.shape[-2:]
        compressed = self.encode(x)
        recon = self.decode(compressed, orig_size)
        return recon, compressed
