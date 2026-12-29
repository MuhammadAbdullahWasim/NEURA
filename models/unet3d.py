"""
unet3d.py: baseline 3D U-Net implemented from scratch in PyTorch.

Architecture:
    Encoder:    4 blocks, channels 32 -> 64 -> 128 -> 256
                Each block = Conv3D(3x3x3)+BN+ReLU x2, then MaxPool3D(2)
    Bottleneck: Conv3D block at 512 channels
    Decoder:    4 upsampling blocks with skip connections (ConvTranspose3D)
    Output:     Conv3D(1x1x1) -> 4 channels (raw logits, one per remapped label)

Input patch:  (B, 4, 64, 64, 64)  -- 4 modalities, 64^3 patch
Output:       (B, 4, 64, 64, 64)  -- raw logits passed to combined_loss

VRAM usage at batch=1 with base_channels=32: ~350-500 MB (fits in 4 GB RTX 2050)
Parameter count: 22,580,964 (base_channels=32)
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ── Building blocks ────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """
    Two consecutive Conv3D + BatchNorm3D + ReLU layers.

    This is the fundamental building block of both the encoder and decoder.
    Bias is disabled in Conv3D because BatchNorm provides the bias term.

    Parameters:
        in_channels  : number of input feature channels.
        out_channels : number of output feature channels.

    Example:
        block = ConvBlock(4, 32)
        out   = block(torch.zeros(1, 4, 64, 64, 64))
        # out.shape == (1, 32, 64, 64, 64)
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """
    Upsample + concatenate skip connection + ConvBlock.

    ConvTranspose3D doubles spatial resolution; the skip feature map from the
    corresponding encoder level is concatenated along the channel axis before
    being passed to a ConvBlock.

    Parameters:
        in_channels  : channels coming from the layer below (before transpose conv).
        skip_channels: channels from the skip connection.
        out_channels : output channels after the ConvBlock.

    Example:
        up = UpBlock(512, 256, 256)
        out = up(bottleneck_out, enc4_out)
        # out.shape == (1, 256, 8, 8, 8) when inputs are at 4^3 and 8^3
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.up   = nn.ConvTranspose3d(in_channels, in_channels // 2,
                                        kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ── Main model ─────────────────────────────────────────────────────────────────

class UNet3D(nn.Module):
    """
    Baseline 3D U-Net with encoder-decoder architecture and skip connections.

    Parameters:
        in_channels   : number of input modality channels (4 for BraTS).
        num_classes   : number of output classes (4 after remapping: BG/NCR/ED/ET).
        base_channels : number of channels in the first encoder block.
                        Doubled at each level: base -> 2x -> 4x -> 8x -> 16x (bottleneck).

    Example:
        model = UNet3D(in_channels=4, num_classes=4, base_channels=32)
        pred  = model(torch.zeros(1, 4, 64, 64, 64))
        # pred.shape == (1, 4, 64, 64, 64) -- raw logits
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        b = base_channels

        # ── Encoder ──────────────────────────────────────────────────────────
        self.enc1 = ConvBlock(in_channels, b)         # (B, b,   H,   W,   D)
        self.enc2 = ConvBlock(b,          b * 2)      # (B, 2b,  H/2, W/2, D/2)
        self.enc3 = ConvBlock(b * 2,      b * 4)      # (B, 4b,  H/4, W/4, D/4)
        self.enc4 = ConvBlock(b * 4,      b * 8)      # (B, 8b,  H/8, W/8, D/8)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.bottleneck = ConvBlock(b * 8, b * 16)    # (B, 16b, H/16, W/16, D/16)

        # ── Decoder ──────────────────────────────────────────────────────────
        # UpBlock(in_from_below, skip_channels, out_channels)
        self.dec4 = UpBlock(b * 16, b * 8,  b * 8)   # -> (B, 8b,  H/8, ...)
        self.dec3 = UpBlock(b * 8,  b * 4,  b * 4)   # -> (B, 4b,  H/4, ...)
        self.dec2 = UpBlock(b * 4,  b * 2,  b * 2)   # -> (B, 2b,  H/2, ...)
        self.dec1 = UpBlock(b * 2,  b,      b)        # -> (B, b,   H,   ...)

        # ── Output head ───────────────────────────────────────────────────────
        self.out_conv = nn.Conv3d(b, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming Normal initialisation for Conv3D layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
            x : (B, in_channels, H, W, D) input patch tensor.

        Returns:
            (B, num_classes, H, W, D) raw logits.
            Apply torch.softmax(out, dim=1) for probabilities.
            Apply torch.argmax(out, dim=1) for predicted label map.
        """
        # Encoder: feature maps retained for skip connections
        e1 = self.enc1(x)                  # (B, b,   64, 64, 64)
        e2 = self.enc2(self.pool(e1))      # (B, 2b,  32, 32, 32)
        e3 = self.enc3(self.pool(e2))      # (B, 4b,  16, 16, 16)
        e4 = self.enc4(self.pool(e3))      # (B, 8b,   8,  8,  8)

        # Bottleneck
        b  = self.bottleneck(self.pool(e4))  # (B, 16b,  4,  4,  4)

        # Decoder with skip connections
        d4 = self.dec4(b,  e4)            # (B, 8b,   8,  8,  8)
        d3 = self.dec3(d4, e3)            # (B, 4b,  16, 16, 16)
        d2 = self.dec2(d3, e2)            # (B, 2b,  32, 32, 32)
        d1 = self.dec1(d2, e1)            # (B, b,   64, 64, 64)

        return self.out_conv(d1)           # (B, num_classes, 64, 64, 64)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
