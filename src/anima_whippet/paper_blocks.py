"""Paper-inspired EDNet blocks.

These are shape-safe PyTorch implementations that capture the intent of the paper's
FCA bottleneck and C2f-FCA stack without claiming exact upstream training parity.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int = 1):
        super().__init__()
        padding = kernel // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ContextAnchorAttention(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.pool = nn.AvgPool2d(kernel_size, stride=1, padding=padding, count_include_pad=False)
        self.pre = nn.Conv2d(channels, channels, 1, bias=False)
        self.horiz = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, padding),
            groups=channels,
            bias=False,
        )
        self.vert = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(padding, 0),
            groups=channels,
            bias=False,
        )
        self.post = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        attn = self.pool(x)
        attn = self.pre(attn)
        attn = self.horiz(attn)
        attn = self.vert(attn)
        attn = self.post(attn)
        return x * self.gate(attn)


class PartialSpatialMixing(nn.Module):
    def __init__(self, channels: int, divisor: int = 4):
        super().__init__()
        mixed_channels = max(1, channels // divisor)
        self.mixed_channels = mixed_channels
        self.mix = nn.Conv2d(mixed_channels, mixed_channels, 3, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] <= self.mixed_channels:
            return self.mix(x)
        lhs = x[:, : self.mixed_channels]
        rhs = x[:, self.mixed_channels :]
        return torch.cat((self.mix(lhs), rhs), dim=1)


class FCABottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expansion: float = 0.5):
        super().__init__()
        hidden = max(1, int(out_channels * expansion))
        self.spatial_mix = PartialSpatialMixing(in_channels)
        self.reduce = ConvBNAct(in_channels, hidden, 1)
        self.expand = ConvBNAct(hidden, out_channels, 1)
        self.attention = ContextAnchorAttention(out_channels)
        self.use_residual = in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        y = self.spatial_mix(x)
        y = self.reduce(y)
        y = self.expand(y)
        y = self.attention(y)
        if self.use_residual:
            y = y + x
        return y


class C2fFCA(nn.Module):
    def __init__(self, channels: int, repeats: int = 2, expansion: float = 0.5):
        super().__init__()
        hidden = max(1, int(channels * expansion))
        self.stem = ConvBNAct(channels, hidden * 2, 1)
        self.blocks = nn.ModuleList([FCABottleneck(hidden, hidden, 1.0) for _ in range(repeats)])
        self.fuse = ConvBNAct(hidden * (2 + repeats), channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        stem = self.stem(x)
        left, right = torch.chunk(stem, chunks=2, dim=1)
        features = [left, right]
        running = right
        for block in self.blocks:
            running = block(running)
            features.append(running)
        return self.fuse(torch.cat(features, dim=1))
