"""Paper-inspired EDNet blocks.

Shape-safe PyTorch implementations that capture the intent of the paper's
ideas. They are NOT a byte-for-byte port of the upstream repo and must not be
presented as reproduced training parity.

Blocks implemented:

- ``ConvBNAct``            base Conv + BN + SiLU primitive
- ``ContextAnchorAttention`` FCA-style large-kernel gating
- ``PartialSpatialMixing`` cheap channel-partial 3x3 mixing
- ``FCABottleneck``        reduce/expand/attend residual bottleneck
- ``C2fFCA``               C2f stack using FCA bottlenecks
- ``XSmallHead``           P2-level tiny-object detection head
- ``CrossConcatFusion``    paper's Cross Concat Strategy
- ``WIoULoss``             Wise-IoU v3 monotonic focal coefficient (loss-only)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812  pytorch convention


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


class XSmallHead(nn.Module):
    """P2 detection head for very small targets.

    Paper justification: UAV imagery contains targets < 32 px. The XSmall head
    operates at stride 4 (P2) rather than stride 8 (P3) used by standard YOLO
    heads. This module is the minimal module-level scaffold; anchor-free logits
    generation is delegated to the detector wrapper during YOLO26 registration.
    """

    def __init__(self, in_channels: int, num_classes: int, reg_max: int = 16):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        mid = max(in_channels, num_classes + reg_max * 4)
        self.cls_branch = nn.Sequential(
            ConvBNAct(in_channels, mid, 3),
            ConvBNAct(mid, mid, 3),
            nn.Conv2d(mid, num_classes, 1),
        )
        self.reg_branch = nn.Sequential(
            ConvBNAct(in_channels, mid, 3),
            ConvBNAct(mid, mid, 3),
            nn.Conv2d(mid, 4 * reg_max, 1),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.cls_branch(x), self.reg_branch(x)


class CrossConcatFusion(nn.Module):
    """Cross Concat Strategy (paper section II.B).

    Standard YOLO FPN concatenates a coarse feature with the same-level skip.
    Cross Concat also injects the next-finer resolution map after downsampling,
    giving the deep branch direct access to high-resolution spatial cues. This
    improves small-object recall without touching the detection head.

    Inputs:
      deep:  [B, Cd, H, W]       from the deeper backbone stage (coarse)
      skip:  [B, Cs, H, W]       FPN lateral skip at the same level
      fine:  [B, Cf, H*2, W*2]   higher-resolution feature map (optional)
    Output:
      [B, out_channels, H, W]
    """

    def __init__(self, deep_ch: int, skip_ch: int, fine_ch: int, out_channels: int):
        super().__init__()
        self.fine_down = ConvBNAct(fine_ch, fine_ch, kernel=3, stride=2)
        self.fuse = ConvBNAct(deep_ch + skip_ch + fine_ch, out_channels, kernel=1)

    def forward(self, deep: Tensor, skip: Tensor, fine: Tensor) -> Tensor:
        fine_ds = self.fine_down(fine)
        if fine_ds.shape[-2:] != deep.shape[-2:]:
            fine_ds = F.interpolate(fine_ds, size=deep.shape[-2:], mode="nearest")
        return self.fuse(torch.cat([deep, skip, fine_ds], dim=1))


class WIoULoss(nn.Module):
    """Wise-IoU v3 loss (paper section II.C).

    ``L_wiou3 = r * L_iou`` with ``r`` a monotonic focal coefficient driven
    by the gradient gain ``beta = L_iou_detached / L_iou_mean_detached``.

    Inputs:
      pred, target: [N, 4] boxes in (x1, y1, x2, y2)
    """

    def __init__(self, alpha: float = 1.9, delta: float = 3.0, eps: float = 1e-7):
        super().__init__()
        if alpha <= 0 or delta <= 0:
            raise ValueError("alpha and delta must be positive")
        self.alpha = alpha
        self.delta = delta
        self.eps = eps

    @staticmethod
    def _iou(pred: Tensor, target: Tensor, eps: float) -> Tensor:
        x1 = torch.maximum(pred[:, 0], target[:, 0])
        y1 = torch.maximum(pred[:, 1], target[:, 1])
        x2 = torch.minimum(pred[:, 2], target[:, 2])
        y2 = torch.minimum(pred[:, 3], target[:, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
        area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (
            target[:, 3] - target[:, 1]
        ).clamp(min=0)
        union = area_p + area_t - inter + eps
        return inter / union

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape or pred.ndim != 2 or pred.shape[-1] != 4:
            raise ValueError(
                f"Expected [N,4] boxes; got pred={tuple(pred.shape)} target={tuple(target.shape)}"
            )
        iou = self._iou(pred, target, self.eps)
        loss_iou = 1.0 - iou

        # enclosing box penalty (distance term) — classic CIoU-style
        cx_p = 0.5 * (pred[:, 0] + pred[:, 2])
        cy_p = 0.5 * (pred[:, 1] + pred[:, 3])
        cx_t = 0.5 * (target[:, 0] + target[:, 2])
        cy_t = 0.5 * (target[:, 1] + target[:, 3])
        c_x1 = torch.minimum(pred[:, 0], target[:, 0])
        c_y1 = torch.minimum(pred[:, 1], target[:, 1])
        c_x2 = torch.maximum(pred[:, 2], target[:, 2])
        c_y2 = torch.maximum(pred[:, 3], target[:, 3])
        c_diag = (c_x2 - c_x1).pow(2) + (c_y2 - c_y1).pow(2) + self.eps
        d = (cx_p - cx_t).pow(2) + (cy_p - cy_t).pow(2)
        wiouv1 = torch.exp(d / c_diag) * loss_iou

        # monotonic focal coefficient (v3)
        loss_iou_det = loss_iou.detach()
        mean = loss_iou_det.mean().clamp(min=self.eps)
        beta = loss_iou_det / mean
        r = beta / (self.delta * torch.pow(torch.full_like(beta, self.alpha), beta - self.delta))
        r = r.clamp(min=0, max=10.0)

        return (r * wiouv1).mean()


def paper_block_summary() -> list[tuple[str, str]]:
    """Return (name, paper section) for every block exported by this module."""
    return [
        ("ContextAnchorAttention", "II.A — FCA attention"),
        ("PartialSpatialMixing", "II.A — partial 3x3 mix"),
        ("FCABottleneck", "II.A — FCA bottleneck"),
        ("C2fFCA", "II.A — C2f-FCA stack"),
        ("CrossConcatFusion", "II.B — Cross Concat Strategy"),
        ("XSmallHead", "II.D — P2 XSmall head"),
        ("WIoULoss", "II.C — Wise-IoU v3"),
    ]


def count_parameters(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters())


def assert_shape(x: Tensor, shape: Sequence[int]) -> None:
    if tuple(x.shape) != tuple(shape):
        raise AssertionError(f"expected shape {tuple(shape)}, got {tuple(x.shape)}")


# Export math helper for tests that want to hand-check IoU numerics.
def _iou_for_tests(pred: Tensor, target: Tensor) -> Tensor:
    return WIoULoss._iou(pred, target, 1e-7)


__all__ = [
    "ConvBNAct",
    "ContextAnchorAttention",
    "PartialSpatialMixing",
    "FCABottleneck",
    "C2fFCA",
    "XSmallHead",
    "CrossConcatFusion",
    "WIoULoss",
    "paper_block_summary",
    "count_parameters",
    "assert_shape",
]

# Keep math import used; avoids lint warning when module reloads.
_ = math.pi
