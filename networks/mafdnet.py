import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradientReverse.apply(x, lambd)


class ImageNetUnnormalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x * self.std.to(dtype=x.dtype) + self.mean.to(dtype=x.dtype)).clamp(0.0, 1.0)


class FixedArtifactExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.unnormalize = ImageNetUnnormalize()
        kernels = torch.tensor(
            [
                [[0, 0, 0, 0, 0], [0, 0, -1, 0, 0], [0, -1, 4, -1, 0], [0, 0, -1, 0, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, -1, -1, -1, 0], [0, -1, 8, -1, 0], [0, -1, -1, -1, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, -2, 4, -2, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, -1, -2, -1, 0], [0, 0, 0, 0, 0], [0, 1, 2, 1, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, -1, 0, 1, 0], [0, -2, 0, 2, 0], [0, -1, 0, 1, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, 0, 1, 2, 0], [0, -1, 0, 1, 0], [0, -2, -1, 0, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0], [0, -2, -1, 0, 0], [0, -1, 0, 1, 0], [0, 0, 1, 2, 0], [0, 0, 0, 0, 0]],
            ],
            dtype=torch.float32,
        ).unsqueeze(1)
        kernels = kernels / kernels.abs().sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        self.register_buffer("srm_kernels", kernels)

        laplace = torch.tensor(
            [
                [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
                [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
                [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
            ],
            dtype=torch.float32,
        ).unsqueeze(1)
        laplace = laplace / laplace.abs().sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        self.register_buffer("laplace_kernels", laplace)

    @property
    def out_channels(self):
        return 39

    def forward(self, x):
        clean = self.unnormalize(x)
        srm = F.conv2d(clean, self.srm_kernels.repeat(3, 1, 1, 1).to(dtype=x.dtype), padding=2, groups=3)
        gray = clean.mean(dim=1, keepdim=True)
        laplace = F.conv2d(gray, self.laplace_kernels.to(dtype=x.dtype), padding=1)
        local_mean = F.avg_pool2d(clean, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        local_residual = clean - local_mean
        half = F.interpolate(clean, scale_factor=0.5, mode="bilinear", align_corners=False, recompute_scale_factor=True)
        resampled = clean - F.interpolate(half, size=clean.shape[-2:], mode="bilinear", align_corners=False)
        chroma = torch.cat(
            [clean[:, 0:1] - clean[:, 1:2], clean[:, 1:2] - clean[:, 2:3], clean[:, 0:1] - clean[:, 2:3]],
            dim=1,
        )
        return torch.cat(
            [
                x,
                torch.tanh(3.0 * srm),
                torch.tanh(3.0 * laplace),
                torch.tanh(4.0 * local_residual),
                torch.tanh(4.0 * resampled),
                chroma,
            ],
            dim=1,
        )


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, activation=True):
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class LiteChannelAttention(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        weight = self.pool(x).squeeze(-1).transpose(1, 2)
        weight = torch.sigmoid(self.conv(weight)).transpose(1, 2).unsqueeze(-1)
        return x * weight


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNAct(in_channels, out_channels, kernel_size=3, stride=stride),
            ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1, activation=False),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )
        self.attn = LiteChannelAttention(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.dropout(self.attn(self.body(x))) + self.skip(x))


def make_stage(in_channels, out_channels, blocks, stride, dropout):
    layers = [ResidualBlock(in_channels, out_channels, stride=stride, dropout=dropout)]
    for _ in range(1, blocks):
        layers.append(ResidualBlock(out_channels, out_channels, stride=1, dropout=dropout))
    return nn.Sequential(*layers)


class SpectrumBranch(nn.Module):
    def __init__(self, bins=16, max_size=128, out_dim=128, dropout=0.2, direction_bins=4):
        super().__init__()
        self.bins = bins
        self.direction_bins = direction_bins
        self.max_size = max_size
        self.project = nn.Sequential(
            nn.LayerNorm(3 * (bins + direction_bins) * 2),
            nn.Linear(3 * (bins + direction_bins) * 2, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def _masks(self, h, w, device, dtype):
        fy = torch.fft.fftfreq(h, device=device, dtype=dtype).view(h, 1)
        fx = torch.fft.fftfreq(w, device=device, dtype=dtype).view(1, w)
        radius = torch.sqrt(fx * fx + fy * fy)
        radius = radius / radius.max().clamp_min(1e-6)
        edges = torch.linspace(0.0, 1.0, self.bins + 1, device=device, dtype=dtype)
        masks = []
        for index in range(self.bins):
            masks.append((radius >= edges[index]) & (radius < edges[index + 1]))
        masks[-1] = (radius >= edges[-2]) & (radius <= edges[-1])
        masks = torch.stack(masks, dim=0).float()
        radial_masks = masks / masks.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)

        angle = torch.remainder(torch.atan2(fy.expand(h, w), fx.expand(h, w)), math.pi)
        centers = torch.linspace(0.0, math.pi, self.direction_bins + 1, device=device, dtype=dtype)[:-1]
        direction_masks = []
        high_freq = (radius >= 0.15).float()
        for center in centers:
            distance = torch.remainder(angle - center + math.pi / 2.0, math.pi) - math.pi / 2.0
            mask = torch.cos(distance).clamp_min(0.0).pow(2.0) * high_freq
            direction_masks.append(mask)
        direction_masks = torch.stack(direction_masks, dim=0)
        direction_masks = direction_masks / direction_masks.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        return radial_masks, direction_masks

    def forward(self, clean):
        if max(clean.shape[-2:]) > self.max_size:
            scale = self.max_size / max(clean.shape[-2:])
            clean = F.interpolate(clean, scale_factor=scale, mode="bilinear", align_corners=False, recompute_scale_factor=True)
        spectrum = torch.fft.fft2(clean.float(), norm="ortho")
        magnitude = torch.log1p(spectrum.abs())
        phase = torch.angle(spectrum)
        phase_x = torch.sin(phase - torch.roll(phase, shifts=1, dims=-1)).abs()
        phase_y = torch.sin(phase - torch.roll(phase, shifts=1, dims=-2)).abs()
        phase_diff = 0.5 * (phase_x + phase_y)
        radial_masks, direction_masks = self._masks(clean.shape[-2], clean.shape[-1], clean.device, magnitude.dtype)
        mag_bins = torch.einsum("bchw,nhw->bcn", magnitude, radial_masks)
        phase_bins = torch.einsum("bchw,nhw->bcn", phase_diff, radial_masks)
        mag_dirs = torch.einsum("bchw,nhw->bcn", magnitude, direction_masks)
        phase_dirs = torch.einsum("bchw,nhw->bcn", phase_diff, direction_masks)
        stats = torch.cat([mag_bins, phase_bins, mag_dirs, phase_dirs], dim=2).flatten(1)
        stats = (stats - stats.mean(dim=1, keepdim=True)) / stats.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return self.project(stats)


class MAFDNet(nn.Module):
    def __init__(
        self,
        num_classes=1,
        width=32,
        dropout=0.2,
        spectrum_bins=16,
        fft_size=128,
        num_generator_classes=0,
        generator_adv_lambda=1.0,
    ):
        super().__init__()
        self.num_generator_classes = num_generator_classes
        self.generator_adv_lambda = generator_adv_lambda

        self.artifacts = FixedArtifactExtractor()
        self.stem = nn.Sequential(
            ConvBNAct(self.artifacts.out_channels, width, kernel_size=3, stride=1),
            ConvBNAct(width, width, kernel_size=3, stride=2),
        )
        self.stage1 = make_stage(width, width, blocks=2, stride=1, dropout=dropout * 0.25)
        self.stage2 = make_stage(width, width * 2, blocks=2, stride=2, dropout=dropout * 0.25)
        self.stage3 = make_stage(width * 2, width * 4, blocks=2, stride=2, dropout=dropout * 0.25)
        self.stage4 = make_stage(width * 4, width * 8, blocks=2, stride=2, dropout=dropout * 0.25)

        self.spectrum = SpectrumBranch(
            bins=spectrum_bins,
            max_size=fft_size,
            out_dim=width * 4,
            dropout=dropout,
        )
        descriptor_dim = (width + width * 2 + width * 4 + width * 8) * 2 + width * 4
        hidden_dim = width * 8
        self.classifier = nn.Sequential(
            nn.LayerNorm(descriptor_dim),
            nn.Linear(descriptor_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.generator_classifier = (
            nn.Linear(descriptor_dim, num_generator_classes) if num_generator_classes > 0 else None
        )
        self.generator_adversary = (
            nn.Linear(descriptor_dim, num_generator_classes) if num_generator_classes > 0 else None
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _pool(self, x):
        flat = x.flatten(2)
        mean = flat.mean(dim=2)
        std = flat.std(dim=2, unbiased=False)
        return torch.cat([mean, std], dim=1)

    def _descriptor(self, x):
        with torch.no_grad():
            evidence = self.artifacts(x)
            clean = self.artifacts.unnormalize(x)

        x = self.stem(evidence)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        spatial = torch.cat([self._pool(f1), self._pool(f2), self._pool(f3), self._pool(f4)], dim=1)
        spectral = self.spectrum(clean)
        return torch.cat([spatial, spectral], dim=1)

    def forward(self, x, return_aux=False):
        descriptor = self._descriptor(x)
        binary_logits = self.classifier(descriptor)
        if return_aux:
            generator_logits = self.generator_classifier(descriptor) if self.generator_classifier is not None else None
            generator_adv_logits = None
            if self.generator_adversary is not None:
                generator_adv_logits = self.generator_adversary(grad_reverse(descriptor, self.generator_adv_lambda))
            return binary_logits, generator_logits, generator_adv_logits
        return binary_logits


def mafdnet(**kwargs):
    return MAFDNet(**kwargs)


__all__ = ["MAFDNet", "mafdnet"]
