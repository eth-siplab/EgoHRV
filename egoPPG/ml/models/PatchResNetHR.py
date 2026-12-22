"""Compact eye-patch tokenizer followed by the SIPLAB ResNet1D topology.

The input is a clip shaped ``[batch, channels, time, height, width]``.  Every
non-overlapping spatial patch is projected to one scalar at every time step,
so the temporal network sees patches as signal channels rather than a large
visual embedding.

The temporal backbone follows ``ResNet1D`` from commit 3a6cd8a of
https://github.com/eth-siplab/Shift-Invariant_Deep_Learning_on_Time_Series.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class SamePadConv1d(nn.Module):
    """TensorFlow-style SAME padding for arbitrary kernel and stride."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
        )

    def forward(self, x):
        input_length = x.shape[-1]
        output_length = (input_length + self.stride - 1) // self.stride
        total_padding = max(
            0,
            (output_length - 1) * self.stride + self.kernel_size - input_length,
        )
        x = F.pad(x, (total_padding // 2, total_padding - total_padding // 2))
        return self.conv(x)


class SamePadMaxPool1d(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        input_length = x.shape[-1]
        output_length = (input_length + self.stride - 1) // self.stride
        total_padding = max(
            0,
            (output_length - 1) * self.stride + self.kernel_size - input_length,
        )
        x = F.pad(x, (total_padding // 2, total_padding - total_padding // 2))
        return F.max_pool1d(x, kernel_size=self.kernel_size, stride=self.stride)


class SiplabResidualBlock1D(nn.Module):
    """Pre-activation residual block used by the referenced ResNet1D."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        groups,
        downsample,
        dropout,
        is_first_block=False,
    ):
        super().__init__()
        block_stride = stride if downsample else 1
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample = downsample
        self.is_first_block = is_first_block
        self.norm1 = nn.BatchNorm1d(in_channels)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv1 = SamePadConv1d(
            in_channels, out_channels, kernel_size, stride=block_stride, groups=groups
        )
        self.conv2 = SamePadConv1d(
            out_channels, out_channels, kernel_size, stride=1, groups=groups
        )
        self.identity_pool = SamePadMaxPool1d(block_stride, block_stride)

    def forward(self, x):
        identity = x
        out = x
        if not self.is_first_block:
            out = self.dropout(self.activation(self.norm1(out)))
        out = self.conv1(out)
        out = self.conv2(self.dropout(self.activation(self.norm2(out))))

        if self.downsample:
            identity = self.identity_pool(identity)
        if self.out_channels != self.in_channels:
            left = (self.out_channels - self.in_channels) // 2
            right = self.out_channels - self.in_channels - left
            identity = F.pad(identity.transpose(1, 2), (left, right)).transpose(1, 2)
        return out + identity


class SiplabResNet1D(nn.Module):
    """Eight-block time-series ResNet configured as in the reference repo."""

    def __init__(
        self,
        in_channels,
        base_filters=32,
        kernel_size=5,
        stride=2,
        groups=1,
        num_blocks=8,
        downsample_gap=2,
        increase_filter_gap=4,
        dropout=0.5,
    ):
        super().__init__()
        self.stem = SamePadConv1d(in_channels, base_filters, kernel_size, stride=1)
        self.stem_norm = nn.BatchNorm1d(base_filters)
        self.stem_activation = nn.ReLU()

        blocks = []
        out_channels = base_filters
        for block_index in range(num_blocks):
            first_block = block_index == 0
            downsample = block_index % downsample_gap == 1
            if first_block:
                block_in_channels = base_filters
                block_out_channels = base_filters
            else:
                block_in_channels = int(
                    base_filters * 2 ** ((block_index - 1) // increase_filter_gap)
                )
                block_out_channels = (
                    block_in_channels * 2
                    if block_index % increase_filter_gap == 0
                    else block_in_channels
                )
            blocks.append(
                SiplabResidualBlock1D(
                    block_in_channels,
                    block_out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=groups,
                    downsample=downsample,
                    dropout=dropout,
                    is_first_block=first_block,
                )
            )
            out_channels = block_out_channels

        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.BatchNorm1d(out_channels)
        self.final_activation = nn.ReLU(inplace=True)
        self.out_channels = out_channels

    def forward(self, x):
        x = self.stem_activation(self.stem_norm(self.stem(x)))
        for block in self.blocks:
            x = block(x)
        return self.final_activation(self.final_norm(x)).mean(dim=-1)


class PatchResNetHR(nn.Module):
    """Reduce each 16x16 eye patch to one value, then regress clip-level BPM.

    ``temporal_difference`` is useful with raw cached frames.  It must be false
    for the egoPPG ``Diff``/``DiffStandardized`` caches to avoid differencing
    the signal twice.
    """

    def __init__(
        self,
        image_height=48,
        image_width=128,
        in_channels=1,
        patch_size=16,
        hidden_channels=32,
        num_blocks=8,
        kernel_size=5,
        stride=2,
        groups=1,
        downsample_gap=2,
        increase_filter_gap=4,
        dropout=0.5,
        temporal_difference=False,
        min_hr=25.0,
        max_hr=200.0,
    ):
        super().__init__()
        if image_height % patch_size or image_width % patch_size:
            raise ValueError(
                f"Image size {(image_height, image_width)} must be divisible by patch_size={patch_size}"
            )
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        if not min_hr < max_hr:
            raise ValueError("min_hr must be smaller than max_hr")

        self.patch_size = patch_size
        self.temporal_difference = temporal_difference
        self.min_hr = min_hr
        self.max_hr = max_hr
        self.num_patches = (image_height // patch_size) * (image_width // patch_size)

        # One shared linear projection reduces C x 16 x 16 to one scalar.  The
        # same projection is used at all eye locations and frames.
        self.patch_projection = nn.Linear(in_channels * patch_size * patch_size, 1)
        self.backbone = SiplabResNet1D(
            in_channels=self.num_patches,
            base_filters=hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            num_blocks=num_blocks,
            downsample_gap=downsample_gap,
            increase_filter_gap=increase_filter_gap,
            dropout=dropout,
        )
        self.output = nn.Linear(self.backbone.out_channels, 1)

        # Begin near 70 BPM instead of the midpoint of the allowed range.
        initial_fraction = (70.0 - min_hr) / (max_hr - min_hr)
        initial_fraction = min(max(initial_fraction, 1e-4), 1.0 - 1e-4)
        nn.init.normal_(self.output.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.output.bias, math.log(initial_fraction / (1.0 - initial_fraction)))

    def tokenize(self, x):
        """Return the compact patch signal with shape ``[B, patches, T]``."""
        if x.ndim != 5:
            raise ValueError(f"Expected [B,C,T,H,W] input, got shape {tuple(x.shape)}")
        if self.temporal_difference:
            # Prepend zero so the clip length and label alignment are retained.
            x = torch.diff(x, dim=2, prepend=x[:, :, :1])

        batch, channels, time, height, width = x.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"Input spatial size {(height, width)} must be divisible by patch_size={self.patch_size}"
            )
        expected_patches = (height // self.patch_size) * (width // self.patch_size)
        if expected_patches != self.num_patches:
            raise ValueError(f"Model expects {self.num_patches} patches, but input produces {expected_patches}")

        # Unfold H/W while keeping time intact: B,C,T,Hp,Wp,P,P.
        patches = x.unfold(3, self.patch_size, self.patch_size).unfold(
            4, self.patch_size, self.patch_size
        )
        patches = patches.permute(0, 2, 3, 4, 1, 5, 6).contiguous()
        patches = patches.view(batch, time, self.num_patches, channels * self.patch_size ** 2)
        tokens = self.patch_projection(patches).squeeze(-1)
        return tokens.transpose(1, 2).contiguous()

    def forward(self, x):
        x = self.tokenize(x)
        x = self.backbone(x)
        normalized_hr = torch.sigmoid(self.output(x).squeeze(-1))
        return self.min_hr + (self.max_hr - self.min_hr) * normalized_hr
