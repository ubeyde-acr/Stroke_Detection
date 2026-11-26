"""
MedrixNet & MedrixNet-AL: Attention-Guided 2D CNN Architectures for Acute Stroke Detection
on Non-Contrast Brain CT Images (Teknofest 2025 AI in Health Competition — Team Medrix).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MedrixNet(nn.Module):
    """
    Baseline 7-block 2D Convolutional Neural Network (MedrixNet) for binary classification
    of acute stroke (ischemic / hemorrhagic vs. normal) on 256x256 non-contrast Brain CT slices.

    Architecture:
        - 7 Convolutional stages: Conv2d(3x3, padding=1) -> MaxPool2d(2x2) -> BatchNorm2d -> ReLU
          Channel progression: 3 -> 16 -> 32 -> 64 -> 128 -> 256 -> 512 -> 1024
          Spatial resolution progression: 256x256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2x2
        - 4 Fully Connected layers: 4096 -> 512 -> 128 -> 32 -> 1 (logit output)
    """

    def __init__(self, printtoggle: bool = False):
        super().__init__()
        self.print = printtoggle

        # Feature Extraction Stages (256x256 -> 2x2)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bnorm2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bnorm3 = nn.BatchNorm2d(64)

        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bnorm4 = nn.BatchNorm2d(128)

        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bnorm5 = nn.BatchNorm2d(256)

        self.conv6 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bnorm6 = nn.BatchNorm2d(512)

        self.conv7 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.bnorm7 = nn.BatchNorm2d(1024)

        # Classification Head (1024 * 2 * 2 = 4096)
        self.fc1 = nn.Linear(1024 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 32)
        self.fc4 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.print:
            print(f"Input shape: {x.shape}")

        x = F.relu(self.bnorm1(F.max_pool2d(self.conv1(x), 2)))
        if self.print:
            print(f"After conv1: {x.shape}")

        x = F.relu(self.bnorm2(F.max_pool2d(self.conv2(x), 2)))
        if self.print:
            print(f"After conv2: {x.shape}")

        x = F.relu(self.bnorm3(F.max_pool2d(self.conv3(x), 2)))
        if self.print:
            print(f"After conv3: {x.shape}")

        x = F.relu(self.bnorm4(F.max_pool2d(self.conv4(x), 2)))
        if self.print:
            print(f"After conv4: {x.shape}")

        x = F.relu(self.bnorm5(F.max_pool2d(self.conv5(x), 2)))
        if self.print:
            print(f"After conv5: {x.shape}")

        x = F.relu(self.bnorm6(F.max_pool2d(self.conv6(x), 2)))
        if self.print:
            print(f"After conv6: {x.shape}")

        x = F.relu(self.bnorm7(F.max_pool2d(self.conv7(x), 2)))
        if self.print:
            print(f"After conv7: {x.shape}")

        # Flatten feature maps (batch_size, 4096)
        x = x.view(x.size(0), -1)
        if self.print:
            print(f"After flatten: {x.shape}")

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)

        if self.print:
            print(f"Output shape: {x.shape}")

        return x


class ChannelAttention(nn.Module):
    """Channel Attention Module (CAM) utilizing shared MLP over global avg & max pooling."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        reduced_channels = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=True),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module (SAM) aggregating channel-wise avg & max projections."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (CBAM = Channel Attention + Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor):
        channel_att = self.channel_attention(x)
        x = x * channel_att

        spatial_att = self.spatial_attention(x)
        x = x * spatial_att

        return x, spatial_att


class MedrixNetAL(nn.Module):
    """
    MedrixNet-AL (Attention Layer): Enhanced 7-block CNN integrating CBAM modules
    at the 3rd (64-ch, 32x32), 5th (256-ch, 8x8), and 7th (1024-ch, 2x2) convolutional stages.
    """

    def __init__(self, printtoggle: bool = False):
        super().__init__()
        self.print = printtoggle

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bnorm2 = nn.BatchNorm2d(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bnorm3 = nn.BatchNorm2d(64)
        self.cbam3 = CBAM(64)

        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bnorm4 = nn.BatchNorm2d(128)

        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bnorm5 = nn.BatchNorm2d(256)
        self.cbam5 = CBAM(256)

        self.conv6 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bnorm6 = nn.BatchNorm2d(512)

        self.conv7 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.bnorm7 = nn.BatchNorm2d(1024)
        self.cbam7 = CBAM(1024)

        self.fc1 = nn.Linear(1024 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 32)
        self.fc4 = nn.Linear(32, 1)

        self.attention_maps = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.print:
            print(f"Input shape: {x.shape}")

        x = F.relu(self.bnorm1(F.max_pool2d(self.conv1(x), 2)))
        if self.print:
            print(f"After conv1: {x.shape}")

        x = F.relu(self.bnorm2(F.max_pool2d(self.conv2(x), 2)))
        if self.print:
            print(f"After conv2: {x.shape}")

        x = F.relu(self.bnorm3(F.max_pool2d(self.conv3(x), 2)))
        x, att_map3 = self.cbam3(x)
        self.attention_maps["cbam3"] = att_map3
        if self.print:
            print(f"After conv3 + attention: {x.shape}")

        x = F.relu(self.bnorm4(F.max_pool2d(self.conv4(x), 2)))
        if self.print:
            print(f"After conv4: {x.shape}")

        x = F.relu(self.bnorm5(F.max_pool2d(self.conv5(x), 2)))
        x, att_map5 = self.cbam5(x)
        self.attention_maps["cbam5"] = att_map5
        if self.print:
            print(f"After conv5 + attention: {x.shape}")

        x = F.relu(self.bnorm6(F.max_pool2d(self.conv6(x), 2)))
        if self.print:
            print(f"After conv6: {x.shape}")

        x = F.relu(self.bnorm7(F.max_pool2d(self.conv7(x), 2)))
        x, att_map7 = self.cbam7(x)
        self.attention_maps["cbam7"] = att_map7
        if self.print:
            print(f"After conv7 + attention: {x.shape}")

        x = x.view(x.size(0), -1)
        if self.print:
            print(f"After flatten: {x.shape}")

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)

        if self.print:
            print(f"Output shape: {x.shape}")

        return x

    def get_attention_maps(self) -> dict:
        """Returns dictionary of spatial attention maps from CBAM layers 3, 5, and 7."""
        return self.attention_maps
