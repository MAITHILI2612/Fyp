# models/aff.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class AFF(nn.Module):
    """
    Adaptive Feature Fusion for one scale.
    Input: RGB feature, NIR feature (same shape)
    Output: fused feature
    """

    def __init__(self, channels):
        super().__init__()

        # Local attention (spatially sensitive)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )

        # Global attention (context-aware)
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, rgb, nir):
        # Concatenate modalities
        x = torch.cat([rgb, nir], dim=1)

        # Attention weights
        local = self.local_att(x)
        global_ = self.global_att(x)
        attn = self.sigmoid(local + global_)

        # Adaptive fusion
        fused = attn * rgb + (1 - attn) * nir
        return fused
