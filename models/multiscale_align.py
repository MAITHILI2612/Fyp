# models/multiscale_align.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleAlign(nn.Module):
    """
    Aligns RGB (Transformer) and NIR (CNN) features
    to compatible channel dimensions at each scale.
    """

    def __init__(self):
        super().__init__()

        # Expected channels (based on our encoders)
        rgb_channels = [96, 192, 384, 768]   # Swin stages
        nir_channels = [64, 128, 256, 512]   # NIR CNN stages
        out_channels = [64, 128, 256, 512]   # unified space

        self.rgb_proj = nn.ModuleList([
            nn.Conv2d(rgb_channels[i], out_channels[i], kernel_size=1)
            for i in range(4)
        ])

        self.nir_proj = nn.ModuleList([
            nn.Conv2d(nir_channels[i], out_channels[i], kernel_size=1)
            for i in range(4)
        ])

    def forward(self, rgb_feats, nir_feats):
        """
        rgb_feats: list of 4 feature maps from RGB encoder
        nir_feats: dict with keys s1–s4 from NIR encoder
        """
        aligned = []

        for i, key in enumerate(["s1", "s2", "s3", "s4"]):
            rgb = self.rgb_proj[i](rgb_feats[i])
            nir = self.nir_proj[i](nir_feats[key])

            # Resize NIR to RGB spatial size if needed
            if nir.shape[-2:] != rgb.shape[-2:]:
                nir = F.interpolate(nir, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

            aligned.append((rgb, nir))

        return aligned
