# models/edge_branch.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeBranch(nn.Module):
    """
    Edge-aware branch operating on fused multi-scale features.
    Outputs a 1-channel edge probability map.
    """

    def __init__(self, channels=[64, 128, 256, 512]):
        super().__init__()

        # Reduce each scale to a common low channel count
        self.proj = nn.ModuleList([
            nn.Conv2d(c, 32, kernel_size=1, bias=False)
            for c in channels
        ])

        self.edge_head = nn.Sequential(
            nn.Conv2d(32 * 4, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )

    def forward(self, fused_feats):
        """
        fused_feats: list of fused features at 4 scales
        """
        target_size = fused_feats[0].shape[-2:]

        up_feats = []
        for i, feat in enumerate(fused_feats):
            x = self.proj[i](feat)
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            up_feats.append(x)

        x = torch.cat(up_feats, dim=1)
        edge = self.edge_head(x)
        return edge
