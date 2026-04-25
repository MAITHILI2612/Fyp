# models/aff_multiscale.py

import torch.nn as nn
from models.aff import AFF


class MultiScaleAFF(nn.Module):
    """
    Applies AFF independently at each scale.
    """

    def __init__(self, channels=[64, 128, 256, 512]):
        super().__init__()
        self.affs = nn.ModuleList([AFF(c) for c in channels])

    def forward(self, aligned_feats):
        """
        aligned_feats: list of (rgb, nir) tuples from MultiScaleAlign
        """
        fused_feats = []
        for i, (rgb, nir) in enumerate(aligned_feats):
            fused_feats.append(self.affs[i](rgb, nir))
        return fused_feats
