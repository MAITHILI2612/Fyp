# models/weedseg_model.py
# models/weedseg_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rgb_transformer import RGBTransformer
from models.nir_cnn import NIRCNNEncoder
from models.multiscale_align import MultiScaleAlign
from models.aff_multiscale import MultiScaleAFF
from models.edge_branch import EdgeBranch


class WeedSegModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        # Encoders
        self.rgb_encoder = RGBTransformer()
        self.nir_encoder = NIRCNNEncoder()

        # Alignment + Fusion
        self.align = MultiScaleAlign()
        self.aff = MultiScaleAFF()

        # Edge branch
        self.edge_branch = EdgeBranch()

        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(64 + 128 + 256 + 512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, rgb, nir):
        # 1️⃣ Feature extraction
        rgb_feats = self.rgb_encoder.forward_features(rgb)
        nir_feats = self.nir_encoder(nir)

        # 2️⃣ Align features
        aligned = self.align(rgb_feats, nir_feats)

        # 3️⃣ Adaptive fusion
        fused_feats = self.aff(aligned)

        # 4️⃣ Edge prediction
        edge_pred = self.edge_branch(fused_feats)

        # 5️⃣ Segmentation prediction
        target_size = fused_feats[0].shape[-2:]
        up_feats = []

        for feat in fused_feats:
            up = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            up_feats.append(up)

        fused_all = torch.cat(up_feats, dim=1)
        seg_logits = self.seg_head(fused_all)

        return seg_logits, edge_pred, fused_feats[-1]
