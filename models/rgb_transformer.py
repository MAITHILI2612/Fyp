# models/rgb_transformer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class RGBTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            features_only=True
        )

    def forward_features(self, x):
        """
        Returns multi-scale RGB features
        """
        # Resize for Swin
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

        feats = self.backbone(x)

        # Swin outputs NHWC → convert to NCHW
        feats = [f.permute(0, 3, 1, 2).contiguous() for f in feats]

        return feats
