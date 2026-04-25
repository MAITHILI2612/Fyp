# models/baseline_cnn.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        backbone = resnet50(weights="IMAGENET1K_V1")

        # Encoder (RGB only)
        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        # Simple decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, num_classes, kernel_size=1)
        )

    def forward(self, x):
        feat = self.encoder(x)
        out = self.decoder(feat)

        # Upsample to original size
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out
