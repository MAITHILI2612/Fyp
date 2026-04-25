# models/nir_cnn.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.skip is not None:
            identity = self.skip(identity)
        out += identity
        return F.relu(out)


class NIRCNNEncoder(nn.Module):
    """
    Returns multi-scale features for later fusion.
    Scales roughly correspond to: 1/4, 1/8, 1/16, 1/32
    """
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),  # 1/2
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = ResidualBlock(32, 64, stride=2)   # 1/4
        self.stage2 = ResidualBlock(64, 128, stride=2)  # 1/8
        self.stage3 = ResidualBlock(128, 256, stride=2) # 1/16
        self.stage4 = ResidualBlock(256, 512, stride=2) # 1/32

    def forward(self, x):
        feats = {}
        x = self.stem(x)
        x = self.stage1(x); feats["s1"] = x
        x = self.stage2(x); feats["s2"] = x
        x = self.stage3(x); feats["s3"] = x
        x = self.stage4(x); feats["s4"] = x
        return feats
