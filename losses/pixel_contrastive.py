# losses/pixel_contrastive.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelContrastiveLoss(nn.Module):
    """
    Supervised pixel-level contrastive loss.
    """

    def __init__(self, temperature=0.1, ignore_index=255):
        super().__init__()
        self.temperature = temperature
        self.ignore_index = ignore_index

    def forward(self, feats, labels):
        """
        feats: [B, C, H, W] fused feature map
        labels: [B, H, W] segmentation labels
        """
        B, C, H, W = feats.shape

        # Flatten
        feats = feats.permute(0, 2, 3, 1).reshape(-1, C)
        labels = labels.reshape(-1)

        # Remove ignored pixels
        valid = labels != self.ignore_index
        feats = feats[valid]
        labels = labels[valid]

        # Normalize features
        feats = F.normalize(feats, dim=1)

        # Similarity matrix
        sim = torch.matmul(feats, feats.T) / self.temperature

        # Positive mask
        labels = labels.unsqueeze(1)
        pos_mask = (labels == labels.T).float()

        # Remove self-similarity
        eye = torch.eye(sim.size(0), device=sim.device)
        pos_mask = pos_mask - eye

        # Log-softmax
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        # Loss
        loss = -(pos_mask * log_prob).sum(1) / (pos_mask.sum(1) + 1e-6)
        return loss.mean()
