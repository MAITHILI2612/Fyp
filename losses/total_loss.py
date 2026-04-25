# losses/total_loss.py

import torch.nn.functional as F
from losses.segmentation_loss import segmentation_loss
from losses.edge_loss import edge_loss
from losses.pixel_contrastive import PixelContrastiveLoss
from losses.edge_loss import dice_loss



class TotalLoss:
    def __init__(self, edge_weight=0.2, contrast_weight=0.1):
        self.edge_weight = edge_weight
        self.contrast_weight = contrast_weight
        self.contrastive = PixelContrastiveLoss()

    def __call__(self, seg_pred, edge_pred, feat, seg_gt, edge_gt):
        # Segmentation loss
        loss_seg = segmentation_loss(seg_pred, seg_gt)

        # Edge loss
        loss_edge = edge_loss(edge_pred, edge_gt)

        # Resize GT for contrastive loss
        seg_gt_small = F.interpolate(
            seg_gt.unsqueeze(1).float(),
            size=feat.shape[-2:],
            mode="nearest"
        ).squeeze(1).long()

        # Contrastive loss
        loss_contrast = self.contrastive(feat, seg_gt_small)
        loss_dice = dice_loss(seg_pred, seg_gt)

        total = (
            loss_seg
            + self.edge_weight * loss_edge
            + self.contrast_weight * loss_contrast
            + 0.5 * loss_dice   # ✅ value
        ) 


        return total, {
            "seg": loss_seg.item(),
            "edge": loss_edge.item(),
            "contrast": loss_contrast.item(),
            "dice": loss_dice.item()
    }
