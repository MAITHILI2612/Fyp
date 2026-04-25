# losses/edge_loss.py


# losses/edge_
import torch
import torch.nn as nn
import torch.nn.functional as F


def edge_loss(pred, target):
    """
    pred:   [B, 1, H, W]
    target: [B, 1, H0, W0]
    """
    # 🔥 Resize edge GT to prediction size
    target = F.interpolate(
        target,
        size=pred.shape[-2:],
        mode="nearest"
    )

    criterion = nn.BCEWithLogitsLoss()
    return criterion(pred, target)



def dice_loss(pred, target, smooth=1):

    # 🔥 resize target → match pred
    target = target.unsqueeze(1).float()

    target = F.interpolate(
        target,
        size=pred.shape[-2:],   # (56,56)
        mode="nearest"
    )

    target = target.squeeze(1).long()

    # 🔥 convert to one-hot
    target_onehot = F.one_hot(target, num_classes=pred.shape[1])
    target_onehot = target_onehot.permute(0,3,1,2).float()

    pred = torch.softmax(pred, dim=1)

    intersection = (pred * target_onehot).sum(dim=(2,3))
    union = pred.sum(dim=(2,3)) + target_onehot.sum(dim=(2,3))

    dice = (2 * intersection + smooth) / (union + smooth)

    return 1 - dice.mean()

    