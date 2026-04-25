import torch.nn as nn
import torch.nn.functional as F
import torch

def segmentation_loss(pred, target):

    # 🔥 resize target → match prediction
    target = target.unsqueeze(1).float()

    target = F.interpolate(
        target,
        size=pred.shape[-2:],   # (56,56)
        mode="nearest"
    )

    target = target.squeeze(1).long()

    weights = torch.tensor([0.2, 0.8, 2.5]).to(pred.device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    return criterion(pred, target)