# utils/edge_utils.py

import torch
import torch.nn.functional as F


def mask_to_edge(mask):
    """
    mask: [B, H, W]
    returns edge map [B, 1, H, W]
    """
    kernel = torch.tensor(
        [[-1, -1, -1],
         [-1,  8, -1],
         [-1, -1, -1]],
        device=mask.device
    ).float().unsqueeze(0).unsqueeze(0)

    mask = mask.unsqueeze(1).float()
    edge = F.conv2d(mask, kernel, padding=1)
    edge = (edge != 0).float()
    return edge
