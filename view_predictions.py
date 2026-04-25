import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import cv2
import numpy as np

from models.weedseg_model import WeedSegModel
from datasets.sugarbeet_dataset import SugarBeetDataset

# ========================
# PATHS
# ========================
MODEL_PATH = "/media/vjti/HDD/weedseg-project-1/weedseg-project/experiments/run_20260404_164940/checkpoints/best_model.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========================
# LOAD MODEL
# ========================
model = WeedSegModel(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ========================
# LOAD DATA
# ========================
dataset = SugarBeetDataset(
    root="data/sugar-beets-2016-DatasetNinja/ds",
    list_file="valid_list.txt"
)

# ========================
# SHOW PREDICTIONS
# ========================
for i in range(10):

    rgb, nir, mask = dataset[i]

    rgb = rgb.unsqueeze(0).to(DEVICE)
    nir = nir.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        seg, _, _ = model(rgb, nir)

    # ✅ softmax
    prob = torch.softmax(seg, dim=1)

    # ✅ upsample to GT size
    prob = F.interpolate(
        prob,
        size=mask.shape,
        mode="bilinear",
        align_corners=False
    )

    # ✅ get class prediction
    pred = prob.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)

    # ✅ morphological smoothing
    kernel = np.ones((3, 3), np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, kernel)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, kernel)

    # ========================
    # VISUALIZATION
    # ========================
    rgb_img = rgb.squeeze().permute(1, 2, 0).cpu()

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("RGB Image")
    plt.imshow(rgb_img)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Ground Truth")
    plt.imshow(mask)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Prediction")
    plt.imshow(pred)
    plt.axis("off")

    plt.show()