import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

from models.weedseg_model import WeedSegModel
from datasets.sugarbeet_dataset import SugarBeetDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# paths
model_path = r"/media/vjti/HDD/weedseg-project-1 (Copy)/weedseg-project/experiments/run_20260404_164940/checkpoints/best_model.pth"
save_dir = "visual_outputs"
os.makedirs(save_dir, exist_ok=True)

# load model
model = WeedSegModel(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()

# dataset
dataset = SugarBeetDataset(
    root="data/sugar-beets-2016-DatasetNinja/ds",
    list_file="valid_list.txt"
)
sample_indices = [0, 5, 10]  # choose samples

def overlay_mask(image, mask):
    image = (image * 255).astype(np.uint8)
    colored = image.copy()

    colored[mask == 1] = [0,255,0]   # crop
    colored[mask == 2] = [255,0,0]   # weed

    return colored

for idx in sample_indices:
    rgb, nir, mask = dataset[idx]

    rgb = rgb.unsqueeze(0).to(DEVICE)
    nir = nir.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        seg, edge, _ = model(rgb, nir)

    pred = seg.argmax(dim=1, keepdim=True).float()

    pred = torch.nn.functional.interpolate(
        pred,
        size=rgb.shape[-2:],   # match RGB size
        mode="nearest"
    )

    pred = pred.squeeze().cpu().numpy().astype(int)
    gt = mask.numpy()

    rgb_img = rgb.squeeze().permute(1,2,0).cpu().numpy()

    overlay = overlay_mask(rgb_img.copy(), pred)

    fig, axes = plt.subplots(2, 4, figsize=(12,6))

    axes[0,0].imshow(rgb_img); axes[0,0].set_title("RGB")
    axes[0,1].imshow(gt); axes[0,1].set_title("GT")
    axes[0,2].imshow(pred); axes[0,2].set_title("Prediction")
    axes[0,3].imshow(overlay); axes[0,3].set_title("Overlay")

    axes[1,0].imshow(edge.squeeze().cpu(), cmap='gray'); axes[1,0].set_title("Edge Pred")
    axes[1,1].imshow(cv2.Canny(gt.astype(np.uint8)*100,50,150), cmap='gray'); axes[1,1].set_title("Edge GT")

    axes[1,2].imshow(pred == 2); axes[1,2].set_title("Weed Mask")
    axes[1,3].imshow(pred == 1); axes[1,3].set_title("Crop Mask")

    for ax in axes.flatten():
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"{save_dir}/sample_{idx}.png")
    plt.close()