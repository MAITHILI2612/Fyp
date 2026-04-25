import time
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import cv2
import numpy as np

from models.weedseg_model import WeedSegModel
from datasets.sugarbeet_dataset import SugarBeetDataset

dataset = SugarBeetDataset(
    root="data/sugar-beets-2016-DatasetNinja/ds",
    list_file="valid_list.txt"
)
MODEL_PATH = "/media/vjti/HDD/weedseg-project-1 (Copy)/weedseg-project/experiments/run_20260404_164940/checkpoints/best_model.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========================
# LOAD MODEL
# ========================
model = WeedSegModel(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()


rgb, nir, _ = dataset[0]
rgb = rgb.unsqueeze(0).to(DEVICE)
nir = nir.unsqueeze(0).to(DEVICE)

start = time.time()

for _ in range(50):
    model(rgb, nir)

end = time.time()

print("Avg inference time:", (end-start)/50)