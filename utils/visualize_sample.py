import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import torch
import matplotlib.pyplot as plt
from datasets.weedsgalore_dataset import WeedsGaloreDataset

dataset = WeedsGaloreDataset(
    root="data/weedsgalore-dataset",
    split_file="data/weedsgalore-dataset/splits/train.txt"
)

rgb, nir, mask = dataset[0]

# Convert tensors for plotting
rgb = rgb.permute(1, 2, 0).numpy()
nir = nir.squeeze(0).numpy()
mask = mask.numpy()

# Create visualization
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.title("RGB Image")
plt.imshow(rgb)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("NIR Image")
plt.imshow(nir, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Semantic Mask")
plt.imshow(mask, cmap="jet")
plt.axis("off")

plt.show()
