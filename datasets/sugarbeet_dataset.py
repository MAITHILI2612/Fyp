# datasets/sugarbeet_dataset.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class SugarBeetDataset(Dataset):
    def __init__(self, root, list_file):

        self.root = root
        self.img_dir = os.path.join(root, "img")
        self.mask_dir = os.path.join(root, "masks")

        with open(list_file, "r") as f:
            self.files = f.read().splitlines()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        base = self.files[idx]

        rgb_path = os.path.join(self.img_dir, "rgb_" + base)
        nir_path = os.path.join(self.img_dir, "nir_" + base)
        mask_path = os.path.join(self.mask_dir, "rgb_" + base)

        rgb = cv2.imread(rgb_path)
        nir = cv2.imread(nir_path, 0)
        mask = cv2.imread(mask_path, 0)

        # SAFETY CHECK
        if rgb is None or nir is None or mask is None:
            raise ValueError(f"Missing file: {base}")

        # RESIZE
        rgb = cv2.resize(rgb, (320, 320))
        nir = cv2.resize(nir, (320, 320))
        mask = cv2.resize(mask, (320, 320), interpolation=cv2.INTER_NEAREST)

        # NORMALIZE
        rgb = rgb / 255.0
        nir = nir / 255.0

        # ADD CHANNEL TO NIR → (H,W) → (H,W,1)
        nir = np.expand_dims(nir, axis=2)

        # TO TENSOR
        rgb = torch.from_numpy(rgb).permute(2,0,1).float()
        nir = torch.from_numpy(nir).permute(2,0,1).float()
        mask = torch.from_numpy(mask).long()


        return rgb, nir, mask