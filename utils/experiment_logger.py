import os
import csv
from datetime import datetime


class ExperimentLogger:

    def __init__(self, base_dir="experiments"):

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.exp_dir = os.path.join(base_dir, f"run_{timestamp}")

        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, "predictions"), exist_ok=True)

        self.csv_path = os.path.join(self.exp_dir, "training_log.csv")

        header = [

            "epoch",

            "train_loss",
            "val_loss",

            "pixel_accuracy",
            "mean_pixel_score",
            "mIoU",

            "overall_precision",
            "overall_recall",
            "overall_f1",

            # Background metrics
            "bg_precision",
            "bg_recall",
            "bg_f1",
            "bg_iou",
            "bg_pixel_score",

            # Crop metrics
            "crop_precision",
            "crop_recall",
            "crop_f1",
            "crop_iou",
            "crop_pixel_score",

            # Weed metrics
            "weed_precision",
            "weed_recall",
            "weed_f1",
            "weed_iou",
            "weed_pixel_score"

        ]

        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    def log_epoch(self, row):

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)