# train.py

import torch
import torch.nn.functional as F
import os
os.makedirs("checkpoints", exist_ok=True)

from torch.utils.data import DataLoader
from utils.experiment_logger import ExperimentLogger
from models.weedseg_model import WeedSegModel
from datasets.sugarbeet_dataset import SugarBeetDataset
from losses.total_loss import TotalLoss
from utils.edge_utils import mask_to_edge


# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 3

BATCH_SIZE = 2
LR = 1e-4
WEIGHT_DECAY = 1e-4

TOTAL_EPOCHS = 30
WARMUP_EPOCHS = 8  


logger = ExperimentLogger()

BEST_MODEL_PATH = os.path.join(logger.exp_dir, "checkpoints", "best_model.pth")
# =========================
# DATASETS
# =========================
train_dataset = SugarBeetDataset(
    root="data/sugar-beets-2016-DatasetNinja/ds",
    list_file="valid_list.txt"
)

val_dataset = SugarBeetDataset(
    root="data/sugar-beets-2016-DatasetNinja/ds",
    list_file="valid_list.txt"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0   # 
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0   # 
)


# =========================
# MODEL
# =========================
model = WeedSegModel(num_classes=NUM_CLASSES).to(DEVICE)

# =========================
# LOSS
# =========================
criterion = TotalLoss(
    edge_weight=0.05,
    contrast_weight=0.0  # enabled after warm-up
)

# =========================
# OPTIMIZER & SCHEDULER
# =========================
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,
    gamma=0.1
)

# =========================
# VALIDATION FUNCTION
# =========================
from utils.metrics import compute_metrics

def validate(model, loader, criterion):

    model.eval()

    all_metrics = []
    val_loss_total = 0.0

    with torch.no_grad():
        for rgb, nir, mask in train_loader:

            rgb = rgb.to(DEVICE)
            nir = nir.to(DEVICE)
            mask = mask.to(DEVICE)

            seg, edge, feat = model(rgb, nir)

            edge_gt = mask_to_edge(mask)

            loss, loss_dict = criterion(seg, edge, feat, mask, edge_gt)

            val_loss_total += loss.item()

            mask_small = torch.nn.functional.interpolate(
                mask.unsqueeze(1).float(),
                size=seg.shape[-2:],
                mode="nearest"
            ).squeeze(1).long()

            pred = seg.argmax(dim=1)

            metrics = compute_metrics(pred, mask_small)

            all_metrics.append(metrics)

    final_metrics = {}

    for key in all_metrics[0]:
        final_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)

    avg_val_loss = val_loss_total / len(loader)

    return final_metrics, avg_val_loss


    


# =========================
# TRAINING LOOP
# =========================
best_val_acc = 0.0

for epoch in range(TOTAL_EPOCHS):

    # 🔓 Enable contrastive loss after warm-up
    if epoch == WARMUP_EPOCHS:
        print(" Enabling contrastive learning")
        criterion.contrast_weight = 0.1

    # -------- TRAIN --------
    model.train()
    running_loss = 0.0

    for rgb, nir, mask in train_loader:
        rgb = rgb.to(DEVICE)
        nir = nir.to(DEVICE)
        mask = mask.to(DEVICE)

        seg, edge, feat = model(rgb, nir)

        edge_gt = mask_to_edge(mask)

        loss, loss_dict = criterion(
            seg, edge, feat, mask, edge_gt
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    scheduler.step()

    avg_train_loss = running_loss / len(train_loader)

    # -------- VALIDATE --------
    val_metrics, val_loss = validate(model, val_loader, criterion)
    logger.log_epoch([

        epoch,

        avg_train_loss,
        val_loss,

        val_metrics["pixel_acc"],
        val_metrics["mean_pixel_score"],
        val_metrics["mIoU"],

        val_metrics["overall_precision"],
        val_metrics["overall_recall"],
        val_metrics["overall_f1"],

# background
        val_metrics["bg_precision"],
        val_metrics["bg_recall"],
        val_metrics["bg_f1"],
        val_metrics["bg_iou"],
        val_metrics["bg_pixel_score"],

# crop
        val_metrics["crop_precision"],
        val_metrics["crop_recall"],
        val_metrics["crop_f1"],
        val_metrics["crop_iou"],
        val_metrics["crop_pixel_score"],

# weed
        val_metrics["weed_precision"],
        val_metrics["weed_recall"],
        val_metrics["weed_f1"],
        val_metrics["weed_iou"],
        val_metrics["weed_pixel_score"]

    ])

    print(
        f"[Epoch {epoch:02d}] "
        f"TrainLoss: {avg_train_loss:.4f} | "
        f"ValLoss: {val_loss:.4f} | "
        f"mIoU: {val_metrics['mIoU']:.3f} | "
        f"Weed F1: {val_metrics['weed_f1']:.3f} | "
        f"Prec: {val_metrics['weed_precision']:.3f} | "
        f"Rec: {val_metrics['weed_recall']:.3f}"
   
    )


    # -------- SAVE BEST MODEL --------
    # -------- SAVE BEST MODEL --------
    if val_metrics["mIoU"] > best_val_acc:
        best_val_acc = val_metrics["mIoU"]
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(" Best model saved (mIoU)")


print(" Training completed.")

def final_evaluation(model, loader):
    model.eval()

    all_metrics = []

    with torch.no_grad():
        for rgb, nir, mask in loader:
            rgb = rgb.to(DEVICE)
            nir = nir.to(DEVICE)
            mask = mask.to(DEVICE)

            seg, _, _ = model(rgb, nir)

            mask_small = torch.nn.functional.interpolate(
                mask.unsqueeze(1).float(),
                size=seg.shape[-2:],
                mode="nearest"
            ).squeeze(1).long()

            pred = seg.argmax(dim=1)

            metrics = compute_metrics(pred, mask_small)
            all_metrics.append(metrics)

    # Average over dataset
    final_metrics = {}
    for key in all_metrics[0]:
        final_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)

    return final_metrics

print("\n Loading best model for final evaluation...")
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))

final_metrics = final_evaluation(model, val_loader)

print("\n========== FINAL PIPELINE PERFORMANCE ==========")
print(f"Pixel Accuracy : {final_metrics['pixel_acc']:.4f}")
print(f"Mean IoU       : {final_metrics['mIoU']:.4f}")
print(f"Weed IoU       : {final_metrics['weed_iou']:.4f}")
print(f"Weed Precision : {final_metrics['weed_precision']:.4f}")
print(f"Weed Recall    : {final_metrics['weed_recall']:.4f}")
print(f"Weed F1-score  : {final_metrics['weed_f1']:.4f}")
print("===============================================")
