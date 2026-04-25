import pandas as pd
import matplotlib.pyplot as plt
import os

# ===== PATH TO YOUR CSV FILE =====
csv_path = r"/media/vjti/HDD/weedseg-project-1 (Copy)/weedseg-project/experiments/run_20260404_164940/training_log.csv"

# create graph folder
save_dir = os.path.join(os.path.dirname(csv_path), "graphs")
os.makedirs(save_dir, exist_ok=True)

df = pd.read_csv(csv_path)

epochs = df["epoch"]




# =========================
# 1. COMBINED METRICS GRAPH (VERY IMPORTANT)
# =========================
plt.figure()
plt.plot(epochs, df["mIoU"], label="mIoU")
plt.plot(epochs, df["overall_f1"], label="F1-score")
plt.plot(epochs, df["pixel_accuracy"], label="Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("Overall Performance Trends")
plt.legend()
plt.grid()
plt.savefig(os.path.join(save_dir, "combined_metrics.png"))
plt.close()

# =========================
# 2. PRECISION vs RECALL (VERY STRONG)
# =========================
plt.figure()
plt.plot(epochs, df["weed_precision"], label="Precision")
plt.plot(epochs, df["weed_recall"], label="Recall")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("Precision vs Recall (Weed)")
plt.legend()
plt.grid()
plt.savefig(os.path.join(save_dir, "precision_recall.png"))
plt.close()

# =========================
# 3. CLASS PERFORMANCE COMPARISON
# =========================
plt.figure()
plt.plot(epochs, df["crop_f1"], label="Crop F1")
plt.plot(epochs, df["weed_f1"], label="Weed F1")
plt.plot(epochs, df["bg_f1"], label="Background F1")
plt.xlabel("Epoch")
plt.ylabel("F1 Score")
plt.title("Class-wise F1 Comparison")
plt.legend()
plt.grid()
plt.savefig(os.path.join(save_dir, "class_f1.png"))
plt.close()

# =========================
# 4. LOSS vs METRIC (VERY NICE FOR PAPER)
# =========================
plt.figure()
plt.plot(epochs, df["train_loss"], label="Train Loss")
plt.plot(epochs, df["val_loss"], label="Val Loss")
plt.plot(epochs, df["mIoU"], label="mIoU")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Loss vs Performance")
plt.legend()
plt.grid()
plt.savefig(os.path.join(save_dir, "loss_vs_miou.png"))
plt.close()

# =========================
# 5. BEST EPOCH MARKER
# =========================
best_epoch = df["mIoU"].idxmax()

plt.figure()
plt.plot(epochs, df["mIoU"])
plt.scatter(epochs[best_epoch], df["mIoU"][best_epoch])
plt.title("Best Epoch Detection")
plt.xlabel("Epoch")
plt.ylabel("mIoU")
plt.grid()
plt.savefig(os.path.join(save_dir, "best_epoch.png"))
plt.close()


plt.figure(figsize=(6,4))

plt.plot(epochs, df["mIoU"], linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("mIoU")
plt.title("mIoU vs Epochs")

plt.grid(True)

plt.savefig(os.path.join(save_dir, "miou_vs_epochs.png"), dpi=300)
plt.close()


# =========================
# 2. Loss vs Epochs (Train + Val)
# =========================
plt.figure(figsize=(6,4))

plt.plot(epochs, df["train_loss"], label=" Loss", linewidth=2)


plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epochs")

plt.legend()
plt.grid(True)

plt.savefig(os.path.join(save_dir, "loss_vs_epochs_1.png"), dpi=300)
plt.close()


# =========================
# 3. Combined (VERY GOOD FOR PAPER)
# =========================
plt.figure(figsize=(6,4))

plt.plot(epochs, df["mIoU"], label="mIoU", linewidth=2)
plt.plot(epochs, df["overall_f1"], label="F1-score", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("Performance vs Epochs")

plt.legend()
plt.grid(True)

plt.savefig(os.path.join(save_dir, "performance_vs_epochs.png"), dpi=300)
plt.close()

ious = df["bg_iou"]   # or crop_iou

plt.figure()
plt.hist(ious, bins=10)

plt.xlabel("IoU")
plt.ylabel("Frequency")
plt.title("Distribution of IoU Scores")

plt.grid()
plt.savefig("iou_histogram_2.png", dpi=300)
plt.close()

print("Advanced graphs saved at:", save_dir)

print("All graphs saved to:", save_dir)