import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_training_curves(csv_path, save_dir):

    df = pd.read_csv(csv_path)

    os.makedirs(save_dir, exist_ok=True)

    epochs = df["epoch"]

    # Loss curve
    plt.figure()
    plt.plot(epochs, df["train_loss"], label="Train Loss")
    plt.plot(epochs, df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"))
    plt.close()

    # mIoU curve
    plt.figure()
    plt.plot(epochs, df["mIoU"], label="Mean IoU")
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("mIoU vs Epoch")
    plt.grid()
    plt.savefig(os.path.join(save_dir, "miou_curve.png"))
    plt.close()

    # Overall F1
    plt.figure()
    plt.plot(epochs, df["overall_f1"], label="Overall F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")
    plt.title("Overall F1 vs Epoch")
    plt.grid()
    plt.savefig(os.path.join(save_dir, "overall_f1_curve.png"))
    plt.close()

    # Class IoU curves
    plt.figure()
    plt.plot(epochs, df["bg_iou"], label="Background IoU")
    plt.plot(epochs, df["crop_iou"], label="Crop IoU")
    plt.plot(epochs, df["weed_iou"], label="Weed IoU")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Class-wise IoU")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(save_dir, "class_iou_curve.png"))
    plt.close()

    # Weed detection metrics
    plt.figure()
    plt.plot(epochs, df["weed_precision"], label="Precision")
    plt.plot(epochs, df["weed_recall"], label="Recall")
    plt.plot(epochs, df["weed_f1"], label="F1")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Weed Detection Metrics")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(save_dir, "weed_metrics_curve.png"))
    plt.close()

    print("Training graphs saved.")