# utils/metrics.py

import torch

def compute_metrics(pred, target, num_classes=3):

    metrics = {}

    eps = 1e-6

    pixel_acc = (pred == target).float().mean().item()

    ious = []
    precisions = []
    recalls = []
    f1s = []
    pixel_scores = []

    for cls in range(num_classes):

        pred_c = (pred == cls)
        target_c = (target == cls)

        tp = (pred_c & target_c).sum().item()
        fp = (pred_c & ~target_c).sum().item()
        fn = (~pred_c & target_c).sum().item()
        tn = (~pred_c & ~target_c).sum().item()

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)

        f1 = 2 * precision * recall / (precision + recall + eps)

        iou = tp / (tp + fp + fn + eps)

        pixel_score = (tp + tn) / (tp + tn + fp + fn + eps)

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        ious.append(iou)
        pixel_scores.append(pixel_score)

    metrics["pixel_acc"] = pixel_acc
    metrics["mIoU"] = sum(ious) / num_classes
    metrics["mean_pixel_score"] = sum(pixel_scores) / num_classes

    # background = 0
    metrics["bg_precision"] = precisions[0]
    metrics["bg_recall"] = recalls[0]
    metrics["bg_f1"] = f1s[0]
    metrics["bg_iou"] = ious[0]
    metrics["bg_pixel_score"] = pixel_scores[0]

    # crop = 1
    metrics["crop_precision"] = precisions[1]
    metrics["crop_recall"] = recalls[1]
    metrics["crop_f1"] = f1s[1]
    metrics["crop_iou"] = ious[1]
    metrics["crop_pixel_score"] = pixel_scores[1]

    # weed = 2
    metrics["weed_precision"] = precisions[2]
    metrics["weed_recall"] = recalls[2]
    metrics["weed_f1"] = f1s[2]
    metrics["weed_iou"] = ious[2]
    metrics["weed_pixel_score"] = pixel_scores[2]

    # ----- OVERALL METRICS -----

    metrics["overall_precision"] = (
    metrics["bg_precision"] +
    metrics["crop_precision"] +
    metrics["weed_precision"]
) / 3

    metrics["overall_recall"] = (
    metrics["bg_recall"] +
    metrics["crop_recall"] +
    metrics["weed_recall"]
) / 3

    metrics["overall_f1"] = (
    metrics["bg_f1"] +
    metrics["crop_f1"] +
    metrics["weed_f1"]
) / 3

    return metrics