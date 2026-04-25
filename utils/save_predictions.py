import torch
import matplotlib.pyplot as plt
import os

def save_predictions(model, loader, device, save_dir, num_images=5):

    os.makedirs(save_dir, exist_ok=True)

    model.eval()

    with torch.no_grad():

        for i, (rgb, nir, mask) in enumerate(loader):

            if i >= num_images:
                break

            rgb = rgb.to(device)
            nir = nir.to(device)

            seg, _, _ = model(rgb, nir)

            pred = seg.argmax(dim=1)

            img = rgb[0].permute(1,2,0).cpu()
            gt = mask[0]
            pr = pred[0].cpu()

            plt.figure(figsize=(10,4))

            plt.subplot(1,3,1)
            plt.title("RGB")
            plt.imshow(img)
            plt.axis("off")

            plt.subplot(1,3,2)
            plt.title("Ground Truth")
            plt.imshow(gt)
            plt.axis("off")

            plt.subplot(1,3,3)
            plt.title("Prediction")
            plt.imshow(pr)
            plt.axis("off")

            plt.savefig(os.path.join(save_dir, f"prediction_{i}.png"))
            plt.close()

    print("Prediction images saved.")