"""
SAM Dataset Test Script
Generates a small synthetic segmentation dataset and runs SAM on it.
Usage: conda activate SAM && python test_sam_dataset.py
"""

import os
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

# ======================== Config ========================
DEFAULT_MODEL_PATH = r"D:\DeepLearning\Models\SAM-ViT\sam_vit_h_4b8939.pth"
DEFAULT_MODEL_TYPE = "vit_h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "dataset_output"
DATASET_SIZE = 6  # Number of synthetic test images
# ========================================================


def generate_synthetic_dataset(num_images=6):
    """
    Generate a small synthetic dataset:
      - Each image contains 1~3 shapes on a noisy background
      - Returns list of (image, gt_mask, description)
    """
    dataset = []
    rng = np.random.RandomState(42)
    shape_names = ["circle", "rectangle", "triangle", "ellipse"]

    for idx in range(num_images):
        img = np.ones((256, 256, 3), dtype=np.uint8) * 240
        gt_mask = np.zeros((256, 256), dtype=np.uint8)

        # Add noise to background
        noise = rng.randint(0, 20, (256, 256, 3), dtype=np.uint8)
        img = cv2.add(img, noise)

        n_shapes = rng.randint(1, 4)
        desc_parts = []

        for s in range(n_shapes):
            color = tuple(int(c) for c in rng.randint(50, 220, 3))
            cx = rng.randint(60, 196)
            cy = rng.randint(60, 196)
            shape_type = shape_names[rng.randint(0, len(shape_names))]

            if shape_type == "circle":
                r = rng.randint(25, 55)
                cv2.circle(img, (cx, cy), r, color, -1)
                cv2.circle(gt_mask, (cx, cy), r, 255, -1)
                desc_parts.append(f"{shape_type}({cx},{cy},r={r})")

            elif shape_type == "rectangle":
                x1, y1 = cx - rng.randint(20, 45), cy - rng.randint(20, 45)
                x2, y2 = cx + rng.randint(20, 45), cy + rng.randint(20, 45)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(gt_mask, (x1, y1), (x2, y2), 255, -1)
                desc_parts.append(f"rect({x1},{y1})-({x2},{y2})")

            elif shape_type == "triangle":
                pts = np.array([
                    [cx, cy - rng.randint(20, 45)],
                    [cx - rng.randint(20, 40), cy + rng.randint(15, 40)],
                    [cx + rng.randint(20, 40), cy + rng.randint(15, 40)],
                ])
                cv2.fillPoly(img, [pts], color)
                cv2.fillPoly(gt_mask, [pts], 255)
                desc_parts.append(f"tri({pts[0]},{pts[1]},{pts[2]})")

            elif shape_type == "ellipse":
                a, b = rng.randint(20, 50), rng.randint(15, 35)
                angle = rng.randint(0, 180)
                cv2.ellipse(img, (cx, cy), (a, b), angle, 0, 360, color, -1)
                cv2.ellipse(gt_mask, (cx, cy), (a, b), angle, 0, 360, 255, -1)
                desc_parts.append(f"ellipse({cx},{cy},a={a},b={b})")

        desc = f"Image_{idx:02d} [" + ", ".join(desc_parts) + "]"
        dataset.append((img, gt_mask, desc))

    return dataset


def load_model(model_path):
    """Load SAM model"""
    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] Model type: {DEFAULT_MODEL_TYPE}")
    print(f"[INFO] Device: {DEVICE}")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)
    print("[INFO] Loading model...")
    t0 = time.time()
    sam = sam_model_registry[DEFAULT_MODEL_TYPE](checkpoint=model_path)
    sam.to(device=DEVICE)
    predictor = SamPredictor(sam)
    print(f"[INFO] Model loaded in {time.time() - t0:.2f}s")
    return predictor


def compute_iou(pred_mask, gt_mask):
    """Compute Intersection over Union"""
    pred_bin = (pred_mask > 0).astype(np.uint8)
    gt_bin = (gt_mask > 0).astype(np.uint8)
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    return intersection / union if union > 0 else 0.0


def run_sam_on_dataset(predictor, dataset):
    """Run SAM on each image in dataset, return results"""
    results = []
    for idx, (image, gt_mask, desc) in enumerate(dataset):
        print(f"\n[INFO] Processing {desc} ...")
        t0 = time.time()
        predictor.set_image(image)

        # Use center point as prompt
        h, w = image.shape[:2]
        point_coords = np.array([[w // 2, h // 2]])
        point_labels = np.array([1])

        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )

        best_idx = np.argmax(scores)
        best_mask = masks[best_idx]
        iou = compute_iou(best_mask, gt_mask)

        elapsed = time.time() - t0
        print(f"  Best mask: {best_idx}, score={scores[best_idx]:.4f}, IoU={iou:.4f}, time={elapsed:.2f}s")

        results.append({
            "image": image,
            "gt_mask": gt_mask,
            "pred_masks": masks,
            "scores": scores,
            "best_idx": best_idx,
            "iou": iou,
            "desc": desc,
        })

    return results


def visualize_results(results, save_dir=OUTPUT_DIR):
    """Display results with matplotlib"""
    os.makedirs(save_dir, exist_ok=True)

    n_images = len(results)
    # Layout: 3 rows per image (original, GT, prediction + overlay)
    fig, axes = plt.subplots(n_images, 4, figsize=(16, 4 * n_images))
    if n_images == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle("SAM Segmentation Results on Synthetic Dataset", fontsize=16, fontweight="bold")

    col_titles = ["Original Image", "Ground Truth Mask", "SAM Prediction", "Overlay (Pred vs GT)"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight="bold")

    all_ious = []

    for i, res in enumerate(results):
        image = res["image"]
        gt_mask = res["gt_mask"]
        best_mask = res["pred_masks"][res["best_idx"]]
        iou = res["iou"]
        all_ious.append(iou)

        # Col 0: Original
        axes[i, 0].imshow(image)
        axes[i, 0].set_ylabel(res["desc"], fontsize=9)
        axes[i, 0].axis("off")

        # Col 1: Ground Truth
        axes[i, 1].imshow(gt_mask, cmap="gray")
        axes[i, 1].axis("off")

        # Col 2: SAM Prediction
        axes[i, 2].imshow(best_mask, cmap="gray")
        axes[i, 2].axis("off")

        # Col 3: Overlay: green=TruePositive, red=FalsePositive, blue=FalseNegative
        overlay = image.copy().astype(np.float32) / 255.0
        tp = np.logical_and(best_mask, gt_mask)          # True positive -> Green
        fp = np.logical_and(best_mask, ~gt_mask)          # False positive -> Red
        fn = np.logical_and(~best_mask, gt_mask)          # False negative -> Blue

        overlay[tp] = overlay[tp] * 0.3 + np.array([0.0, 1.0, 0.0]) * 0.7  # green
        overlay[fp] = overlay[fp] * 0.3 + np.array([1.0, 0.0, 0.0]) * 0.7  # red
        overlay[fn] = overlay[fn] * 0.3 + np.array([0.0, 0.0, 1.0]) * 0.7  # blue

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_xlabel(f"IoU = {iou:.4f}", fontsize=10, fontweight="bold")
        axes[i, 3].axis("off")

        # Save individual result
        cv2.imwrite(os.path.join(save_dir, f"img_{i:02d}_original.jpg"),
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(save_dir, f"img_{i:02d}_gt.png"), gt_mask)
        cv2.imwrite(os.path.join(save_dir, f"img_{i:02d}_pred.png"),
                    (best_mask.astype(np.uint8)) * 255)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dataset_results.png"), dpi=150, bbox_inches="tight")
    plt.show()

    mean_iou = np.mean(all_ious)
    print(f"\n{'='*60}")
    print(f"[INFO] Average IoU across dataset: {mean_iou:.4f}")
    print(f"[INFO] Per-image IoU: {[f'{x:.4f}' for x in all_ious]}")
    print(f"[INFO] Results saved to: {os.path.abspath(save_dir)}")
    print(f"{'='*60}")


def main():
    print("=" * 60)
    print("  SAM Dataset Segmentation Test")
    print(f"  Dataset: Synthetic ({DATASET_SIZE} images)")
    print("=" * 60)

    # 1. Generate dataset
    print("[INFO] Generating synthetic dataset...")
    dataset = generate_synthetic_dataset(DATASET_SIZE)
    print(f"[INFO] Generated {len(dataset)} images (256x256, 1-3 shapes each)")

    # 2. Load model
    predictor = load_model(DEFAULT_MODEL_PATH)

    # 3. Run SAM on dataset
    results = run_sam_on_dataset(predictor, dataset)

    # 4. Visualize
    visualize_results(results)

    print("\n[DONE] Test complete!")


if __name__ == "__main__":
    main()