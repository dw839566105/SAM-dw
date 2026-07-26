"""
SAM (Segment Anything Model) Test Script
Model: ViT-H (sam_vit_h_4b8939.pth)
Usage: conda activate SAM && python test_sam.py [--image PATH]
"""

import argparse
import os
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry


# ======================== Default Config ========================
DEFAULT_MODEL_PATH = r"D:\DeepLearning\Models\SAM-ViT\sam_vit_h_4b8939.pth"
DEFAULT_MODEL_TYPE = "vit_h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_OUTPUT_DIR = "output"
# ================================================================


def create_test_image(size=512):
    """Create a test image with multiple geometric shapes"""
    img = np.ones((size, size, 3), dtype=np.uint8) * 240

    cv2.rectangle(img, (50, 50), (200, 180), (0, 0, 255), -1)      # red rect
    cv2.circle(img, (350, 120), 80, (0, 255, 0), -1)               # green circle
    pts = np.array([[250, 300], [180, 420], [320, 420]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (255, 0, 0))                           # blue triangle
    cv2.rectangle(img, (370, 300), (460, 400), (0, 255, 255), -1)  # yellow rect
    cv2.ellipse(img, (256, 256), (30, 15), 0, 0, 360, (0, 165, 255), -1)  # orange ellipse

    return img


def load_model(model_path):
    """Load SAM model"""
    print(f"[INFO] Model path: {model_path}")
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


def print_model_info(predictor):
    """Print model info"""
    model = predictor.model
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Total params: {total_params / 1e6:.1f}M")
    print(f"[INFO] Trainable params: {trainable_params / 1e6:.1f}M")
    print(f"[INFO] Image encoder input size: {model.image_encoder.img_size}")


def run_inference(predictor, image):
    """
    Run SAM inference:
    1) Set image for encoding
    2) Predict masks from point prompts
    """
    print(f"[INFO] Image size: {image.shape[1]}x{image.shape[0]}")

    t0 = time.time()
    predictor.set_image(image)
    print(f"[INFO] Image encoded in {time.time() - t0:.2f}s")

    h, w = image.shape[:2]

    point_coords = np.array([
        [w // 2, h // 2],
        [125, 115],
        [350, 120],
        [250, 360],
        [415, 350],
    ])
    point_labels = np.array([1, 1, 1, 1, 1])

    print("[INFO] Predicting with point prompts...")
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True,
    )

    print(f"[INFO] Generated {masks.shape[0]} masks, shape: {masks.shape}")
    for i, score in enumerate(scores):
        print(f"  - Mask {i}: score={score:.4f}")

    return masks, scores


def visualize_and_save(image, masks, scores, save_dir=DEFAULT_OUTPUT_DIR):
    """Visualize results with matplotlib and save to disk"""
    os.makedirs(save_dir, exist_ok=True)

    # Save input image
    cv2.imwrite(os.path.join(save_dir, "input.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    colors = [
        (1.0, 0.2, 0.2),   # red
        (0.2, 1.0, 0.2),   # green
        (0.2, 0.2, 1.0),   # blue
        (1.0, 1.0, 0.2),   # yellow
        (1.0, 0.2, 1.0),   # purple
    ]

    best_idx = np.argmax(scores)
    print(f"[INFO] Best mask: index={best_idx}, score={scores[best_idx]:.4f}")

    n_masks = masks.shape[0]

    # Build matplotlib figure
    fig, axes = plt.subplots(2, n_masks + 1, figsize=(4 * (n_masks + 1), 10))
    fig.suptitle("SAM Segmentation Results", fontsize=16, fontweight="bold")

    # Row 1, Col 0: original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original Image", fontsize=11)
    axes[0, 0].axis("off")

    # Row 2, Col 0: blank placeholder
    axes[1, 0].axis("off")

    for i in range(n_masks):
        mask = masks[i]
        score_str = f"{scores[i]:.4f}"
        color_bgr = tuple(int(c * 255) for c in colors[i % len(colors)][::-1])
        color_rgb = colors[i % len(colors)]
        is_best = (i == best_idx)

        # Save individual mask
        mask_vis = (mask.astype(np.uint8)) * 255
        cv2.imwrite(os.path.join(save_dir, f"mask_{i}_score_{score_str}.png"), mask_vis)

        # Overlay image for saving
        single_overlay = image.copy()
        color_255 = tuple(int(c * 255) for c in color_rgb)
        single_overlay[mask] = (single_overlay[mask] * 0.4 + np.array(color_255) * 0.6).astype(np.uint8)
        cv2.imwrite(os.path.join(save_dir, f"overlay_{i}.jpg"),
                    cv2.cvtColor(single_overlay, cv2.COLOR_RGB2BGR))

        # Contour image for saving
        contour_img = image.copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(contour_img, contours, -1, color_bgr, 2)
        cv2.imwrite(os.path.join(save_dir, f"contour_{i}.jpg"),
                    cv2.cvtColor(contour_img, cv2.COLOR_RGB2BGR))

        # --- Matplotlib Row 1: Mask overlay ---
        overlay_rgb = image.copy().astype(np.float32) / 255.0
        for c in range(3):
            overlay_rgb[:, :, c][mask] = overlay_rgb[:, :, c][mask] * 0.4 + color_rgb[c] * 0.6
        overlay_rgb = np.clip(overlay_rgb, 0, 1)

        title = f"Mask {i} | Score: {score_str}"
        if is_best:
            title += " [BEST]"

        axes[0, i + 1].imshow(overlay_rgb)
        axes[0, i + 1].set_title(title, fontsize=10, color="red" if is_best else "black")
        axes[0, i + 1].axis("off")

        # --- Matplotlib Row 2: Binary mask + contour ---
        display_mask = np.zeros_like(image, dtype=np.uint8)
        display_mask[mask] = tuple(int(c * 255) for c in color_rgb)
        axes[1, i + 1].imshow(display_mask)
        axes[1, i + 1].set_title(f"Mask {i} Binary", fontsize=10)
        axes[1, i + 1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "segmentation_result.png"), dpi=150, bbox_inches="tight")
    plt.show()

    print(f"[INFO] Results saved to: {os.path.abspath(save_dir)}")
    for f in sorted(os.listdir(save_dir)):
        fpath = os.path.join(save_dir, f)
        print(f"  - {f} ({os.path.getsize(fpath) / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="SAM Model Test Script")
    parser.add_argument("--image", type=str, default=None,
                        help="Input image path (default: auto-generated test image)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH,
                        help="SAM model checkpoint path")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Output directory")
    parser.add_argument("--size", type=int, default=512,
                        help="Test image size (default: 512)")
    args = parser.parse_args()

    print("=" * 60)
    print("  SAM (Segment Anything Model) Test")
    print("=" * 60)

    # 1. Load / create image
    if args.image:
        print(f"[INFO] Loading image: {args.image}")
        img_bgr = cv2.imread(args.image)
        if img_bgr is None:
            print(f"[ERROR] Cannot read image: {args.image}")
            sys.exit(1)
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        print("[INFO] Using auto-generated test image")
        image = create_test_image(size=args.size)

    # 2. Load model
    predictor = load_model(args.model)
    print_model_info(predictor)

    # 3. Inference
    masks, scores = run_inference(predictor, image)

    # 4. Visualize & save
    visualize_and_save(image, masks, scores, args.output)

    print("\n[DONE] Test complete!")


if __name__ == "__main__":
    main()
