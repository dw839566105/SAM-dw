"""
Batch Automatic Segmentation Script
Uses SAM's SamAutomaticMaskGenerator for fully automatic segmentation
of all JPG images in a directory.

Usage: conda activate SAM && python batch_segment.py
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

# ======================== Config ========================
DEFAULT_MODEL_PATH = r"D:\DeepLearning\Models\SAM-ViT\sam_vit_h_4b8939.pth"
DEFAULT_MODEL_TYPE = "vit_h"
DEFAULT_INPUT_DIR = r"D:\DataSet\HK_20231226"
DEFAULT_OUTPUT_DIR = "hk_output"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Preset parameter profiles
#   强度 = 分割粒度: Fine→更多小对象  Coarse→只分割大对象
PRESETS = {
    "fine":   dict(points_per_side=32, pred_iou_thresh=0.78, stability_score_thresh=0.82, min_mask_region_area=50,  crop_n_layers=2),
    "medium": dict(points_per_side=16, pred_iou_thresh=0.86, stability_score_thresh=0.90, min_mask_region_area=100, crop_n_layers=1),
    "coarse": dict(points_per_side=8,  pred_iou_thresh=0.92, stability_score_thresh=0.94, min_mask_region_area=500, crop_n_layers=0),
}
# ========================================================


def load_model_and_generator(model_path, params):
    """Load SAM model and create automatic mask generator"""
    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Generator params: {params}")

    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    print("[INFO] Loading SAM model...")
    t0 = time.time()
    sam = sam_model_registry[DEFAULT_MODEL_TYPE](checkpoint=model_path)
    sam.to(device=DEVICE)

    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=params["points_per_side"],
        pred_iou_thresh=params["pred_iou_thresh"],
        stability_score_thresh=params["stability_score_thresh"],
        crop_n_layers=params["crop_n_layers"],
        crop_n_points_downscale_factor=2,
        min_mask_region_area=params["min_mask_region_area"],
    )
    print(f"[INFO] Model loaded in {time.time() - t0:.2f}s")
    return sam, mask_generator


def segment_image(mask_generator, image_rgb):
    """Run automatic segmentation on a single image"""
    t0 = time.time()
    masks = mask_generator.generate(image_rgb)
    elapsed = time.time() - t0

    # Sort masks by area (largest first)
    masks = sorted(masks, key=lambda m: m["area"], reverse=True)

    print(f"  -> Found {len(masks)} objects in {elapsed:.2f}s")
    for i, m in enumerate(masks[:5]):
        print(f"     Mask {i}: area={m['area']:.0f}, score={m['predicted_iou']:.3f}, "
              f"stability={m['stability_score']:.3f}")
    if len(masks) > 5:
        print(f"     ... and {len(masks) - 5} more")

    return masks


def visualize_and_save(image_rgb, masks, filename, save_dir, show_plot=False):
    """Create visualization and save all outputs"""
    base_name = Path(filename).stem
    os.makedirs(save_dir, exist_ok=True)

    n_masks = len(masks)
    if n_masks == 0:
        print(f"  [SKIP] No objects detected in {filename}")
        return

    # Choose random colors for visualization
    rng = np.random.RandomState(42)
    colors = rng.randint(0, 255, (max(n_masks, 1), 3))

    # --- 1) Create overlay image (all masks with random colors) ---
    overlay_all = image_rgb.copy()
    sorted_masks = sorted(masks, key=lambda m: m["area"], reverse=True)
    for i, ann in enumerate(sorted_masks):
        mask = ann["segmentation"]
        color = colors[i % len(colors)]
        overlay_all[mask] = (overlay_all[mask] * 0.35 + color * 0.65).astype(np.uint8)
    cv2.imwrite(os.path.join(save_dir, f"{base_name}_overlay.jpg"),
                cv2.cvtColor(overlay_all, cv2.COLOR_RGB2BGR))

    # --- 2) Save each individual mask ---
    mask_dir = os.path.join(save_dir, f"{base_name}_masks")
    os.makedirs(mask_dir, exist_ok=True)
    for i, ann in enumerate(sorted_masks):
        mask_img = (ann["segmentation"].astype(np.uint8)) * 255
        cv2.imwrite(os.path.join(mask_dir, f"mask_{i:03d}.png"), mask_img)

    # --- 3) Save annotation JSON-like summary ---
    summary_path = os.path.join(save_dir, f"{base_name}_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"File: {filename}\n")
        f.write(f"Total objects: {n_masks}\n")
        f.write(f"Image size: {image_rgb.shape[1]}x{image_rgb.shape[0]}\n\n")
        f.write(f"{'#':>4} {'area':>10} {'bbox':>24} {'iou_score':>10} {'stability':>10}\n")
        f.write("-" * 70 + "\n")
        for i, ann in enumerate(sorted_masks):
            x, y, w, h = ann["bbox"]
            f.write(f"{i:>4} {ann['area']:>10.0f} "
                    f"({x:>4},{y:>4},{w:>4},{h:>4}) "
                    f"{ann['predicted_iou']:>10.3f} {ann['stability_score']:>10.3f}\n")

    # --- 4) Matplotlib visualization (save only, no blocking) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Automatic Segmentation: {filename}", fontsize=14, fontweight="bold")

    # Original
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title(f"Original ({n_masks} objects)", fontsize=11)
    axes[0, 0].axis("off")

    # Overlay all masks
    axes[0, 1].imshow(overlay_all)
    axes[0, 1].set_title("All Masks Overlay", fontsize=11)
    axes[0, 1].axis("off")

    # Top-3 largest masks
    combined = np.zeros_like(image_rgb)
    for i, ann in enumerate(sorted_masks[:3]):
        mask = ann["segmentation"]
        color = colors[i % len(colors)]
        combined[mask] = color
    axes[1, 0].imshow(combined)
    axes[1, 0].set_title("Top-3 Largest Masks", fontsize=11)
    axes[1, 0].axis("off")

    # Area distribution bar
    areas = [m["area"] for m in sorted_masks[:20]]
    axes[1, 1].bar(range(len(areas)), areas, color="steelblue", edgecolor="white")
    axes[1, 1].set_title("Top-20 Object Areas", fontsize=11)
    axes[1, 1].set_xlabel("Mask Index")
    axes[1, 1].set_ylabel("Area (pixels)")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{base_name}_viz.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Save original (resized if too large for display)
    cv2.imwrite(os.path.join(save_dir, f"{base_name}_original.jpg"),
                cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))

    print(f"  -> Saved to {save_dir}/{base_name}_*")


def main():
    parser = argparse.ArgumentParser(
        description="Batch Automatic Segmentation with SAM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Segmentation intensity presets:
  fine   - High detail, many small objects, slowest
  medium - Balanced (default)
  coarse - Only large/confident objects, fastest

Or override individual params (applied after preset):
  --points-per-side 32 --iou-thresh 0.78 --stability-thresh 0.82 --min-area 50 --crop-layers 2
        """,
    )
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT_DIR,
                        help=f"Input directory (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH,
                        help="SAM model path")
    parser.add_argument("--max-images", type=int, default=0,
                        help="Max images to process (0 = all)")
    parser.add_argument("--preset", type=str, choices=["fine", "medium", "coarse"], default="medium",
                        help="Segmentation intensity preset (default: medium)")

    # Individual parameter overrides
    parser.add_argument("--points-per-side", type=int, default=None,
                        help="Number of points per side in grid (32=fine, 16=medium, 8=coarse)")
    parser.add_argument("--iou-thresh", type=float, default=None,
                        help="IoU threshold to filter low-quality masks (0.0-1.0)")
    parser.add_argument("--stability-thresh", type=float, default=None,
                        help="Stability score threshold (0.0-1.0)")
    parser.add_argument("--min-area", type=int, default=None,
                        help="Minimum mask region area in pixels")
    parser.add_argument("--crop-layers", type=int, default=None,
                        help="Crop layers for multi-scale (0-2, more=slower)")
    args = parser.parse_args()

    # Build generator params from preset + overrides
    params = PRESETS[args.preset].copy()
    overrides = {}
    if args.points_per_side is not None:
        overrides["points_per_side"] = args.points_per_side
    if args.iou_thresh is not None:
        overrides["pred_iou_thresh"] = args.iou_thresh
    if args.stability_thresh is not None:
        overrides["stability_score_thresh"] = args.stability_thresh
    if args.min_area is not None:
        overrides["min_mask_region_area"] = args.min_area
    if args.crop_layers is not None:
        overrides["crop_n_layers"] = args.crop_layers
    params.update(overrides)

    print(f"[INFO] Preset: {args.preset}")
    if overrides:
        print(f"[INFO] Custom overrides: {overrides}")

    # Collect JPG files
    jpg_files = sorted(glob.glob(os.path.join(args.input, "*.jpg"))) + \
                sorted(glob.glob(os.path.join(args.input, "*.JPG"))) + \
                sorted(glob.glob(os.path.join(args.input, "*.jpeg"))) + \
                sorted(glob.glob(os.path.join(args.input, "*.JPEG")))

    # Remove duplicates and sort
    jpg_files = sorted(set(jpg_files))

    if not jpg_files:
        print(f"[ERROR] No JPG files found in {args.input}")
        sys.exit(1)

    total = len(jpg_files)
    if args.max_images > 0:
        jpg_files = jpg_files[:args.max_images]
        print(f"[INFO] Processing {len(jpg_files)} / {total} images")
    else:
        print(f"[INFO] Processing all {total} images")

    # Load model
    sam, mask_generator = load_model_and_generator(args.model, params)

    print("=" * 60)
    print(f"  Batch Segmentation Started")
    print(f"  Input:  {args.input}")
    print(f"  Output: {args.output}")
    print("=" * 60)

    total_start = time.time()
    success = 0

    for idx, jpg_path in enumerate(jpg_files):
        filename = os.path.basename(jpg_path)
        print(f"\n[{idx+1}/{len(jpg_files)}] {filename}")

        try:
            img_bgr = cv2.imread(jpg_path)
            if img_bgr is None:
                print(f"  [ERROR] Cannot read image")
                continue

            image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            print(f"  Image size: {image_rgb.shape[1]}x{image_rgb.shape[0]}")

            masks = segment_image(mask_generator, image_rgb)

            visualize_and_save(image_rgb, masks, filename, args.output)

            success += 1

        except Exception as e:
            print(f"  [ERROR] {e}")

    elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"  Complete! {success}/{len(jpg_files)} images processed in {elapsed:.1f}s")
    print(f"  Results saved to: {os.path.abspath(args.output)}")
    print("=" * 60)


if __name__ == "__main__":
    main()