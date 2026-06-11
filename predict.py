"""
Run carry-back segmentation on a single image using the trained best model.

Usage:
    python predict.py path/to/image.jpg
    python predict.py path/to/image.jpg --conf 0.3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from utils import CONF_THRESHOLD, run_segmentation


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict carry-back segmentation on one image."
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to the input image (jpg, png, etc.)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=CONF_THRESHOLD,
        help=f"Confidence threshold (default: {CONF_THRESHOLD})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="runs/predict/output.jpg",
        help="Where to save the annotated output image",
    )
    return parser.parse_args()


def main() -> int:
    """Load best.pt, run inference, display and save results."""
    args = parse_args()

    image_path = Path(args.image)
    output_path = Path(args.output)

    try:
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        print(f"Running prediction on: {image_path}")
        result = run_segmentation(
            source=image_path,
            conf=args.conf,
            auto_save=True,
            output_path=output_path,
        )

        print(f"Saved annotated image to: {result.saved_path}")

        # Show original and segmented side by side
        combined = cv2.hconcat([result.original_bgr, result.annotated_bgr])
        window_name = "Carry-Back Segmentation (Original | Segmented)"
        cv2.imshow(window_name, combined)
        print("Showing result window — press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        print("\n" + "=" * 40)
        print(result.status_text(conf_threshold=args.conf))
        print("=" * 40)

        return 0

    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except cv2.error as exc:
        print(f"\n[ERROR] OpenCV error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Prediction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
