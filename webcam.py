"""
Real-time carry-back segmentation from a webcam using OpenCV + YOLOv11.

Usage:
    python webcam.py
    python webcam.py --camera 1

Press Q to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from utils import CONF_THRESHOLD, analyze_result, resolve_model_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Live webcam carry-back segmentation."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=CONF_THRESHOLD,
        help=f"Confidence threshold (default: {CONF_THRESHOLD})",
    )
    return parser.parse_args()


def draw_overlay(
    frame,
    detected: bool,
    confidence: float,
    fps: float,
) -> None:
    """Draw status text and FPS on the frame (in-place)."""
    status = "Carry-back: DETECTED" if detected else "Carry-back: NOT DETECTED"
    color = (0, 0, 255) if detected else (0, 255, 0)  # BGR: red if detected, green if not

    cv2.putText(
        frame,
        status,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Confidence: {confidence:.2%}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Press Q to quit",
        (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def main() -> int:
    """Open webcam, run segmentation each frame, show masks and FPS."""
    args = parse_args()

    cap = None

    try:
        model_path = resolve_model_path()
        print(f"Loading model: {model_path}")
        model = YOLO(str(model_path))

        # Open default or selected camera
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam (device index {args.camera}). "
                "Check that a camera is connected and not in use."
            )

        window_name = "Carry-Back Webcam (Q to quit)"
        prev_time = time.perf_counter()
        fps = 0.0

        print("Starting webcam. Press Q to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Failed to read frame from webcam.")

            # Run YOLO segmentation on the current frame
            results = model.predict(
                source=frame,
                conf=args.conf,
                verbose=False,
            )

            result = results[0]
            detected, confidence = analyze_result(result, conf_threshold=args.conf)

            # Draw segmentation masks and bounding boxes
            annotated = result.plot()

            # Smooth FPS (exponential moving average)
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - prev_time, 1e-6)
            fps = 0.9 * fps + 0.1 * instant_fps if fps > 0 else instant_fps
            prev_time = now

            draw_overlay(annotated, detected, confidence, fps)

            cv2.imshow(window_name, annotated)

            # Quit on Q or q
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

        return 0

    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Webcam failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
