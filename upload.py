"""
Image Upload Mode — web UI for carry-back segmentation.

Upload an image, run YOLOv11 segmentation, view original vs segmented output,
and see detection status + confidence. Output is saved automatically.

Usage:
    python upload.py
    python upload.py --port 7860
"""

from __future__ import annotations

import argparse
import sys

import gradio as gr

from utils import CONF_THRESHOLD, get_model, run_segmentation


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the upload app."""
    parser = argparse.ArgumentParser(
        description="Carry-back segmentation — image upload mode."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the web UI (default: 7860)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link",
    )
    return parser.parse_args()


def process_upload(image, conf: float):
    """
    Handle uploaded image: run segmentation and return UI outputs.

    Returns:
        (original_rgb, segmented_rgb, status_text)
    """
    if image is None:
        return None, None, "Please upload an image to begin."

    try:
        result = run_segmentation(image, conf=conf, auto_save=True)

        status = result.status_text(conf_threshold=conf)
        if result.saved_path:
            status = f"{status}\n\nSaved to: {result.saved_path}"

        return result.original_rgb, result.annotated_rgb, status

    except FileNotFoundError as exc:
        return None, None, f"Model not found.\n{exc}\n\nRun: python train.py"
    except Exception as exc:
        return None, None, f"Error: {exc}"


def build_app() -> gr.Blocks:
    """Build the Gradio upload interface."""
    with gr.Blocks(
        title="Carry-Back Segmentation",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown(
            """
            # Mining Haul Truck — Carry-Back Segmentation
            Upload an image to detect and segment carry-back material using **YOLOv11**.
            The segmented output is **saved automatically** to `runs/upload/`.
            """
        )

        with gr.Row():
            # Left column: upload + controls
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="numpy",
                    label="Upload Image",
                    sources=["upload", "clipboard"],
                )
                conf_slider = gr.Slider(
                    minimum=0.05,
                    maximum=0.95,
                    value=CONF_THRESHOLD,
                    step=0.05,
                    label="Confidence Threshold",
                )
                run_btn = gr.Button("Run Segmentation", variant="primary")

            # Right column: detection result text
            with gr.Column(scale=1):
                status_output = gr.Textbox(
                    label="Detection Result",
                    lines=6,
                    interactive=False,
                )

        gr.Markdown("### Results")

        with gr.Row():
            original_output = gr.Image(
                label="Original Image",
                type="numpy",
                interactive=False,
            )
            segmented_output = gr.Image(
                label="Segmented Output",
                type="numpy",
                interactive=False,
            )

        # Run when user clicks the button
        run_btn.click(
            fn=process_upload,
            inputs=[image_input, conf_slider],
            outputs=[original_output, segmented_output, status_output],
        )

        # Auto-run when a new image is uploaded
        image_input.change(
            fn=process_upload,
            inputs=[image_input, conf_slider],
            outputs=[original_output, segmented_output, status_output],
        )

        # Re-run if confidence slider changes (only when an image is loaded)
        conf_slider.release(
            fn=process_upload,
            inputs=[image_input, conf_slider],
            outputs=[original_output, segmented_output, status_output],
        )

    return app


def main() -> int:
    """Launch the image upload web app."""
    args = parse_args()

    try:
        print("Loading model...")
        get_model()
        print("Model ready.")

        app = build_app()
        app.launch(
            server_port=args.port,
            share=args.share,
            show_error=True,
        )
        return 0

    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Failed to start upload app: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
