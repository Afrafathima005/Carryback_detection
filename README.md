# Mining Haul Truck Carry-Back Segmentation (YOLOv11)

Simple first training project for **instance segmentation** of carry-back material on mining haul trucks, using [Ultralytics YOLO](https://docs.ultralytics.com/) and **YOLOv11**.

## Project structure

```
project/
│
├── train.py              # Train YOLOv11n-seg on your dataset
├── predict.py            # Run inference on one image (CLI)
├── upload.py             # Image upload web UI
├── webcam.py             # Live webcam segmentation
├── utils.py              # Shared paths and helpers
├── requirements.txt
├── README.md
├── data.yaml             # Dataset config (classes, paths)
│
├── train/                # Training images + YOLO labels
│   ├── images/
│   └── labels/
├── valid/                # Validation images + labels
│   ├── images/
│   └── labels/
├── test/                 # Optional test split (Roboflow export)
│
├── runs/                 # Training logs, plots, Ultralytics weights
├── models/               # best.pt copied here after training
└── dataset/              # Optional: move train/valid here later
```

Your Roboflow export already has `train/`, `valid/`, and `data.yaml` at the project root — that layout works as-is.

## Requirements

- Python 3.9+
- (Recommended) NVIDIA GPU with CUDA for faster training
- Webcam for `webcam.py`

## Installation

1. Open a terminal in this project folder.

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. On first run, `yolo11n-seg.pt` is downloaded automatically by Ultralytics.

## Dataset (`data.yaml`)

Paths are relative to the project root:

- `train/images` + `train/labels`
- `valid/images` + `valid/labels`

Classes:

- `CarryBack`
- `CarryBack-Detection`

## How to train

```bash
python train.py
```

Training settings:

| Setting    | Value           |
|-----------|-----------------|
| Model     | `yolo11n-seg.pt` |
| Epochs    | 50              |
| Image size| 640             |
| Config    | `data.yaml`     |

After training:

- Best weights: `runs/segment/carryback/weights/best.pt`
- Copy for inference: `models/best.pt`

Training curves and metrics are saved under `runs/segment/carryback/`.

## How to predict (single image)

```bash
python predict.py valid/images/YOUR_IMAGE.jpg
```

Optional:

```bash
python predict.py valid/images/YOUR_IMAGE.jpg --conf 0.3 --output runs/predict/my_result.jpg
```

The script will:

1. Load `models/best.pt`
2. Draw segmentation masks
3. Save an annotated image
4. Open a preview window
5. Print whether carry-back was **detected** and the **confidence** score

## Image upload mode (web UI)

Upload an image through the browser — no file path needed.

```bash
python upload.py
```

Then open the URL shown in the terminal (default: http://127.0.0.1:7860).

The app will:

1. Let you **upload an image**
2. Run **YOLOv11 segmentation**
3. Show **original** and **segmented** images side by side
4. Display **carry-back detected** or **no carry-back** with **confidence**
5. **Auto-save** the segmented output to `runs/upload/segmented_YYYYMMDD_HHMMSS.jpg`

Optional flags:

```bash
python upload.py --port 8080
python upload.py --share   # public link (requires internet)
```

Install Gradio if needed: `pip install gradio`

## How to run webcam

```bash
python webcam.py
```

Use another camera index if needed:

```bash
python webcam.py --camera 1
```

- Live masks and boxes are shown on each frame
- **FPS** and detection status are overlaid
- Press **Q** to quit

Train the model first (`python train.py`) so `models/best.pt` exists.

## Troubleshooting

| Problem | What to do |
|--------|------------|
| `data.yaml` / folders not found | Run commands from the project root; keep `train/` and `valid/` next to `data.yaml` |
| No GPU / slow training | Training still works on CPU; reduce epochs for a quick test |
| Webcam will not open | Close other apps using the camera; try `--camera 1` |
| `No trained model found` | Run `python train.py` first |

## License

Dataset terms are defined in your Roboflow export (`README.roboflow.txt`). Use the model according to your project and dataset license.
