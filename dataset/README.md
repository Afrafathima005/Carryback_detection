# Dataset folder (optional)

Your Roboflow export currently uses **`train/`** and **`valid/`** at the project root. That works with the provided `data.yaml` — you do not need to move anything to start training.

If you prefer everything under `dataset/`, move the folders like this:

```
dataset/
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```

Then update `data.yaml`:

```yaml
path: dataset
train: train/images
val: valid/images
```
