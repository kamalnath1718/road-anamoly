# YOLOv8 Training with Foggy & Low-Light Augmentations

This guide shows how to train your YOLOv8 pothole detection model with Albumentations-style augmentations tuned for **foggy and low-light conditions**.

## Overview

The `train.py` script:
- Uses **Albumentations** for preprocessing augmentations
- Includes hyperparameters optimized for challenging weather:
  - **hsv_v=0.4** → Randomly lowers brightness (low-light simulation)
  - **blur=0.1** → Simulates foggy haze
  - **degrees=10** → Handles camera tilt
  - **perspective=0.001** → Helps with distant potholes in fog
- Includes `if __name__ == '__main__':` guard to avoid Windows multiprocessing errors

## Setup

### 1. Install Dependencies

```powershell
. .\venv\Scripts\Activate.ps1
pip install ultralytics torch torchvision albumentations opencv-python
```

### 2. Prepare Your Dataset

Ensure you have a YOLOv8-compatible dataset with a `data.yaml` file:

```yaml
path: /path/to/dataset
train: images/train
val: images/val
test: images/test

nc: 4  # number of classes
names: ["Pothole", "Crack", "Longitudinal_Crack", "Patch"]
```

### 3. Update `train.py`

Edit these paths in `train.py` to match your setup:

```python
MODEL_PATH = Path("best.pt")          # or "yolov8n.pt" for nano model
DATA_YAML = "data.yaml"                # path to your dataset config
EPOCHS = 100                           # training epochs
```

## Usage

### Run Training

```powershell
. .\venv\Scripts\Activate.ps1
python train.py
```

### Expected Output

```
Loading model (this may download or build if needed)...
Starting training with Albumentations-style augmentations:
Compose([
  RandomBrightnessContrast(p=0.7, brightness_limit=(-0.4, 0.0), ...),
  Blur(p=0.1, blur_limit=(3, 3)),
  ShiftScaleRotate(p=0.5, rotate_limit=10, ...),
  Perspective(p=0.001, scale=(0.05, 0.1)),
], p=1.0, ...)

Ultralytics YOLOv8n training...
[epoch 1/100] loss: 1.234 ...
```

## Augmentation Details

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `hsv_v` | 0.4 | Brightness reduction for low-light simulation |
| `blur_p` | 0.1 | 10% chance of Gaussian blur (fog effect) |
| `degrees` | 10 | ±10° rotation for camera tilt robustness |
| `perspective_p` | 0.001 | 0.1% chance of perspective warp (distant objects) |

## Customization

To adjust augmentation intensity, modify `get_albumentations()` parameters:

```python
aug = get_albumentations(
    hsv_v=0.5,              # Stronger brightness reduction (0.0-1.0)
    blur_p=0.2,             # 20% chance of blur
    degrees=15,             # ±15° rotation
    perspective_p=0.005     # 0.5% perspective warp
)
```

## Windows Multiprocessing

The `if __name__ == '__main__':` guard prevents:
- "Pickling" errors on Windows
- Spawn-based interpreter issues
- Hanging training processes

**Always run with:** `python train.py` (not in an interactive shell)

## Monitoring Training

During training, Ultralytics creates a `runs/detect/train*/` folder with:
- `weights/best.pt` → Best model checkpoint
- `results.csv` → Training metrics
- `plots/` → Validation visualizations (PR curves, confusion matrix, etc.)

## Next Steps After Training

1. **Evaluate** the trained model:
   ```powershell
   python -c "from ultralytics import YOLO; m=YOLO('runs/detect/train/weights/best.pt'); m.val()"
   ```

2. **Infer** on new video:
   ```powershell
   . .\venv\Scripts\Activate.ps1
   yolo detect predict model=runs/detect/train/weights/best.pt source=video.mp4 conf=0.25
   ```

3. **Export** for deployment:
   ```powershell
   python -c "from ultralytics import YOLO; YOLO('runs/detect/train/weights/best.pt').export(format='onnx')"
   ```

## Troubleshooting

### "data.yaml not found"
Update `DATA_YAML` path in `train.py` or copy your `data.yaml` to `C:\SB\`.

### "CUDA out of memory"
Reduce batch size or image size in `train.py`:
```python
model.train(data=DATA_YAML, epochs=100, batch=8, imgsz=416, augmentations=aug)
```

### "Albumentations import error"
```powershell
pip install albumentations
```

## References

- [Ultralytics YOLOv8 Training](https://docs.ultralytics.com/modes/train/)
- [Albumentations Documentation](https://albumentations.ai/)
- [YOLOv8 Augmentations API](https://docs.ultralytics.com/guides/hyperparameter-tuning/#augmentation-space-details)
