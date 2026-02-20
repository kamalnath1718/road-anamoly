#!/usr/bin/env python3
"""
Train YOLOv8 with Albumentations-style augmentations tuned
for foggy and low-light conditions.

This script demonstrates passing an Albumentations `Compose`
object to `model.train(..., augmentations=...)` and includes
the `if __name__ == '__main__':` guard to avoid Windows
multiprocessing issues.
"""

import sys
from pathlib import Path

try:
    from ultralytics import YOLO
except Exception:
    print("Please install ultralytics in the active environment: pip install ultralytics")
    sys.exit(1)

try:
    import albumentations as A
except Exception:
    print("Please install albumentations: pip install albumentations")
    sys.exit(1)


def get_albumentations(hsv_v=0.4, blur_p=0.1, degrees=10, perspective_p=0.001):
    """Return an Albumentations Compose() matching the requested params.

    - `hsv_v` lowers brightness (RandomBrightnessContrast brightness_limit)
    - `blur_p` probability for Blur to simulate haze
    - `degrees` rotation limit for camera tilt
    - `perspective_p` tiny probability for Perspective to help distant potholes
    """
    # Convert hsv_v (fraction) to albumentations brightness limit range (negative to 0)
    brightness_limit = (-float(hsv_v), 0.0)

    aug = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=brightness_limit, contrast_limit=0.0, p=0.7),
        A.Blur(blur_limit=3, p=float(blur_p)),
        A.ShiftScaleRotate(shift_limit=0.0, scale_limit=0.0, rotate_limit=int(degrees), p=0.5),
        A.Perspective(scale=(0.05, 0.1), p=float(perspective_p)),
    ])

    return aug


def main():
    # Update these paths as needed
    MODEL_PATH = Path("best.pt")
    DATA_YAML = "data.yaml"  # change to your dataset yaml or path
    EPOCHS = 100

    if not MODEL_PATH.exists():
        print(f"Warning: model file {MODEL_PATH} not found. You can still train from a YAML/model string.")

    print("Loading model (this may download or build if needed)...")
    model = YOLO(str(MODEL_PATH))

    # Build Albumentations transforms with requested hyperparameters
    aug = get_albumentations(hsv_v=0.4, blur_p=0.1, degrees=10, perspective_p=0.001)

    print("Starting training with Albumentations-style augmentations:")
    print(aug)

    # Pass the Albumentations Compose object via the `augmentations` kwarg.
    # This keeps augmentation logic external and uses Albumentations API.
    model.train(data=DATA_YAML, epochs=EPOCHS, augmentations=aug)


if __name__ == '__main__':
    main()
