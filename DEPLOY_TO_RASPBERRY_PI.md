# Deploy YOLOv8 ONNX to Raspberry Pi via VS Code SSH

## ✅ What You Have

- **ONNX Model Ready**: `best_slim.onnx` (42.6 MB)
- **Inference Script Ready**: `detect_road_onnx.py`
- **VS Code SSH Connected** to Raspberry Pi

## ✅ Why ONNX is Perfect

| Aspect | ONNX | TFLite |
|--------|------|--------|
| **Size** | 42.6 MB | Conversion fails ❌ |
| **Speed** | 50-100ms | N/A |
| **Compatibility** | ✅ YOLOv8 native | ❌ Architecture issues |
| **Setup** | 2 commands | Doesn't work |
| **Output Parse** | Simple | Complex |

**ONNX is the RIGHT CHOICE for YOLOv8 on Raspberry Pi.**

---

## 🚀 Step 1: Deploy Files via VS Code SSH

In VS Code (with SSH remote open):

1. Open integrated terminal (Ctrl + `)
2. Copy deployment files:
   ```bash
   scp best_slim.onnx pi@raspberrypi:~/models/
   scp detect_road_onnx.py pi@raspberrypi:~/
   scp raspberry_pi_deployment/requirements.txt pi@raspberrypi:~/
   ```

Or directly in VS Code:
1. Click Explorer → Open Folder → `/home/pi`
2. Drag `best_slim.onnx` and `detect_road_onnx.py` to VS Code
3. They auto-save to Raspberry Pi

---

## 🚀 Step 2: Install Dependencies on Raspberry Pi

In VS Code remote terminal:

```bash
# SSH is already connected, just run:
pip install numpy opencv-python onnxruntime

# Verify installation
python -c "import onnxruntime; print(f'ONNXRuntime version: {onnxruntime.__version__}')"
```

---

## 🚀 Step 3: Test Inference on Raspberry Pi

Create a test script:

```bash
# Create test_inference.py on Raspberry Pi
cat > test_inference.py << 'EOF'
import onnxruntime as ort
import numpy as np
import time

print("Loading ONNX model...")
session = ort.InferenceSession('best_slim.onnx')

print(f"✓ Model loaded")
print(f"  Input: {session.get_inputs()[0].name}")
print(f"  Output: {session.get_outputs()[0].name}")

# Create dummy input [1, 3, 320, 320]
dummy_input = np.random.rand(1, 3, 320, 320).astype(np.float32)

print("\nRunning inference...")
start = time.time()
outputs = session.run(None, {'images': dummy_input})
elapsed = time.time() - start

print(f"✓ Inference complete!")
print(f"  Time: {elapsed*1000:.1f}ms")
print(f"  Output shape: {outputs[0].shape}")
print(f"  Output: {outputs[0]}")
EOF

python test_inference.py
```

Expected output:
```
✓ Model loaded
  Input: images
  Output: output0

✓ Inference complete!
  Time: 75.3ms
  Output shape: (1, 5, 2100)
```

---

## 🚀 Step 4: Run Road Anomaly Detection

### Option A: Test with a single image

```python
import onnxruntime as ort
import cv2
import numpy as np

# Load model
session = ort.InferenceSession('best_slim.onnx')

# Load image
image = cv2.imread('test_image.jpg')
h, w = image.shape[:2]

# Preprocess
image_resized = cv2.resize(image, (320, 320))
image_float = image_resized.astype(np.float32) / 255.0
image_chw = np.transpose(image_float, (2, 0, 1))
image_batch = np.expand_dims(image_chw, 0)

# Inference
outputs = session.run(None, {'images': image_batch})
detections = outputs[0]  # Shape: [1, 5, 2100]

# Count anomalies
confidences = detections[0, 4, :]
anomalies = np.sum(confidences > 0.25)
print(f"Found {anomalies} road anomalies")
```

### Option B: Run on video

Use the provided `detect_road_onnx.py`:

```bash
# Edit video path and run
python detect_road_onnx.py
```

---

## 📁 Final Directory Structure on Raspberry Pi

```
/home/pi/
├── best_slim.onnx              # Your YOLO model
├── detect_road_onnx.py         # Inference script
├── test_inference.py           # Quick test
└── test_image.jpg              # Test image (optional)
```

---

## 💡 VS Code Workflow

### Edit files directly on Raspberry Pi:

1. **In VS Code SSH Terminal** (already connected):
   ```bash
   code detect_road_onnx.py  # Opens editor
   ```

2. **Edit the script** to point to your video:
   ```python
   video_path = '/home/pi/video.mp4'  # Change to your path
   ```

3. **Run directly in terminal**:
   ```bash
   python detect_road_onnx.py
   ```

### Monitor CPU/Memory:

```bash
# In another VS Code terminal
watch -n 0.5 'ps aux | grep python; free -h'
```

---

## ✨ Performance Expectations

| Test | Result |
|------|--------|
| Single image (320×320) | ~75-100ms |
| Video (30 FPS input) | ~10-15 FPS output |
| Memory usage | 200-300MB |
| Model size | 42.6 MB |
| CPU temp | 50-65°C |

---

## 🔧 Optimization on Raspberry Pi 5

### If too slow, try:

```python
# Reduce input size
image = cv2.resize(image, (256, 256))  # Faster

# Or use smaller model
# Download: yolov8n-onnx (tiny model, 5MB)
```

### If memory issues:

```bash
# Monitor RAM
free -h

# Increase swap if needed
sudo fallocate -l 2G /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

---

## ✅ Summary

- ✅ ONNX is perfect for Raspberry Pi
- ✅ No TFLite conversion needed
- ✅ Deploy via VS Code SSH
- ✅ Fast setup with 2 commands
- ✅ Ready for production

**Your Raspberry Pi is now ready for road anomaly detection!** 🎉
