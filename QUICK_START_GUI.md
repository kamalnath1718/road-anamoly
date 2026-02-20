# Pothole Detection GUI - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Prerequisites
✓ Raspberry Pi 5 with Camera Module (v2/v3)  
✓ Display connected (HDMI/SSH with X11)  
✓ Model file: `best_slim.onnx` (already in directory)  

---

## Option 1: Using picamera2 (Recommended for Pi 5)

**Best for**: Official Raspberry Pi Camera Module v3  
**Performance**: Better integration with native Pi camera APIs  

### Quick Setup
```bash
cd /home/rasukutty/Desktop/road_anamoly/SB

# Install dependencies
pip install -r GUI_REQUIREMENTS.txt
pip install picamera2

# Run the application
python3 pothole_gui_picamera2.py
```

---

## Option 2: Using OpenCV (Fallback)

**Best for**: USB cameras or compatibility issues  
**Performance**: More portable, works on any camera  

### Quick Setup
```bash
cd /home/rasukutty/Desktop/road_anamoly/SB

# Install dependencies
pip install -r GUI_REQUIREMENTS.txt

# Run the application (automated setup)
bash run_gui.sh

# Or manually:
python3 pothole_gui.py
```

---

## GUI Controls

| Control | Action |
|---------|--------|
| **⏸ Pause** | Pause/resume detection |
| **🎯 Confidence +/-** | Adjust sensitivity |
| **📸 Capture** | Save current frame |
| **❌ Exit** | Close application |

---

## What You'll See

✓ **Live camera feed** in the center  
✓ **Green/Red/Blue boxes** marking detected potholes  
✓ **Confidence scores** on each detection  
✓ **Real-time FPS** and statistics at bottom  

---

## Troubleshooting

### Camera Not Working
```bash
# Check if camera connected
vcgencmd get_camera

# Enable camera in Pi config
sudo raspi-config
# Interface Options → Camera → Enable
```

### Low Performance
1. Close other applications
2. Increase confidence threshold (⬆️ button)
3. Check system temperature: `vcgencmd measure_temp`

### Model Loading Error
```bash
# Verify model file
ls -lh best_slim.onnx  # Should be ~43MB

# Check ONNX Runtime
python3 -c "import onnxruntime; print('OK')"
```

---

## Next Steps

1. **Start Application**: Run one of the options above
2. **Adjust Settings**: Use confidence buttons to fine-tune
3. **Capture Images**: Use 📸 button to save frames
4. **Monitor Performance**: Watch FPS and frame count

---

## File Reference

| File | Use When |
|------|----------|
| `pothole_gui_picamera2.py` | Using official Pi Camera Module |
| `pothole_gui.py` | Using USB camera or need compatibility |
| `run_gui.sh` | Want automated setup |
| `best_slim.onnx` | The AI model (must keep!) |

---

## Performance Expectations

| Metric | Value |
|--------|-------|
| **Resolution** | 640x480 |
| **FPS** | 15-25 |
| **Latency** | 100-200ms |
| **Memory** | ~300-400MB |

---

**Ready?** Run one of the commands above! 🎯
