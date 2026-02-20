# Pothole Detection GUI - Raspberry Pi 5 Setup Guide

## Overview
This is a real-time pothole detection application for Raspberry Pi 5 with camera module. The application displays live camera feed with bounding boxes around detected potholes and other road anomalies.

## Features
✓ **Live Camera Feed**: Real-time display of camera module video  
✓ **AI Detection**: ONNX-based YOLOv8 model for accurate pothole detection  
✓ **Bounding Boxes**: Visual marking of detected potholes with confidence scores  
✓ **GUI Interface**: User-friendly tkinter interface with controls  
✓ **Statistics**: Real-time FPS, frame count, and detection statistics  
✓ **Adjustable Confidence**: Change detection threshold on-the-fly  
✓ **Pause/Resume**: Freeze frame for analysis  

## Hardware Requirements
- **Raspberry Pi 5** (4GB+ RAM recommended)
- **Camera Module** (v2 or v3 compatible)
- **Display** (HDMI or SSH with X11 forwarding)
- **Good lighting** for optimal detection

## Prerequisites
1. **Raspberry Pi OS** (latest version)
2. **Python 3.8+**
3. **Camera module enabled** (use `raspi-config`)
4. **Model file**: `best_slim.onnx` (already in directory)

## Installation Steps

### 1. Update System
```bash
sudo apt-get update
sudo apt-get upgrade -y
```

### 2. Install System Dependencies
```bash
sudo apt-get install -y python3-pip python3-venv python3-dev
sudo apt-get install -y libmraa1 libmraa-dev libmraa-python3
sudo apt-get install -y libatlas-base-dev libjasper-dev libtiff5 libharfess0
```

### 3. Verify Camera Connection
```bash
# Check if camera is detected
libcamera-hello --version

# List all camera devices
ls -la /dev/video*
```

### 4. Install Python Dependencies
```bash
cd /home/rasukutty/Desktop/road_anamoly/SB

# Make startup script executable
chmod +x run_gui.sh

# Install requirements
pip install -r GUI_REQUIREMENTS.txt
```

### 5. Test Model File
```bash
# Verify model file exists
ls -lh best_slim.onnx

# Expected output: ~43MB file with .onnx extension
```

## Running the Application

### Option 1: Using Startup Script (Recommended)
```bash
cd /home/rasukutty/Desktop/road_anamoly/SB
bash run_gui.sh
```

### Option 2: Manual Startup
```bash
cd /home/rasukutty/Desktop/road_anamoly/SB
python3 pothole_gui.py
```

### Option 3: With Custom Camera (if using USB camera instead)
```bash
# Edit pothole_gui.py and change camera_index from 0 to 1 or higher
nano pothole_gui.py  # Find line: app = PotholeDetectorGUI(root, model_path='best_slim.onnx', camera_index=0)

python3 pothole_gui.py
```

## GUI Controls

### Main Window
- **Video Display Area**: Shows live camera feed with detection boxes
- **Detection Boxes**: Green boxes mark detected potholes (red boxes for cracks, etc.)
- **Confidence Score**: Displayed on each detection box

### Control Buttons
| Button | Function |
|--------|----------|
| ⏸ Pause | Pause/resume the detection |
| 🎯 Confidence + | Increase detection threshold (fewer detections) |
| 🎯 Confidence - | Decrease detection threshold (more detections) |
| ❌ Exit | Close the application |

### Status Information
- **FPS**: Frames per second (processing speed)
- **Frames**: Total number of frames processed
- **Current**: Number of detections in current frame
- **Total**: Total number of detections since start

## Performance Optimization

### For Better Real-Time Performance
1. **Close other applications** to free up system resources
2. **Reduce resolution** if FPS is low (edit camera initialization)
3. **Increase confidence threshold** to reduce processing load

### Camera Settings (in pothole_gui.py)
```python
# Default resolution: 640x480 @ 30 FPS
self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# For faster processing, reduce resolution:
self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
```

### Model Performance
- **best_slim.onnx**: Optimized for Raspberry Pi (lightweight)
- **Inference time**: ~100-200ms per frame at 320x320 input
- **Expected FPS**: 15-25 FPS on Raspberry Pi 5 depending on load

## Troubleshooting

### Camera Not Found
```bash
# Check camera devices
v4l2-ctl --list-devices

# If no devices found, reconnect camera module and reboot
sudo reboot
```

### Low FPS Performance
- Reduce model input size in `pothole_gui.py`
- Close background applications
- Ensure camera has good lighting
- Check CPU temperature: `vcgencmd measure_temp`

### OpenCV Display Issues
```bash
# If window doesn't appear, ensure X11 is configured
export DISPLAY=:0

# Or enable remote desktop connection
sudo raspi-config
# -> Interface Options -> VNC
```

### Memory Issues
```bash
# Check available memory
free -h

# Reduce buffer size (already done in code):
# self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# If still low, restart device:
sudo reboot
```

### Model Loading Errors
```bash
# Verify ONNX Runtime installation
python3 -c "import onnxruntime as ort; print(ort.__version__)"

# Verify model file is readable
file best_slim.onnx  # Should show: data

# Check file size (should be ~43MB)
ls -lh best_slim.onnx
```

## Detection Classes

The model detects 4 types of road anomalies:

| ID | Class | Color | RGB Value |
|----|-------|-------|-----------|
| 0 | **Pothole** | Red | (0, 0, 255) |
| 1 | **Crack** | Blue | (255, 0, 0) |
| 2 | **Longitudinal Crack** | Green | (0, 255, 0) |
| 3 | **Patch** | Yellow | (0, 255, 255) |

## Advanced Configuration

### Adjust Confidence Threshold in Code
Edit `pothole_gui.py`:
```python
# Line 37: Default confidence
self.confidence = 0.4  # Range: 0.0 to 1.0
```

### Change Model File
```python
# In main() function, change:
app = PotholeDetectorGUI(root, model_path='best_slim.onnx')
# To:
app = PotholeDetectorGUI(root, model_path='best.onnx')  # Larger, more accurate model
```

### Stream to Network (Optional)
If you want to view from another computer:
```bash
# Use VNC for remote display
vncserver :1 -geometry 1024x768 -depth 24 -dpi 96

# Then access from another machine:
vncviewer <raspberry_pi_ip>:1
```

## Performance Metrics

Expected performance on Raspberry Pi 5:

| Metric | Value |
|--------|-------|
| Resolution | 640x480 |
| FPS | 15-25 |
| Inference Time | 100-200ms |
| Memory Usage | ~300-400MB |
| CPU Usage | 60-80% |
| Model Size | 43MB |

## File Descriptions

| File | Purpose |
|------|---------|
| `pothole_gui.py` | Main GUI application (400 lines) |
| `run_gui.sh` | Automated startup script |
| `GUI_REQUIREMENTS.txt` | Python package dependencies |
| `best_slim.onnx` | Optimized YOLOv8 model (43MB) |
| `GUI_SETUP.md` | This documentation |

## Logging and Debugging

### Enable Verbose Logging
```bash
# Check logs in terminal output
# Application prints detailed logs during execution

# Redirect output to file:
python3 pothole_gui.py > pothole_detection.log 2>&1

# Monitor logs in real-time:
tail -f pothole_detection.log
```

## Common Use Cases

### Real-Time Road Inspection
1. Mount camera on vehicle
2. Start the GUI application
3. Drive over road section to monitor
4. Observe detections in real-time on display

### Stationary Monitoring
1. Fix camera to pole or structure
2. Start the GUI application
3. Keep display connected
4. Monitor for road damage reports

## Safety Notes
- Always mount camera securely
- Ensure adequate cooling for Raspberry Pi during extended use
- Monitor system temperature
- Use quality camera cable to avoid disconnections

## Additional Resources

### Model Information
- Based on YOLOv8 architecture
- Trained on road anomaly dataset
- Optimized with quantization for RPi 5
- Real-time inference capability

### Support
For issues or questions:
1. Check troubleshooting section
2. Review application logs
3. Verify hardware connections
4. Test with USB webcam as backup

## Next Steps
1. Run `bash run_gui.sh` to start the application
2. Adjust confidence threshold as needed
3. Monitor FPS and detection accuracy
4. Optimize for your specific use case

---
**Version**: 1.0  
**Created**: February 2026  
**Compatibility**: Raspberry Pi 5 with Camera Module v2/v3
