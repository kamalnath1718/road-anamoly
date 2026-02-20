#!/usr/bin/env python3
"""
Pothole Detection GUI - With Clear Error Messages and Video Fallback
Raspberry Pi 5 Camera Module Support
"""

import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import onnxruntime as ort
import threading
import logging
from pathlib import Path
from PIL import Image, ImageTk
from collections import deque
import time
import subprocess

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorGUI:
    """Pothole Detection GUI with smart camera handling"""
    
    def __init__(self, root, model_path='best_slim.onnx', camera_index=0):
        self.root = root
        self.root.title("Pothole Detection - Raspberry Pi 5")
        self.root.geometry("1100x800")
        
        self.model_path = Path(model_path)
        self.camera_index = camera_index
        self.confidence = 0.3
        
        self.cap = None
        self.is_running = False
        self.is_paused = False
        self.sess = None
        self.input_source = None  # "camera" or "video"
        
        self.current_frame = None
        self.detections = []
        self.stats = {
            'fps': 0.0,
            'frame_count': 0,
            'total_detections': 0,
            'current_count': 0
        }
        self.frame_times = deque(maxlen=30)
        
        self.class_names = {
            0: 'Pothole',
            1: 'Crack',
            2: 'Longitudinal Crack',
            3: 'Patch'
        }
        self.class_colors = {
            0: (0, 0, 255),
            1: (255, 0, 0),
            2: (0, 255, 0),
            3: (0, 255, 255)
        }
        
        self.frame_lock = threading.Lock()
        
        self.setup_ui()
        self.init_model()
        self.diagnose_camera()
        
        if self.cap and self.sess:
            self.is_running = True
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()
            self.update_display()
    
    def setup_ui(self):
        """Setup GUI"""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Status panel
        status_frame = ttk.LabelFrame(main_frame, text="System Status", padding="10", relief=tk.SUNKEN)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.status_text = tk.Text(status_frame, height=6, width=80, state=tk.DISABLED, font=("Courier", 9))
        self.status_text.pack(fill=tk.BOTH, expand=True)
        
        # Control frame
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)
        
        self.pause_btn = ttk.Button(button_frame, text="⏸ Pause", command=self.toggle_pause)
        self.pause_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="🎯 Confidence +", command=self.increase_confidence).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="🎯 Confidence -", command=self.decrease_confidence).pack(side=tk.LEFT, padx=2)
        
        self.confidence_label = ttk.Label(button_frame, text=f"Confidence: {self.confidence:.2f}", font=("Arial", 10, "bold"))
        self.confidence_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Button(button_frame, text="❌ Exit", command=self.stop).pack(side=tk.RIGHT, padx=5)
        
        # Display frame
        display_frame = ttk.LabelFrame(main_frame, text="Live Feed with Detections", padding="10")
        display_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.canvas = tk.Canvas(display_frame, bg='black', height=500)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Stats frame
        stats_frame = ttk.LabelFrame(main_frame, text="Statistics", padding="10")
        stats_frame.pack(fill=tk.X)
        
        stats_grid = ttk.Frame(stats_frame)
        stats_grid.pack(fill=tk.X)
        
        self.fps_label = ttk.Label(stats_grid, text="FPS: 0.0", font=("Arial", 12, "bold"))
        self.fps_label.pack(side=tk.LEFT, padx=20)
        
        self.frame_label = ttk.Label(stats_grid, text="Frames: 0", font=("Arial", 12, "bold"))
        self.frame_label.pack(side=tk.LEFT, padx=20)
        
        self.current_det_label = ttk.Label(stats_grid, text="Current: 0", font=("Arial", 12, "bold"), foreground="red")
        self.current_det_label.pack(side=tk.LEFT, padx=20)
        
        self.total_det_label = ttk.Label(stats_grid, text="Total: 0", font=("Arial", 12, "bold"), foreground="darkred")
        self.total_det_label.pack(side=tk.LEFT, padx=20)
    
    def log_status(self, message, level="INFO"):
        """Add message to status text box"""
        self.status_text.config(state=tk.NORMAL)
        self.status_text.insert(tk.END, f"[{level}] {message}\n")
        self.status_text.see(tk.END)
        self.status_text.config(state=tk.DISABLED)
        logger.log(logging.INFO if level == "INFO" else logging.ERROR, message)
    
    def init_model(self):
        """Initialize ONNX model"""
        self.log_status("Loading AI model...")
        self.root.update()
        
        try:
            if not self.model_path.exists():
                self.log_status(f"ERROR: Model not found at {self.model_path}", "ERROR")
                return False
            
            self.sess = ort.InferenceSession(str(self.model_path), providers=['CPUExecutionProvider'])
            self.input_name = self.sess.get_inputs()[0].name
            self.input_shape = self.sess.get_inputs()[0].shape
            self.output_names = [output.name for output in self.sess.get_outputs()]
            
            self.log_status("✓ AI Model loaded successfully (best_slim.onnx)")
            return True
        except Exception as e:
            self.log_status(f"ERROR loading model: {str(e)[:100]}", "ERROR")
            return False
    
    def diagnose_camera(self):
        """Diagnose camera issues and initialize input source"""
        self.log_status("\nDiagnosing camera...")
        self.root.update()
        
        # Check for /dev/video devices
        result = subprocess.run(['ls', '/dev/video*'], shell=True, capture_output=True, text=True)
        has_video_dev = bool(result.stdout.strip())
        
        if not has_video_dev:
            self.log_status("⚠ No /dev/video* devices found", "WARN")
        
        # Try to open camera
        logger.info(f"Attempting to open camera device {self.camera_index}...")
        self.log_status(f"Attempting to open camera device {self.camera_index}...")
        
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            self.log_status("✗ CAMERA ERROR: Cannot open device 0", "ERROR")
            self.show_camera_fix_dialog()
            self.use_video_fallback()
            return
        
        # Camera opened, but test if it can read frames
        ret, test_frame = self.cap.read()
        
        if ret and test_frame is not None and test_frame.size > 0:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.log_status(f"✓ Camera Ready: {width}x{height}")
            self.input_source = "camera"
        else:
            self.log_status("✗ CAMERA ERROR: Device opened but cannot read frames", "ERROR")
            self.log_status("   This means:", "WARN")
            self.log_status("   • Camera is NOT physically connected, OR", "WARN")
            self.log_status("   • Camera is DISABLED in raspi-config, OR", "WARN")
            self.log_status("   • Camera CSI cable is not seated properly", "WARN")
            self.cap.release()
            self.show_camera_fix_dialog()
            self.use_video_fallback()
    
    def show_camera_fix_dialog(self):
        """Show dialog with camera fix instructions"""
        fix_steps = """
CAMERA NOT DETECTED - HOW TO FIX:

1. ENABLE CAMERA IN RASPI-CONFIG:
   → Run: sudo raspi-config
   → Go to: Interface Options → Camera
   → Select: Enable
   → Exit and Reboot

2. CHECK PHYSICAL CONNECTION:
   → Power off the Raspberry Pi
   → Open camera CSI cable connector
   → Check camera ribbon is clean and straight
   → Reseat the cable firmly
   → Power on

3. VERIFY CAMERA WORKS:
   → Run: vcgencmd get_camera
   → Should show: supported=1 detected=1
   → If detected=0, check physical connection

4. TEST WITH COMMAND:
   → Run: libcamera-hello
   → Or: python3 -c "import cv2; cap=cv2.VideoCapture(0); print(cap.read())"
        """
        self.log_status(fix_steps, "HELP")
    
    def use_video_fallback(self):
        """Use video file for testing instead of camera"""
        self.log_status("\nUsing VIDEO FALLBACK for testing...")
        self.root.update()
        
        video_file = 'video2.mp4'
        if Path(video_file).exists():
            self.cap = cv2.VideoCapture(video_file)
            if self.cap.isOpened():
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.log_status(f"✓ Video loaded: {width}x{height}")
                self.log_status("   NOTE: This is TEST mode with video file")
                self.log_status("   For real camera, fix the issues above", "WARN")
                self.input_source = "video"
        else:
            self.log_status(f"ERROR: Video file not found: {video_file}", "ERROR")
    
    def preprocess(self, frame):
        """Preprocess frame for ONNX inference"""
        try:
            img_h, img_w = int(self.input_shape[2]), int(self.input_shape[3])
            img = cv2.resize(frame, (img_w, img_h))
            img = img.astype(np.float32) / 255.0
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = np.transpose(img, (2, 0, 1))
            img = np.expand_dims(img, 0)
            return img
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            return None
    
    def detect_potholes(self, frame):
        """Run YOLO detection on frame"""
        try:
            input_data = self.preprocess(frame)
            if input_data is None:
                return []
            
            outputs = self.sess.run(self.output_names, {self.input_name: input_data})
            detections = []
            predictions = outputs[0]
            
            if predictions.ndim == 3:
                predictions = predictions[0]
            
            img_h, img_w = frame.shape[:2]
            input_size = 320
            
            for i in range(predictions.shape[1]):
                conf = float(predictions[4, i])
                
                if conf > self.confidence:
                    x_center = float(predictions[0, i])
                    y_center = float(predictions[1, i])
                    width = float(predictions[2, i])
                    height = float(predictions[3, i])
                    
                    x1 = int((x_center - width/2) * img_w / input_size)
                    y1 = int((y_center - height/2) * img_h / input_size)
                    x2 = int((x_center + width/2) * img_w / input_size)
                    y2 = int((y_center + height/2) * img_h / input_size)
                    
                    x1 = max(0, min(x1, img_w))
                    y1 = max(0, min(y1, img_h))
                    x2 = max(0, min(x2, img_w))
                    y2 = max(0, min(y2, img_h))
                    
                    if x1 >= x2 or y1 >= y2:
                        continue
                    
                    class_id = 0
                    if predictions.shape[0] > 5:
                        class_probs = predictions[5:, i]
                        if len(class_probs) > 0:
                            class_id = int(np.argmax(class_probs))
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'conf': conf,
                        'class': class_id,
                        'class_name': self.class_names.get(class_id, 'Unknown')
                    })
            
            return detections
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []
    
    def draw_detections(self, frame, detections):
        """Draw detection boxes on frame"""
        output = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']
            class_name = det['class_name']
            class_id = det['class']
            color = self.class_colors.get(class_id, (0, 255, 0))
            
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            label = f"{class_name} {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(output, (x1, y1-label_size[1]-8), (x1+label_size[0]+4, y1), color, -1)
            cv2.putText(output, label, (x1+2, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw source info and stats
        source_text = f"[{self.input_source.upper()}] FPS: {self.stats['fps']:.1f}"
        cv2.putText(output, source_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.is_paused:
            cv2.putText(output, "PAUSED", (output.shape[1]//2-50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        
        return output
    
    def detection_loop(self):
        """Background detection thread"""
        logger.info("Detection loop started")
        
        while self.is_running:
            if self.cap and self.cap.isOpened() and not self.is_paused:
                ret, frame = self.cap.read()
                if not ret:
                    if self.input_source == "video":
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                    continue
                
                detections = self.detect_potholes(frame)
                output_frame = self.draw_detections(frame, detections)
                
                with self.frame_lock:
                    self.current_frame = output_frame
                    self.detections = detections
                    self.stats['frame_count'] += 1
                    self.stats['current_count'] = len(detections)
                    self.stats['total_detections'] += len(detections)
                    
                    self.frame_times.append(time.time())
                    if len(self.frame_times) > 1:
                        elapsed = self.frame_times[-1] - self.frame_times[0]
                        if elapsed > 0:
                            self.stats['fps'] = len(self.frame_times) / elapsed
            else:
                time.sleep(0.01)
    
    def update_display(self):
        """Update GUI with latest frame"""
        with self.frame_lock:
            if self.current_frame is not None:
                display_frame = cv2.resize(self.current_frame, (640, 480))
                display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(display_frame_rgb)
                photo = ImageTk.PhotoImage(pil_image)
                
                self.canvas.create_image(0, 0, image=photo, anchor=tk.NW)
                self.canvas.image = photo
                
                self.fps_label.config(text=f"FPS: {self.stats['fps']:.1f}")
                self.frame_label.config(text=f"Frames: {self.stats['frame_count']}")
                self.current_det_label.config(text=f"Current: {self.stats['current_count']}")
                self.total_det_label.config(text=f"Total: {self.stats['total_detections']}")
        
        if self.is_running:
            self.root.after(33, self.update_display)
    
    def toggle_pause(self):
        self.is_paused = not self.is_paused
        self.pause_btn.config(text="▶ Resume" if self.is_paused else "⏸ Pause")
    
    def increase_confidence(self):
        self.confidence = min(0.99, self.confidence + 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
    
    def decrease_confidence(self):
        self.confidence = max(0.10, self.confidence - 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
    
    def stop(self):
        self.is_running = False
        time.sleep(0.5)
        if self.cap:
            self.cap.release()
        self.root.quit()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = PotholeDetectorGUI(root)
    root.mainloop()
