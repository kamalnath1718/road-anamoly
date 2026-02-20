#!/usr/bin/env python3
"""
Pothole Detection GUI - Auto-detect camera, fallback to video
"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
import onnxruntime as ort
import threading
import logging
from pathlib import Path
from PIL import Image, ImageTk
from collections import deque
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorGUI:
    """Pothole Detection GUI - Camera or Video fallback"""
    
    def __init__(self, root, model_path='best_slim.onnx', camera_index=0):
        self.root = root
        self.root.title("Pothole Detection - Raspberry Pi 5")
        self.root.geometry("1000x700")
        
        self.model_path = Path(model_path)
        self.camera_index = camera_index
        self.confidence = 0.4
        
        self.cap = None
        self.is_running = False
        self.is_paused = False
        self.sess = None
        self.using_camera = False
        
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
        self.init_input()
        
        if self.cap and self.sess:
            self.is_running = True
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()
            self.update_display()
    
    def setup_ui(self):
        """Setup GUI"""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)
        
        self.pause_btn = ttk.Button(button_frame, text="⏸ Pause", command=self.toggle_pause)
        self.pause_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="🎯 Confidence +", command=self.increase_confidence).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="🎯 Confidence -", command=self.decrease_confidence).pack(side=tk.LEFT, padx=2)
        
        self.confidence_label = ttk.Label(button_frame, text=f"Confidence: {self.confidence:.2f}")
        self.confidence_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Button(button_frame, text="❌ Exit", command=self.stop).pack(side=tk.RIGHT, padx=5)
        
        display_frame = ttk.LabelFrame(main_frame, text="Live Feed with Detections", padding="10")
        display_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.canvas = tk.Canvas(display_frame, bg='black', height=500)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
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
        
        self.status_label = ttk.Label(stats_grid, text="Status: Initializing...", font=("Arial", 10))
        self.status_label.pack(side=tk.LEFT, padx=20)
    
    def init_model(self):
        """Initialize ONNX model"""
        try:
            logger.info(f"Loading model: {self.model_path}")
            self.status_label.config(text="Loading model...")
            self.root.update()
            
            if not self.model_path.exists():
                logger.error(f"Model not found: {self.model_path}")
                self.status_label.config(text="ERROR: Model not found")
                return False
            
            self.sess = ort.InferenceSession(str(self.model_path), providers=['CPUExecutionProvider'])
            self.input_name = self.sess.get_inputs()[0].name
            self.input_shape = self.sess.get_inputs()[0].shape
            self.output_names = [output.name for output in self.sess.get_outputs()]
            
            logger.info("✓ Model loaded")
            return True
        except Exception as e:
            logger.error(f"Model error: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:40]}")
            return False
    
    def init_input(self):
        """Initialize camera or fallback to video"""
        # Try camera first
        logger.info(f"Trying camera device {self.camera_index}...")
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if self.cap.isOpened():
            # Test if camera actually returns frames
            ret, test_frame = self.cap.read()
            if ret and test_frame is not None:
                self.using_camera = True
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                logger.info(f"✓ Camera ready: {width}x{height}")
                self.status_label.config(text=f"Status: Camera Ready ({width}x{height})", foreground="green")
                return True
            else:
                logger.warning("Camera found but cannot read frames")
                self.cap.release()
        
        # Fallback to video
        logger.info("Falling back to test video...")
        video_file = 'video2.mp4'
        if Path(video_file).exists():
            self.cap = cv2.VideoCapture(video_file)
            if self.cap.isOpened():
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                logger.info(f"✓ Video loaded: {width}x{height}")
                self.status_label.config(text=f"Status: Video Mode ({width}x{height})", foreground="blue")
                return True
        
        logger.error("No camera or video available")
        self.status_label.config(text="ERROR: No input source")
        return False
    
    def preprocess(self, frame):
        """Preprocess frame"""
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
        """Run detection"""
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
            
            for i in range(predictions.shape[1]):
                pred = predictions[:, i]
                if len(pred) >= 5:
                    x_center = float(pred[0])
                    y_center = float(pred[1])
                    width = float(pred[2])
                    height = float(pred[3])
                    conf = float(pred[4])
                    
                    if conf > self.confidence:
                        x1 = int((x_center - width/2) * img_w)
                        y1 = int((y_center - height/2) * img_h)
                        x2 = int((x_center + width/2) * img_w)
                        y2 = int((y_center + height/2) * img_h)
                        
                        x1 = max(0, min(x1, img_w))
                        y1 = max(0, min(y1, img_h))
                        x2 = max(0, min(x2, img_w))
                        y2 = max(0, min(y2, img_h))
                        
                        class_id = 0
                        if len(pred) > 5:
                            class_probs = pred[5:]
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
        """Draw boxes"""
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
        
        stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']} | Detected: {self.stats['current_count']}"
        cv2.putText(output, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.is_paused:
            cv2.putText(output, "PAUSED", (output.shape[1]//2-50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return output
    
    def detection_loop(self):
        """Detection thread"""
        logger.info("Detection loop started")
        
        while self.is_running:
            if self.cap and self.cap.isOpened() and not self.is_paused:
                ret, frame = self.cap.read()
                if not ret:
                    if not self.using_camera:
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
                
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame {self.stats['frame_count']}: {len(detections)} detections, FPS: {self.stats['fps']:.1f}")
            else:
                time.sleep(0.01)
    
    def update_display(self):
        """Update GUI"""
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
        if self.cap:
            self.cap.release()
        self.root.quit()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = PotholeDetectorGUI(root)
    root.mainloop()
