#!/usr/bin/env python3
"""
Pothole Detection GUI Application for Raspberry Pi 5
Using picamera2 for native camera support with ONNX model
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
import sys

# Try to import picamera2 for native Raspberry Pi support
try:
    from picamera2 import Picamera2
    from picamera2.presets import FpsRange
    HAS_PICAMERA2 = True
except ImportError:
    HAS_PICAMERA2 = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorGUIPiCamera:
    """Pothole Detection GUI Application using picamera2"""
    
    def __init__(self, root, model_path='best_slim.onnx'):
        self.root = root
        self.root.title("Pothole Detection - Raspberry Pi 5 (picamera2)")
        self.root.geometry("1000x700")
        
        # Model setup
        self.model_path = Path(model_path)
        self.confidence = 0.4
        
        # Camera and detection state
        self.picam2 = None
        self.is_running = False
        self.is_paused = False
        self.sess = None
        
        # Detection data
        self.current_frame = None
        self.detections = []
        self.stats = {
            'fps': 0.0,
            'frame_count': 0,
            'total_detections': 0,
            'current_count': 0
        }
        self.frame_times = deque(maxlen=30)
        
        # Class info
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
        
        # Lock for thread safety
        self.frame_lock = threading.Lock()
        
        # Build GUI
        self.setup_ui()
        
        # Initialize model
        self.init_model()
        
        # Initialize camera
        self.init_camera()
        
        # Start detection thread
        if self.picam2:
            self.is_running = True
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()
            
            # Start GUI update loop
            self.update_display()
    
    def setup_ui(self):
        """Setup GUI components"""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Top control panel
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
        
        ttk.Button(button_frame, text="📸 Capture", command=self.capture_frame).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="❌ Exit", command=self.stop).pack(side=tk.RIGHT, padx=5)
        
        # Main display area
        display_frame = ttk.LabelFrame(main_frame, text="Live Camera Feed with Detections", padding="10")
        display_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.canvas = tk.Canvas(display_frame, bg='black', height=500)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Stats panel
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
            self.status_label.config(text="Status: Loading model...")
            self.root.update()
            
            if not self.model_path.exists():
                logger.error(f"Model file not found: {self.model_path}")
                self.status_label.config(text="ERROR: Model file not found")
                return False
            
            self.sess = ort.InferenceSession(
                str(self.model_path),
                providers=['CPUExecutionProvider']
            )
            
            self.input_name = self.sess.get_inputs()[0].name
            self.input_shape = self.sess.get_inputs()[0].shape
            self.output_names = [output.name for output in self.sess.get_outputs()]
            
            logger.info(f"✓ Model loaded. Input shape: {self.input_shape}")
            self.status_label.config(text="Status: Model loaded")
            return True
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:40]}")
            return False
    
    def init_camera(self):
        """Initialize picamera2"""
        try:
            if not HAS_PICAMERA2:
                logger.error("picamera2 not installed. Install with: pip install picamera2")
                self.status_label.config(text="ERROR: picamera2 not installed")
                return False
            
            logger.info("Initializing Raspberry Pi Camera Module v3")
            self.status_label.config(text="Status: Initializing camera...")
            self.root.update()
            
            # Create camera instance
            self.picam2 = Picamera2()
            
            # Configure camera for optimal detection
            config = self.picam2.create_preview_configuration(
                main={"size": (640, 480), "format": "RGB888"},
                controls={"FrameRate": 30}
            )
            self.picam2.configure(config)
            
            # Start camera
            self.picam2.start()
            
            logger.info(f"✓ Camera ready: 640x480 @ 30fps")
            self.status_label.config(text="Status: Camera ready (640x480)")
            return True
        
        except Exception as e:
            logger.error(f"Failed to initialize camera: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:40]}")
            return False
    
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
        """Run ONNX inference"""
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
        """Draw bounding boxes on frame"""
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
            
            cv2.rectangle(output, (x1, y1-label_size[1]-8), 
                         (x1+label_size[0]+4, y1), color, -1)
            
            cv2.putText(output, label, (x1+2, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']} | Detected: {self.stats['current_count']}"
        cv2.putText(output, stats_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.is_paused:
            cv2.putText(output, "PAUSED", (output.shape[1]//2-50, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return output
    
    def detection_loop(self):
        """Background detection thread"""
        logger.info("Detection loop started")
        
        while self.is_running:
            if self.picam2 and not self.is_paused:
                try:
                    # Capture frame from picamera2
                    frame = self.picam2.capture_array()
                    
                    # Convert RGB to BGR for OpenCV
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    
                    # Run detection
                    start_time = time.time()
                    detections = self.detect_potholes(frame_bgr)
                    process_time = time.time() - start_time
                    
                    # Draw detections
                    output_frame = self.draw_detections(frame_bgr, detections)
                    
                    # Update stats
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
                        logger.info(f"Frame {self.stats['frame_count']}: {len(detections)} detections, "
                                  f"FPS: {self.stats['fps']:.1f}")
                
                except Exception as e:
                    logger.error(f"Error in detection loop: {e}")
                    time.sleep(0.1)
            else:
                time.sleep(0.01)
    
    def update_display(self):
        """Update GUI display"""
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
        """Toggle pause"""
        self.is_paused = not self.is_paused
        state = "▶ Resume" if self.is_paused else "⏸ Pause"
        self.pause_btn.config(text=state)
        self.status_label.config(text=f"Status: {'Paused' if self.is_paused else 'Running'}")
        logger.info(f"Detection {'paused' if self.is_paused else 'resumed'}")
    
    def increase_confidence(self):
        """Increase confidence"""
        self.confidence = min(0.99, self.confidence + 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
        logger.info(f"Confidence: {self.confidence:.2f}")
    
    def decrease_confidence(self):
        """Decrease confidence"""
        self.confidence = max(0.10, self.confidence - 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
        logger.info(f"Confidence: {self.confidence:.2f}")
    
    def capture_frame(self):
        """Capture current frame"""
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.jpg"
            if self.current_frame is not None:
                cv2.imwrite(filename, self.current_frame)
                logger.info(f"Frame captured: {filename}")
                self.status_label.config(text=f"Captured: {filename}")
        except Exception as e:
            logger.error(f"Capture failed: {e}")
    
    def stop(self):
        """Stop application"""
        logger.info("Stopping detection...")
        self.is_running = False
        
        if self.picam2:
            self.picam2.stop()
        
        self.root.quit()
        self.root.destroy()


def main():
    """Main entry point"""
    if not HAS_PICAMERA2:
        print("ERROR: picamera2 is not installed")
        print("Install with: pip install picamera2")
        print("\nFalling back to OpenCV implementation...")
        print("Run: python3 pothole_gui.py")
        sys.exit(1)
    
    root = tk.Tk()
    
    try:
        app = PotholeDetectorGUIPiCamera(root, model_path='best_slim.onnx')
        root.mainloop()
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        root.destroy()


if __name__ == '__main__':
    main()
