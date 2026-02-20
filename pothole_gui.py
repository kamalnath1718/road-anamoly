#!/usr/bin/env python3
"""
Pothole Detection GUI Application for Raspberry Pi 5
Real-time detection with camera module using ONNX model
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
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorGUI:
    """Pothole Detection GUI Application"""
    
    def __init__(self, root, model_path='best_slim.onnx', camera_index=0):
        self.root = root
        self.root.title("Pothole Detection - Raspberry Pi 5")
        self.root.geometry("1000x700")
        
        # Model setup
        self.model_path = Path(model_path)
        self.confidence = 0.4
        self.camera_index = camera_index
        
        # Camera and detection state
        self.cap = None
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
            0: (0, 0, 255),        # Pothole - Red
            1: (255, 0, 0),         # Crack - Blue
            2: (0, 255, 0),         # Longitudinal Crack - Green
            3: (0, 255, 255)        # Patch - Yellow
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
        if self.cap and self.cap.isOpened():
            self.is_running = True
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()
            
            # Start GUI update loop
            self.update_display()
    
    def setup_ui(self):
        """Setup GUI components"""
        # Main frame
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
        
        ttk.Button(button_frame, text="❌ Exit", command=self.stop).pack(side=tk.RIGHT, padx=5)
        
        # Main display area
        display_frame = ttk.LabelFrame(main_frame, text="Live Camera Feed with Detections", padding="10")
        display_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Canvas for video
        self.canvas = tk.Canvas(display_frame, bg='black', height=500)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Stats panel
        stats_frame = ttk.LabelFrame(main_frame, text="Statistics", padding="10")
        stats_frame.pack(fill=tk.X)
        
        stats_grid = ttk.Frame(stats_frame)
        stats_grid.pack(fill=tk.X)
        
        # Create stat labels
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
        """Initialize camera"""
        try:
            logger.info(f"Opening camera device: {self.camera_index}")
            self.status_label.config(text="Status: Initializing camera...")
            self.root.update()
            
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                self.status_label.config(text="ERROR: Camera not available")
                return False
            
            # Set camera properties for best performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
            
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            
            logger.info(f"✓ Camera ready: {width}x{height} @ {fps}fps")
            self.status_label.config(text=f"Status: Camera ready ({width}x{height})")
            return True
        
        except Exception as e:
            logger.error(f"Failed to initialize camera: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:40]}")
            return False
    
    def preprocess(self, frame):
        """Preprocess frame for ONNX inference"""
        try:
            # Resize to model input shape
            img_h, img_w = int(self.input_shape[2]), int(self.input_shape[3])
            img = cv2.resize(frame, (img_w, img_h))
            
            # Normalize to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # CHW format
            img = np.transpose(img, (2, 0, 1))
            
            # Add batch dimension
            img = np.expand_dims(img, 0)
            
            return img
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            return None
    
    def detect_potholes(self, frame):
        """Run ONNX inference and extract detections"""
        try:
            # Preprocess
            input_data = self.preprocess(frame)
            if input_data is None:
                return []
            
            # Run inference
            outputs = self.sess.run(self.output_names, {self.input_name: input_data})
            
            # Parse outputs
            detections = []
            predictions = outputs[0]
            
            # Handle output shape variations
            if predictions.ndim == 3:
                predictions = predictions[0]
            
            img_h, img_w = frame.shape[:2]
            
            # Extract detections from predictions
            for i in range(predictions.shape[1]):
                pred = predictions[:, i]
                
                if len(pred) >= 5:
                    # YOLO format: x_center, y_center, width, height, conf, class_probs
                    x_center = float(pred[0])
                    y_center = float(pred[1])
                    width = float(pred[2])
                    height = float(pred[3])
                    conf = float(pred[4])
                    
                    if conf > self.confidence:
                        # Convert to pixel coordinates
                        x1 = int((x_center - width/2) * img_w)
                        y1 = int((y_center - height/2) * img_h)
                        x2 = int((x_center + width/2) * img_w)
                        y2 = int((y_center + height/2) * img_h)
                        
                        # Clamp to frame bounds
                        x1 = max(0, min(x1, img_w))
                        y1 = max(0, min(y1, img_h))
                        x2 = max(0, min(x2, img_w))
                        y2 = max(0, min(y2, img_h))
                        
                        # Get class info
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
        """Draw bounding boxes and labels on frame"""
        output = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']
            class_name = det['class_name']
            class_id = det['class']
            color = self.class_colors.get(class_id, (0, 255, 0))
            
            # Draw box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name} {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Label background
            cv2.rectangle(output, (x1, y1-label_size[1]-8), 
                         (x1+label_size[0]+4, y1), color, -1)
            
            # Label text
            cv2.putText(output, label, (x1+2, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw stats on frame
        stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']} | Detected: {self.stats['current_count']}"
        cv2.putText(output, stats_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.is_paused:
            cv2.putText(output, "PAUSED", (output.shape[1]//2-50, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return output
    
    def detection_loop(self):
        """Background thread for detection"""
        logger.info("Detection loop started")
        
        while self.is_running:
            if self.cap and self.cap.isOpened() and not self.is_paused:
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.warning("Failed to read frame")
                    continue
                
                # Run detection
                start_time = time.time()
                detections = self.detect_potholes(frame)
                process_time = time.time() - start_time
                
                # Draw detections
                output_frame = self.draw_detections(frame, detections)
                
                # Update stats
                with self.frame_lock:
                    self.current_frame = output_frame
                    self.detections = detections
                    self.stats['frame_count'] += 1
                    self.stats['current_count'] = len(detections)
                    self.stats['total_detections'] += len(detections)
                    
                    # Calculate FPS
                    self.frame_times.append(time.time())
                    if len(self.frame_times) > 1:
                        elapsed = self.frame_times[-1] - self.frame_times[0]
                        if elapsed > 0:
                            self.stats['fps'] = len(self.frame_times) / elapsed
                
                # Log periodically
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame {self.stats['frame_count']}: {len(detections)} detections, "
                              f"FPS: {self.stats['fps']:.1f}")
            else:
                time.sleep(0.01)
    
    def update_display(self):
        """Update GUI display with current frame"""
        with self.frame_lock:
            if self.current_frame is not None:
                # Resize frame for display
                display_frame = cv2.resize(self.current_frame, (640, 480))
                
                # Convert BGR to RGB for PIL
                display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                
                # Convert to PIL Image
                pil_image = Image.fromarray(display_frame_rgb)
                
                # Convert to PhotoImage
                photo = ImageTk.PhotoImage(pil_image)
                
                # Update canvas
                self.canvas.create_image(0, 0, image=photo, anchor=tk.NW)
                self.canvas.image = photo
                
                # Update stats labels
                self.fps_label.config(text=f"FPS: {self.stats['fps']:.1f}")
                self.frame_label.config(text=f"Frames: {self.stats['frame_count']}")
                self.current_det_label.config(text=f"Current: {self.stats['current_count']}")
                self.total_det_label.config(text=f"Total: {self.stats['total_detections']}")
        
        # Schedule next update
        if self.is_running:
            self.root.after(33, self.update_display)  # ~30 FPS
    
    def toggle_pause(self):
        """Toggle pause state"""
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.pause_btn.config(text="▶ Resume")
            self.status_label.config(text="Status: Paused")
        else:
            self.pause_btn.config(text="⏸ Pause")
            self.status_label.config(text="Status: Running")
        logger.info(f"Detection {'paused' if self.is_paused else 'resumed'}")
    
    def increase_confidence(self):
        """Increase confidence threshold"""
        self.confidence = min(0.99, self.confidence + 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
        logger.info(f"Confidence threshold increased to {self.confidence:.2f}")
    
    def decrease_confidence(self):
        """Decrease confidence threshold"""
        self.confidence = max(0.10, self.confidence - 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
        logger.info(f"Confidence threshold decreased to {self.confidence:.2f}")
    
    def stop(self):
        """Stop detection and close GUI"""
        logger.info("Stopping detection...")
        self.is_running = False
        
        if self.cap:
            self.cap.release()
        
        self.root.quit()
        self.root.destroy()


def main():
    """Main entry point"""
    # Create root window
    root = tk.Tk()
    
    # Set window icon and style
    root.resizable(True, True)
    
    # Create application
    try:
        app = PotholeDetectorGUI(root, model_path='best_slim.onnx', camera_index=0)
        root.mainloop()
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        root.destroy()


if __name__ == '__main__':
    main()
