#!/usr/bin/env python3
"""
Pothole Detection GUI Application for Video Files
Real-time detection with video input using ONNX model
"""

import tkinter as tk
from tkinter import ttk, filedialog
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
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorVideoGUI:
    """Pothole Detection GUI Application - Video Version"""
    
    def __init__(self, root, model_path='best_slim.onnx', video_path=None):
        self.root = root
        self.root.title("Pothole Detection - Video Mode")
        self.root.geometry("1100x750")
        
        # Model setup
        self.model_path = Path(model_path)
        self.confidence = 0.5  # Increased default threshold for better accuracy
        self.video_path = video_path
        
        # Video and detection state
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
            'current_count': 0,
            'total_frames': 0,
            'video_fps': 30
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
        
        # Initialize video if provided
        if self.video_path:
            self.open_video(self.video_path)
            self.start_detection()
    
    def setup_ui(self):
        """Setup GUI components"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Top control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # File selection
        file_frame = ttk.Frame(control_frame)
        file_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(file_frame, text="Video File:").pack(side=tk.LEFT, padx=5)
        self.file_label = ttk.Label(file_frame, text="No video selected", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        ttk.Button(file_frame, text="Open Video", command=self.select_video).pack(side=tk.LEFT, padx=5)
        
        # Button panel
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.start_btn = ttk.Button(button_frame, text="▶ Start", command=self.start_detection)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.pause_btn = ttk.Button(button_frame, text="⏸ Pause", command=self.toggle_pause)
        self.pause_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="🔄 Reset", command=self.reset_video).pack(side=tk.LEFT, padx=5)
        
        # Confidence control
        conf_frame = ttk.Frame(control_frame)
        conf_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.confidence_label = ttk.Label(conf_frame, text=f"Confidence: {self.confidence:.2f}")
        self.confidence_label.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(conf_frame, text="−", command=self.decrease_confidence, width=3).pack(side=tk.LEFT, padx=2)
        ttk.Button(conf_frame, text="+", command=self.increase_confidence, width=3).pack(side=tk.LEFT, padx=2)
        
        # Status label
        self.status_label = ttk.Label(control_frame, text="Status: Waiting for video...", foreground="blue")
        self.status_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(control_frame, mode='determinate', length=400)
        self.progress.pack(fill=tk.X, padx=5, pady=5)
        
        # Video display area
        display_frame = ttk.LabelFrame(main_frame, text="Video Stream", padding="5")
        display_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.canvas = tk.Canvas(display_frame, width=640, height=480, bg='gray20')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Bottom stats panel
        stats_frame = ttk.LabelFrame(main_frame, text="Statistics", padding="10")
        stats_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Create grid for stats
        stats_grid = ttk.Frame(stats_frame)
        stats_grid.pack(fill=tk.X)
        
        ttk.Label(stats_grid, text="FPS:").grid(row=0, column=0, padx=10, sticky=tk.W)
        self.fps_label = ttk.Label(stats_grid, text="0.0")
        self.fps_label.grid(row=0, column=1, padx=10, sticky=tk.W)
        
        ttk.Label(stats_grid, text="Frame:").grid(row=0, column=2, padx=10, sticky=tk.W)
        self.frame_label = ttk.Label(stats_grid, text="0")
        self.frame_label.grid(row=0, column=3, padx=10, sticky=tk.W)
        
        ttk.Label(stats_grid, text="Current:").grid(row=1, column=0, padx=10, sticky=tk.W)
        self.current_det_label = ttk.Label(stats_grid, text="0")
        self.current_det_label.grid(row=1, column=1, padx=10, sticky=tk.W)
        
        ttk.Label(stats_grid, text="Total:").grid(row=1, column=2, padx=10, sticky=tk.W)
        self.total_det_label = ttk.Label(stats_grid, text="0")
        self.total_det_label.grid(row=1, column=3, padx=10, sticky=tk.W)
        
        # Register close handler
        self.root.protocol("WM_DELETE_WINDOW", self.stop)
    
    def init_model(self):
        """Initialize ONNX model"""
        try:
            logger.info(f"Loading model: {self.model_path}")
            
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            
            # Create ONNX runtime session
            self.sess = ort.InferenceSession(str(self.model_path))
            
            # Get input/output info
            self.input_name = self.sess.get_inputs()[0].name
            self.input_shape = self.sess.get_inputs()[0].shape
            self.output_names = [output.name for output in self.sess.get_outputs()]
            
            logger.info(f"✓ Model loaded. Input shape: {self.input_shape}")
            
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:50]}", foreground="red")
            return False
    
    def select_video(self):
        """Open file dialog to select video"""
        try:
            file_types = (
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("MP4 files", "*.mp4"),
                ("AVI files", "*.avi"),
                ("All files", "*.*")
            )
            
            video_file = filedialog.askopenfilename(
                title="Select Video File",
                filetypes=file_types,
                initialdir="/home/rasukutty/Desktop/road_anamoly/SB"
            )
            
            if video_file:
                self.open_video(video_file)
        except Exception as e:
            logger.error(f"Error selecting video: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:50]}", foreground="red")
    
    def open_video(self, video_path):
        """Open video file"""
        try:
            # Close existing video
            if self.cap:
                self.cap.release()
            
            # Open new video
            self.cap = cv2.VideoCapture(video_path)
            
            if not self.cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            
            # Get video properties
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            self.stats['total_frames'] = total_frames
            self.stats['video_fps'] = fps if fps > 0 else 30
            
            # Update UI
            video_name = Path(video_path).name
            self.file_label.config(text=video_name, foreground="black")
            
            logger.info(f"✓ Video opened: {video_name} ({width}x{height} @ {fps:.1f}fps, {total_frames} frames)")
            self.status_label.config(text=f"Ready: {video_name} ({total_frames} frames)", foreground="green")
            
            return True
        
        except Exception as e:
            logger.error(f"Failed to open video: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:50]}", foreground="red")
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
            
            # Parse outputs - shape: [1, 5, 2100]
            # Where: batch_size=1, 5 values=[x, y, w, h, conf], 2100=num_detections
            # Note: x, y, w, h are in MODEL INPUT SPACE (320x320), need to scale to frame
            detections = []
            predictions = outputs[0]  # Shape: [1, 5, 2100]
            
            if predictions.ndim == 3:
                predictions = predictions[0]  # Shape: [5, 2100]
            
            img_h, img_w = frame.shape[:2]
            model_input_size = 320  # Model expects 320x320 input
            
            # Scaling factors from model input space to frame space
            scale_x = img_w / model_input_size
            scale_y = img_h / model_input_size
            
            # Iterate through all predictions (2100 potential detections)
            for i in range(predictions.shape[1]):
                pred = predictions[:, i]  # Get [x, y, w, h, conf]
                
                if len(pred) >= 5:
                    # Coordinates from model are absolute pixel positions in 320x320 space
                    x_center = float(pred[0]) * scale_x
                    y_center = float(pred[1]) * scale_y
                    width = float(pred[2]) * scale_x
                    height = float(pred[3]) * scale_y
                    conf = float(pred[4])
                    
                    # Filter by confidence threshold
                    if conf > self.confidence:
                        # Convert from center to corner coordinates
                        x1 = int(x_center - width/2)
                        y1 = int(y_center - height/2)
                        x2 = int(x_center + width/2)
                        y2 = int(y_center + height/2)
                        
                        # Clamp to frame bounds
                        x1 = max(0, min(x1, img_w))
                        y1 = max(0, min(y1, img_h))
                        x2 = max(0, min(x2, img_w))
                        y2 = max(0, min(y2, img_h))
                        
                        # Skip invalid boxes (too small or invalid coordinates)
                        if x2 > x1 and y2 > y1:
                            detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'conf': conf,
                                'class': 0,  # All detections are potholes
                                'class_name': 'Pothole'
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
        stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']}/{self.stats['total_frames']} | Detected: {self.stats['current_count']}"
        cv2.putText(output, stats_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.is_paused:
            cv2.putText(output, "PAUSED", (output.shape[1]//2-50, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return output
    
    def detection_loop(self):
        """Background thread for detection"""
        logger.info("Detection loop started")
        
        while self.is_running:
            if self.cap and self.cap.isOpened() and not self.is_paused:
                ret, frame = self.cap.read()
                
                if not ret:
                    # Video finished
                    logger.info(f"Video finished. Total detections: {self.stats['total_detections']}")
                    self.status_label.config(text="Status: Video finished", foreground="blue")
                    self.is_running = False
                    break
                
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
                
                # Update progress
                if self.stats['total_frames'] > 0:
                    progress = (self.stats['frame_count'] / self.stats['total_frames']) * 100
                    self.progress['value'] = progress
                
                # Log periodically
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame {self.stats['frame_count']}/{self.stats['total_frames']}: "
                              f"{len(detections)} detections, FPS: {self.stats['fps']:.1f}")
                
                # Frame delay to match video FPS
                frame_delay = 1.0 / max(self.stats['video_fps'], 30)
                time.sleep(frame_delay * 0.5)  # Slight adjustment for processing time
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
                self.fps_label.config(text=f"{self.stats['fps']:.1f}")
                self.frame_label.config(text=f"{self.stats['frame_count']}/{self.stats['total_frames']}")
                self.current_det_label.config(text=f"{self.stats['current_count']}")
                self.total_det_label.config(text=f"{self.stats['total_detections']}")
        
        # Schedule next update
        if self.is_running or self.current_frame is not None:
            self.root.after(33, self.update_display)  # ~30 FPS
    
    def start_detection(self):
        """Start detection"""
        if not self.cap or not self.cap.isOpened():
            self.status_label.config(text="ERROR: No video selected", foreground="red")
            return
        
        if not self.is_running:
            self.is_running = True
            self.is_paused = False
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()
            
            self.start_btn.config(state=tk.DISABLED)
            self.pause_btn.config(state=tk.NORMAL, text="⏸ Pause")
            self.status_label.config(text="Status: Running", foreground="green")
            logger.info("Detection started")
            
            # Start GUI update loop
            self.update_display()
    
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
    
    def reset_video(self):
        """Reset video to beginning"""
        if self.cap and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.stats['frame_count'] = 0
            self.stats['total_detections'] = 0
            self.progress['value'] = 0
            logger.info("Video reset to beginning")
    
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
    
    # Get video path from command line or use default
    video_path = None
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Try to find a video file
        default_videos = [
            '/home/rasukutty/Desktop/road_anamoly/SB/video.mp4',
            '/home/rasukutty/Desktop/road_anamoly/SB/video1.mp4',
            '/home/rasukutty/Desktop/road_anamoly/SB/video2.mp4'
        ]
        for video in default_videos:
            if Path(video).exists():
                video_path = video
                break
    
    # Create application
    try:
        app = PotholeDetectorVideoGUI(root, model_path='best_slim.onnx', video_path=video_path)
        root.mainloop()
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        root.destroy()


if __name__ == '__main__':
    main()
