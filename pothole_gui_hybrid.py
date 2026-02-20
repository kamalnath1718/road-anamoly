#!/usr/bin/env python3
"""
Pothole Detection GUI Application - Hybrid Mode (Camera + Video Fallback)
Real-time detection with automatic fallback from camera to video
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

# Try to import picamera2 for Raspberry Pi native camera support
try:
    from picamera2 import Picamera2
    HAS_PICAMERA2 = True
except ImportError:
    HAS_PICAMERA2 = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorHybridGUI:
    """Pothole Detection GUI - Camera with Video Fallback"""
    
    def __init__(self, root, model_path='best_slim.onnx', fallback_video='video2.mp4'):
        self.root = root
        self.root.title("Pothole Detection - Hybrid Mode (Camera/Video)")
        self.root.geometry("1100x750")
        
        # Model setup
        self.model_path = Path(model_path)
        self.confidence = 0.5
        self.fallback_video = fallback_video
        
        # Camera/Video and detection state
        self.cap = None  # For video files (cv2.VideoCapture)
        self.picam2 = None  # For Raspberry Pi camera (picamera2)
        self.is_running = False
        self.is_paused = False
        self.sess = None
        self.input_source = "camera"  # "camera" or "video"
        
        # Detection data
        self.current_frame = None
        self.detections = []
        self.stats = {
            'fps': 0.0,
            'frame_count': 0,
            'total_detections': 0,
            'current_count': 0,
            'total_frames': 0,
            'video_fps': 30,
            'source': 'Camera'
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
        
        # Try to initialize camera, fallback to video if needed
        if not self.init_camera():
            logger.warning("Camera initialization failed, using video fallback...")
            self.init_video(self.fallback_video)
        
        # Start detection
        self.start_detection()
    
    def setup_ui(self):
        """Setup GUI components"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Top control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Source label
        source_frame = ttk.Frame(control_frame)
        source_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(source_frame, text="Source:").pack(side=tk.LEFT, padx=5)
        self.source_label = ttk.Label(source_frame, text="Initializing...", foreground="blue", font=('Arial', 10, 'bold'))
        self.source_label.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        # File selection (for video mode)
        file_frame = ttk.Frame(control_frame)
        file_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(file_frame, text="Video File:").pack(side=tk.LEFT, padx=5)
        self.file_label = ttk.Label(file_frame, text="Using camera (live)", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        ttk.Button(file_frame, text="Open Video", command=self.select_video).pack(side=tk.LEFT, padx=5)
        
        # Button panel
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.start_btn = ttk.Button(button_frame, text="▶ Start", command=self.start_detection, state=tk.DISABLED)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.pause_btn = ttk.Button(button_frame, text="⏸ Pause", command=self.toggle_pause, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, padx=5)
        
        self.reset_btn = ttk.Button(button_frame, text="🔄 Reset", command=self.reset_source, state=tk.DISABLED)
        self.reset_btn.pack(side=tk.LEFT, padx=5)
        
        # Confidence control
        conf_frame = ttk.Frame(control_frame)
        conf_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.confidence_label = ttk.Label(conf_frame, text=f"Confidence: {self.confidence:.2f}")
        self.confidence_label.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(conf_frame, text="−", command=self.decrease_confidence, width=3).pack(side=tk.LEFT, padx=2)
        ttk.Button(conf_frame, text="+", command=self.increase_confidence, width=3).pack(side=tk.LEFT, padx=2)
        
        # Status label
        self.status_label = ttk.Label(control_frame, text="Status: Initializing...", foreground="blue")
        self.status_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Progress bar (for video mode)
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
    
    def init_camera(self):
        """Try to initialize camera using picamera2 (Raspberry Pi native)"""
        try:
            if not HAS_PICAMERA2:
                logger.warning("picamera2 not available, attempting OpenCV fallback...")
                return self.init_camera_opencv()
            
            logger.info("Attempting to initialize camera with picamera2...")
            
            # Initialize picamera2
            self.picam2 = Picamera2()
            config = self.picam2.create_preview_configuration()
            self.picam2.configure(config)
            self.picam2.start()
            
            # Get camera properties
            width = config["main"]["size"][0]
            height = config["main"]["size"][1]
            fps = 30  # Default for preview mode
            
            self.input_source = "camera"
            self.stats['source'] = 'Camera (picamera2)'
            self.stats['total_frames'] = 0
            self.stats['video_fps'] = fps
            
            logger.info(f"✓ Camera ready: {width}x{height} @ {fps:.1f}fps (picamera2)")
            self.source_label.config(text=f"Camera: {width}x{height} @ {fps:.1f}fps (picamera2)", foreground="green")
            self.status_label.config(text="Status: Camera ready (picamera2)", foreground="green")
            
            return True
        
        except Exception as e:
            logger.error(f"picamera2 initialization failed: {e}")
            logger.info("Falling back to OpenCV camera...")
            self.picam2 = None
            return self.init_camera_opencv()
    
    def init_camera_opencv(self):
        """Fallback: Initialize camera using OpenCV (may not work on Raspberry Pi 5)"""
        try:
            logger.info("Attempting to initialize camera with OpenCV...")
            
            # Try camera index 0 (default)
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                logger.warning("Camera 0 not available, trying alternative indices...")
                for idx in [1, 2, 3]:
                    cap = cv2.VideoCapture(idx)
                    if cap.isOpened():
                        logger.info(f"✓ Camera found at index {idx}")
                        break
                else:
                    return False
            
            # Get camera properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            if fps <= 0:
                fps = 30  # Default FPS if not available
            
            self.cap = cap
            self.input_source = "camera"
            self.stats['source'] = 'Camera (OpenCV)'
            self.stats['total_frames'] = 0
            self.stats['video_fps'] = fps
            
            logger.info(f"✓ Camera ready: {width}x{height} @ {fps:.1f}fps (OpenCV)")
            self.source_label.config(text=f"Camera: {width}x{height} @ {fps:.1f}fps (OpenCV)", foreground="green")
            self.status_label.config(text="Status: Camera ready (OpenCV)", foreground="green")
            
            return True
        
        except Exception as e:
            logger.error(f"OpenCV camera initialization failed: {e}")
            self.source_label.config(text=f"Camera failed: {str(e)[:40]}", foreground="red")
            return False
    
    def init_video(self, video_path):
        """Initialize video file"""
        try:
            # Close existing source
            if self.cap:
                self.cap.release()
            
            logger.info(f"Opening video: {video_path}")
            
            # Open video
            self.cap = cv2.VideoCapture(video_path)
            
            if not self.cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            
            # Get video properties
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            self.input_source = "video"
            self.stats['source'] = 'Video'
            self.stats['total_frames'] = total_frames
            self.stats['video_fps'] = fps if fps > 0 else 30
            
            # Update UI
            video_name = Path(video_path).name
            self.file_label.config(text=video_name, foreground="black")
            self.source_label.config(text=f"Video: {video_name} ({total_frames} frames)", foreground="orange")
            
            logger.info(f"✓ Video opened: {video_name} ({width}x{height} @ {fps:.1f}fps, {total_frames} frames)")
            self.status_label.config(text=f"Ready: {video_name}", foreground="green")
            
            return True
        
        except Exception as e:
            logger.error(f"Failed to open video: {e}")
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
                self.init_video(video_file)
        except Exception as e:
            logger.error(f"Error selecting video: {e}")
            self.status_label.config(text=f"ERROR: {str(e)[:50]}", foreground="red")
    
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
                                'class': 0,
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
        if self.input_source == "camera":
            stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']} | Detected: {self.stats['current_count']}"
        else:
            stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']}/{self.stats['total_frames']} | Detected: {self.stats['current_count']}"
        
        cv2.putText(output, stats_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.is_paused:
            cv2.putText(output, "PAUSED", (output.shape[1]//2-50, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return output
    
    def detection_loop(self):
        """Background thread for detection"""
        logger.info(f"Detection loop started ({self.stats['source']})")
        
        frame_read_failures = 0
        max_failures_before_fallback = 5
        
        while self.is_running:
            frame = None
            ret = False
            
            # Get frame from appropriate source
            if self.picam2 and self.input_source == "camera":
                # Use picamera2 for live camera
                try:
                    frame = self.picam2.capture_array()
                    if frame is not None:
                        # picamera2 returns RGBA, convert to BGR for consistency
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        frame = frame_bgr
                        ret = True
                except Exception as e:
                    logger.warning(f"picamera2 capture failed: {e}")
                    frame_read_failures += 1
            elif self.cap and self.cap.isOpened() and not self.is_paused:
                # Use OpenCV for video file or camera fallback
                ret, frame = self.cap.read()
                if ret:
                    frame_read_failures = 0
                else:
                    frame_read_failures += 1
            
            if not ret or frame is None:
                frame_read_failures += 1
                
                # If camera fails too many times, fallback to video
                if self.input_source == "camera" and frame_read_failures >= max_failures_before_fallback:
                    logger.warning(f"Camera read failed {frame_read_failures} times, switching to video fallback...")
                    
                    # Clean up camera
                    if self.picam2:
                        try:
                            self.picam2.stop()
                        except:
                            pass
                        self.picam2 = None
                    
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    
                    # Switch to video
                    if self.init_video(self.fallback_video):
                        self.status_label.config(text="Switched to video fallback", foreground="orange")
                        frame_read_failures = 0
                        continue
                
                if self.input_source == "video":
                    # Video finished
                    logger.info(f"Video finished. Total detections: {self.stats['total_detections']}")
                    self.status_label.config(text="Status: Video finished", foreground="blue")
                    self.is_running = False
                    break
                else:
                    # Camera frame read failed, skip and retry
                    time.sleep(0.01)
                    continue
            
            if not self.is_paused:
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
                
                # Update progress for video
                if self.input_source == "video" and self.stats['total_frames'] > 0:
                    progress = (self.stats['frame_count'] / self.stats['total_frames']) * 100
                    self.progress['value'] = progress
                
                # Log periodically
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame {self.stats['frame_count']}: "
                              f"{len(detections)} detections, FPS: {self.stats['fps']:.1f}")
                
                # Frame delay to match source FPS
                if self.input_source == "video":
                    frame_delay = 1.0 / max(self.stats['video_fps'], 30)
                    time.sleep(frame_delay * 0.5)
                elif self.input_source == "camera":
                    # Small delay for camera to avoid excessive CPU usage
                    time.sleep(0.01)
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
                if self.input_source == "camera":
                    self.frame_label.config(text=f"{self.stats['frame_count']}")
                else:
                    self.frame_label.config(text=f"{self.stats['frame_count']}/{self.stats['total_frames']}")
                self.current_det_label.config(text=f"{self.stats['current_count']}")
                self.total_det_label.config(text=f"{self.stats['total_detections']}")
        
        # Schedule next update
        if self.is_running or self.current_frame is not None:
            self.root.after(33, self.update_display)
    
    def start_detection(self):
        """Start detection"""
        # Check if we have either camera or video available
        has_source = (self.picam2 is not None) or (self.cap and self.cap.isOpened())
        
        if not has_source:
            self.status_label.config(text="ERROR: No camera/video available", foreground="red")
            return
        
        if not self.is_running:
            self.is_running = True
            self.is_paused = False
            self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
            self.detection_thread.start()
            
            self.start_btn.config(state=tk.DISABLED)
            self.pause_btn.config(state=tk.NORMAL, text="⏸ Pause")
            self.reset_btn.config(state=tk.NORMAL)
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
    
    def reset_source(self):
        """Reset camera or video"""
        if self.input_source == "camera":
            logger.info("Resetting camera")
            if self.picam2:
                try:
                    self.picam2.stop()
                except:
                    pass
                self.picam2 = None
            if self.cap:
                self.cap.release()
                self.cap = None
            self.init_camera()
        else:
            # Reset video to beginning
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
        
        # Clean up camera
        if self.picam2:
            try:
                self.picam2.stop()
            except:
                pass
        
        # Clean up video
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
        app = PotholeDetectorHybridGUI(root, model_path='best_slim.onnx', fallback_video='video2.mp4')
        root.mainloop()
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        root.destroy()


if __name__ == '__main__':
    main()
