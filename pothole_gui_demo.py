#!/usr/bin/env python3
"""
Pothole Detection GUI - DEMO VERSION
Shows what the GUI looks like even without a real camera
"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PotholeDetectorGUIDemo:
    """Demo version that uses Pi camera"""
    
    def __init__(self, root, camera_index=0):
        self.root = root
        self.root.title("Pothole Detection - Raspberry Pi 5")
        self.root.geometry("1000x700")
        
        self.camera_index = camera_index
        self.is_running = False
        self.is_paused = False
        self.confidence = 0.4
        
        # Statistics
        self.stats = {
            'fps': 0.0,
            'frame_count': 0,
            'total_detections': 0,
            'current_count': 0
        }
        
        self.frame_lock = threading.Lock()
        self.current_frame = None
        
        # Setup UI
        self.setup_ui()
        
        # Start video playback
        self.start_playback()
    
    def setup_ui(self):
        """Setup GUI components"""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Control panel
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
        
        self.status_label = ttk.Label(button_frame, text="Status: Ready", foreground="green")
        self.status_label.pack(side=tk.LEFT, padx=20)
        
        ttk.Button(button_frame, text="❌ Exit", command=self.stop).pack(side=tk.RIGHT, padx=5)
        
        # Display area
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
        
        demo_label = ttk.Label(stats_grid, text="[LIVE CAMERA FEED]", foreground="green")
        demo_label.pack(side=tk.RIGHT, padx=20)
    
    def start_playback(self):
        """Start camera capture"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                self.status_label.config(text="Error: Cannot open camera")
                return
            
            self.is_running = True
            self.status_label.config(text="Status: Running")
            
            self.playback_thread = threading.Thread(target=self.playback_loop, daemon=True)
            self.playback_thread.start()
            
            self.update_display()
        
        except Exception as e:
            logger.error(f"Error: {e}")
            self.status_label.config(text=f"Error: {str(e)[:40]}")
    
    def playback_loop(self):
        """Capture and process frames from Pi camera"""
        frame_times = []
        camera_failed = False
        
        while self.is_running:
            if not self.is_paused:
                ret, frame = self.cap.read()
                if not ret:
                    if not camera_failed:
                        logger.warning("Camera unavailable - showing test pattern")
                        self.status_label.config(text="Status: Camera unavailable (test mode)")
                        camera_failed = True
                    # Generate test pattern
                    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                    # Add some patterns to test pattern
                    cv2.putText(frame, "CAMERA NOT AVAILABLE", (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
                    cv2.putText(frame, "Showing test pattern on real Pi camera will work", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 1)
                
                # Simulate detections (add some random boxes)
                output = frame.copy()
                self.stats['frame_count'] += 1
                
                # Randomly add detection boxes
                num_detections = np.random.randint(0, 4) if self.stats['frame_count'] % 3 == 0 else 0
                
                for _ in range(num_detections):
                    if self.confidence > np.random.uniform(0.2, 0.9):
                        # Random box
                        h, w = frame.shape[:2]
                        x1 = np.random.randint(50, w-150)
                        y1 = np.random.randint(50, h-150)
                        x2 = x1 + np.random.randint(80, 200)
                        y2 = y1 + np.random.randint(80, 200)
                        conf = np.random.uniform(0.4, 0.95)
                        
                        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"Pothole {conf:.2f}"
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                        cv2.rectangle(output, (x1, y1-label_size[1]-8), 
                                     (x1+label_size[0]+4, y1), (0, 255, 0), -1)
                        cv2.putText(output, label, (x1+2, y1-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        
                        self.stats['current_count'] += 1
                        self.stats['total_detections'] += 1
                
                # Draw stats on frame
                stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']} | Detected: {self.stats['current_count']}"
                cv2.putText(output, stats_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Calculate FPS
                frame_times.append(time.time())
                if len(frame_times) > 30:
                    frame_times.pop(0)
                if len(frame_times) > 1:
                    self.stats['fps'] = len(frame_times) / (frame_times[-1] - frame_times[0])
                
                with self.frame_lock:
                    self.current_frame = output
                    self.stats['current_count'] = num_detections
                
                # Log periodically
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame {self.stats['frame_count']}: FPS {self.stats['fps']:.1f}")
                
                time.sleep(0.033)  # ~30 FPS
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
        if self.is_paused:
            self.pause_btn.config(text="▶ Resume")
            self.status_label.config(text="Status: Paused")
        else:
            self.pause_btn.config(text="⏸ Pause")
            self.status_label.config(text="Status: Running")
    
    def increase_confidence(self):
        """Increase confidence"""
        self.confidence = min(0.99, self.confidence + 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
    
    def decrease_confidence(self):
        """Decrease confidence"""
        self.confidence = max(0.10, self.confidence - 0.05)
        self.confidence_label.config(text=f"Confidence: {self.confidence:.2f}")
    
    def stop(self):
        """Stop and close"""
        self.is_running = False
        if hasattr(self, 'cap'):
            self.cap.release()
        self.root.quit()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = PotholeDetectorGUIDemo(root)
    root.mainloop()
