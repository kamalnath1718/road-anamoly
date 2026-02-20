#!/usr/bin/env python3
"""
Model Verification & Display Script for Road Anomaly Detection
Designed to fix "Invisible Window" issues on Windows 11 i5-13th Gen laptops.
"""

import sys
import logging
from pathlib import Path
from datetime import datetime
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    import cv2
    import numpy as np
except ImportError as e:
    logger.error(f"Required package not installed: {e}")
    sys.exit(1)


class ModelVerifier:
    """Verify road anomaly model with detailed visual and terminal output."""
    
    def __init__(self, model_path, video_path):
        self.model_path = Path(model_path)
        self.video_path = Path(video_path)
        
        # Low confidence settings for small anomalies
        self.confidence = 0.15
        self.iou = 0.45
        
        # Performance metrics
        self.frame_count = 0
        self.total_detections = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        
        # Class names
        self.class_names = {
            0: 'Pothole',
            1: 'Crack',
            2: 'Longitudinal_Crack',
            3: 'Patch'
        }
        
        self.model = None
        self.cap = None
    
    def load_model(self):
        """Load YOLOv8 model."""
        try:
            logger.info(f"Loading model from: {self.model_path}")
            self.model = YOLO(str(self.model_path))
            logger.info("✓ Model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def open_video(self):
        """Open video file."""
        try:
            logger.info(f"Opening video: {self.video_path}")
            self.cap = cv2.VideoCapture(str(self.video_path))
            
            if not self.cap.isOpened():
                logger.error("Failed to open video")
                return False
            
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            logger.info(f"✓ Video info: {width}x{height} @ {fps} FPS")
            return True
        
        except Exception as e:
            logger.error(f"Failed to open video: {e}")
            return False
    
    def setup_gui_window(self):
        """Setup GUI window with Windows 11 compatibility."""
        try:
            window_name = 'Road_Detection'
            
            # Create resizable window
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            logger.info("✓ Window created: WINDOW_NORMAL")
            
            # Force window to stay on top (critical for visibility)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            logger.info("✓ Window property set: TOPMOST = 1")
            
            # Set optimal size
            cv2.resizeWindow(window_name, 1280, 720)
            
            logger.info("✓ GUI window ready for display")
            return window_name
        
        except Exception as e:
            logger.error(f"Failed to setup window: {e}")
            return None
    
    def update_fps(self):
        """Update FPS counter."""
        self.fps_counter += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed >= 1.0:
            self.current_fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_start_time = time.time()
    
    def draw_fps_on_frame(self, frame):
        """Draw FPS on top-left of frame."""
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(
            frame, fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )
        
        # Add confidence info
        conf_text = f"Conf: {self.confidence} | IoU: {self.iou}"
        cv2.putText(
            frame, conf_text,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 1
        )
        
        # Add frame counter
        frame_text = f"Frame: {self.frame_count}"
        cv2.putText(
            frame, frame_text,
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 1
        )
        
        return frame
    
    def run(self):
        """Main verification loop."""
        logger.info("\n" + "=" * 70)
        logger.info("MODEL VERIFICATION & DISPLAY")
        logger.info("=" * 70)
        logger.info("Confidence: 0.15 (low - catch small anomalies)")
        logger.info("IoU: 0.45 (for overlapping detections)")
        logger.info("Window: Set to TOPMOST for visibility")
        logger.info("Instructions: Press 'q' to quit")
        logger.info("=" * 70 + "\n")
        
        # Setup window
        window_name = self.setup_gui_window()
        if not window_name:
            logger.error("Cannot continue without GUI window")
            return False
        
        start_time = datetime.now()
        
        try:
            while True:
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.info("End of video reached")
                    break
                
                self.frame_count += 1
                
                # Run inference with low confidence threshold
                results = self.model.predict(
                    frame,
                    conf=self.confidence,
                    iou=self.iou,
                    verbose=False
                )
                
                # Count detections in this frame
                frame_detections = 0
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    frame_detections = len(results[0].boxes)
                    self.total_detections += frame_detections
                
                # TERMINAL OUTPUT: Print detections for every frame
                print(f'Frame {self.frame_count}: Detected: {frame_detections} items')
                
                # Draw bounding boxes using results[0].plot()
                annotated_frame = results[0].plot()
                
                # Update FPS
                self.update_fps()
                
                # Draw FPS and stats on frame
                annotated_frame = self.draw_fps_on_frame(annotated_frame)
                
                # Display frame using cv2.imshow
                cv2.imshow(window_name, annotated_frame)
                
                # Non-blocking wait (1ms)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("User pressed 'q' - stopping verification")
                    break
                
                # Progress update every 30 frames
                if self.frame_count % 30 == 0:
                    logger.info(f"[{self.frame_count}] Total detections: {self.total_detections}")
        
        except KeyboardInterrupt:
            logger.info("\nVerification interrupted by user (Ctrl+C)")
        
        except Exception as e:
            logger.error(f"Error during verification: {e}", exc_info=True)
            return False
        
        finally:
            # Cleanup
            self.cap.release()
            cv2.destroyAllWindows()
            
            # Summary
            elapsed = datetime.now() - start_time
            self.print_summary(elapsed)
            
            return True
    
    def print_summary(self, elapsed):
        """Print verification summary."""
        logger.info("\n" + "=" * 70)
        logger.info("VERIFICATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total frames processed: {self.frame_count}")
        logger.info(f"Total detections: {self.total_detections}")
        logger.info(f"Average FPS: {self.current_fps:.1f}")
        
        if self.frame_count > 0:
            avg_per_frame = self.total_detections / self.frame_count
            logger.info(f"Average detections per frame: {avg_per_frame:.2f}")
        
        logger.info(f"Total processing time: {elapsed}")
        logger.info(f"Confidence used: {self.confidence}")
        logger.info(f"IoU threshold: {self.iou}")
        logger.info("\n✓ Model verification complete")
        logger.info("=" * 70 + "\n")


def main():
    """Main entry point."""
    # Local paths - using best.pt from C:\SB
    MODEL_PATH = r'C:\SB\best.pt'
    VIDEO_PATH = r'C:\SB\video.mp4'
    
    logger.info("=" * 70)
    logger.info("ROAD ANOMALY MODEL VERIFICATION")
    logger.info("=" * 70)
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Video: {VIDEO_PATH}")
    
    # Validate paths
    if not Path(MODEL_PATH).exists():
        logger.error(f"Model not found: {MODEL_PATH}")
        sys.exit(1)
    
    if not Path(VIDEO_PATH).exists():
        logger.error(f"Video not found: {VIDEO_PATH}")
        sys.exit(1)
    
    logger.info("✓ All paths validated")
    logger.info("")
    
    # Create verifier
    verifier = ModelVerifier(MODEL_PATH, VIDEO_PATH)
    
    # Load model
    if not verifier.load_model():
        sys.exit(1)
    
    # Open video
    if not verifier.open_video():
        sys.exit(1)
    
    # Run verification
    success = verifier.run()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
