#!/usr/bin/env python3
"""
Road Anomaly Detection with OpenCV GUI Fix
Handles OpenCV headless library conflicts and forces window display.

ENVIRONMENT FIX (run this if window doesn't appear):
# pip uninstall opencv-python-headless -y && pip install opencv-python
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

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
    logger.info("Run this to fix OpenCV headless conflict:")
    logger.info("  pip uninstall opencv-python-headless -y && pip install opencv-python")
    sys.exit(1)


class RoadAnomalyDetector:
    """Road anomaly detection with GUI display."""
    
    def __init__(self, model_path, video_path, confidence=0.25):
        self.model_path = Path(model_path)
        self.video_path = Path(video_path)
        self.confidence = confidence
        
        # Class names
        self.class_names = {
            0: 'Pothole',
            1: 'Crack',
            2: 'Longitudinal_Crack',
            3: 'Patch'
        }
        
        # Stats
        self.frame_count = 0
        self.detection_count = 0
        
        self.model = None
        self.cap = None
    
    def check_environment(self):
        """Check if OpenCV is properly installed."""
        try:
            # Try to import cv2 with GUI support
            have_gui = cv2.getBuildInformation()
            if 'GUI' not in have_gui and 'GTK' not in have_gui:
                logger.warning("OpenCV may be headless. Run this command:")
                logger.warning("  pip uninstall opencv-python-headless -y && pip install opencv-python")
            logger.info("✓ OpenCV environment check passed")
            return True
        except Exception as e:
            logger.error(f"Environment check warning: {e}")
            return True
    
    def load_model(self):
        """Load YOLOv8 model."""
        try:
            logger.info(f"Loading model from {self.model_path}...")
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
            
            # Get video properties
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            logger.info(f"✓ Video opened: {width}x{height} @ {fps} FPS")
            return True
        
        except Exception as e:
            logger.error(f"Failed to open video: {e}")
            return False
    
    def setup_window(self):
        """Initialize GUI window with proper settings."""
        try:
            window_name = 'Detection'
            
            # Create resizable window
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
            # Force window to stay on top (critical for display)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            
            # Set window size
            cv2.resizeWindow(window_name, 1280, 720)
            
            logger.info("✓ GUI window initialized and set to TOPMOST")
            return window_name
        
        except Exception as e:
            logger.error(f"Failed to setup window: {e}")
            return None
    
    def run(self):
        """Main detection loop."""
        logger.info("\n" + "=" * 70)
        logger.info("ROAD ANOMALY DETECTION - VIDEO STREAM")
        logger.info("=" * 70)
        logger.info("Instructions:")
        logger.info("  - Window should appear on top of VS Code")
        logger.info("  - Watch frames process with bounding boxes")
        logger.info("  - Press 'q' to quit")
        logger.info("=" * 70 + "\n")
        
        # Setup window
        window_name = self.setup_window()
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
                
                # Run detection using model.predict()
                results = self.model.predict(frame, conf=self.confidence, verbose=False)
                
                # Count detections
                if results[0].boxes is not None:
                    self.detection_count += len(results[0].boxes)
                
                # Draw bounding boxes using plot()
                annotated_frame = results[0].plot()
                
                # Add frame information
                info_text = f"Frame: {self.frame_count} | Detections: {len(results[0].boxes) if results[0].boxes else 0}"
                cv2.putText(
                    annotated_frame, info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )
                
                # Display frame (non-blocking)
                cv2.imshow(window_name, annotated_frame)
                
                # Wait 1ms for user input - doesn't freeze window
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("User pressed 'q' - stopping detection")
                    break
                
                # Progress update
                if self.frame_count % 30 == 0:
                    logger.info(f"Processed {self.frame_count} frames | Total detections: {self.detection_count}")
        
        except KeyboardInterrupt:
            logger.info("\nDetection interrupted by user (Ctrl+C)")
        
        except Exception as e:
            logger.error(f"Error during detection: {e}", exc_info=True)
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
        """Print detection summary."""
        logger.info("\n" + "=" * 70)
        logger.info("DETECTION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total frames processed: {self.frame_count}")
        logger.info(f"Total detections: {self.detection_count}")
        
        if self.frame_count > 0:
            avg_detections = self.detection_count / self.frame_count
            logger.info(f"Average detections per frame: {avg_detections:.2f}")
        
        logger.info(f"Processing time: {elapsed}")
        logger.info("=" * 70 + "\n")


def main():
    """Main entry point."""
    # Paths in C:\SB
    MODEL_PATH = r'C:\SB\best.pt'
    VIDEO_PATH = r'C:\SB\video2.mp4'
    CONFIDENCE = 0.25
    
    logger.info("=" * 70)
    logger.info("ROAD ANOMALY DETECTION SYSTEM")
    logger.info("=" * 70)
    
    # Validate paths
    if not Path(MODEL_PATH).exists():
        logger.error(f"Model not found: {MODEL_PATH}")
        sys.exit(1)
    
    if not Path(VIDEO_PATH).exists():
        logger.error(f"Video not found: {VIDEO_PATH}")
        sys.exit(1)
    
    # Create detector
    detector = RoadAnomalyDetector(MODEL_PATH, VIDEO_PATH, CONFIDENCE)
    
    # Check environment
    detector.check_environment()
    
    # Load model
    if not detector.load_model():
        sys.exit(1)
    
    # Open video
    if not detector.open_video():
        sys.exit(1)
    
    # Run detection
    success = detector.run()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
