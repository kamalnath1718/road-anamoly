#!/usr/bin/env python3
"""
Pothole Detection - Headless Mode (for SSH/Remote Raspberry Pi)
Real-time detection with logging, no GUI display required
"""

import cv2
import numpy as np
import onnxruntime as ort
import threading
import logging
from pathlib import Path
from collections import deque
import time
from datetime import datetime
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorHeadless:
    """Headless pothole detection system"""
    
    def __init__(self, model_path='best_slim.onnx', input_source=0, confidence=0.4, 
                 output_video=None, max_frames=None):
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.input_source = input_source
        self.output_video = output_video
        self.max_frames = max_frames
        
        # Statistics
        self.stats = {
            'frame_count': 0,
            'total_detections': 0,
            'detections_per_class': {0: 0, 1: 0, 2: 0, 3: 0},
            'fps': 0.0
        }
        self.frame_times = deque(maxlen=30)
        
        # Class names
        self.class_names = {
            0: 'Pothole',
            1: 'Crack',
            2: 'Longitudinal_Crack',
            3: 'Patch'
        }
        self.class_colors = {
            0: (0, 0, 255),
            1: (255, 0, 0),
            2: (0, 255, 0),
            3: (0, 255, 255)
        }
        
        # Load model
        self.sess = self._load_model()
        
        # Initialize camera
        self.cap = self._init_camera()
        
        # Initialize video writer
        self.out = None
        if output_video and self.cap:
            self._init_video_writer()
    
    def _load_model(self):
        """Load ONNX model"""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            
            logger.info(f"Loading model: {self.model_path} ({self.model_path.stat().st_size / 1024 / 1024:.1f}MB)")
            
            sess = ort.InferenceSession(
                str(self.model_path),
                providers=['CPUExecutionProvider']
            )
            
            self.input_name = sess.get_inputs()[0].name
            self.input_shape = sess.get_inputs()[0].shape
            self.output_names = [output.name for output in sess.get_outputs()]
            
            logger.info(f"✓ Model loaded successfully")
            logger.info(f"  Input shape: {self.input_shape}")
            logger.info(f"  Output names: {self.output_names}")
            
            return sess
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return None
    
    def _init_camera(self):
        """Initialize camera or video file"""
        try:
            if isinstance(self.input_source, str):
                logger.info(f"Opening video file: {self.input_source}")
                cap = cv2.VideoCapture(self.input_source)
            else:
                logger.info(f"Opening camera device: {self.input_source}")
                cap = cv2.VideoCapture(self.input_source)
            
            if not cap.isOpened():
                logger.error("Failed to open input source")
                return None
            
            # Get properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            
            logger.info(f"✓ Input source ready: {width}x{height} @ {fps}fps")
            self.frame_width = width
            self.frame_height = height
            self.fps = fps if fps > 0 else 30
            
            return cap
        
        except Exception as e:
            logger.error(f"Failed to initialize camera: {e}")
            return None
    
    def _init_video_writer(self):
        """Initialize video writer for output"""
        try:
            fourcc = cv2.VideoWriter_fourcc(*'MP4V')
            self.out = cv2.VideoWriter(
                self.output_video,
                fourcc,
                self.fps,
                (self.frame_width, self.frame_height)
            )
            logger.info(f"✓ Video writer initialized: {self.output_video}")
        except Exception as e:
            logger.warning(f"Failed to initialize video writer: {e}")
    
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
        """Run detection on frame"""
        try:
            input_data = self.preprocess(frame)
            if input_data is None:
                return []
            
            outputs = self.sess.run(self.output_names, {self.input_name: input_data})
            
            detections = []
            predictions = outputs[0]
            
            if predictions.ndim == 3:
                predictions = predictions[0]  # Shape: (5, 2100)
            
            img_h, img_w = frame.shape[:2]
            input_size = 320  # Model input size
            
            # predictions shape: (5, num_predictions) where:
            # predictions[0, :] = x coordinates (in 320x320 space)
            # predictions[1, :] = y coordinates (in 320x320 space)
            # predictions[2, :] = width (in 320x320 space)
            # predictions[3, :] = height (in 320x320 space)
            # predictions[4, :] = confidence
            
            for i in range(predictions.shape[1]):
                conf = float(predictions[4, i])
                
                # Filter by confidence threshold
                if conf > self.confidence:
                    x_center = float(predictions[0, i])
                    y_center = float(predictions[1, i])
                    width = float(predictions[2, i])
                    height = float(predictions[3, i])
                    
                    # Coordinates are in 320x320 input space, scale to original image
                    x1 = int((x_center - width/2) * img_w / input_size)
                    y1 = int((y_center - height/2) * img_h / input_size)
                    x2 = int((x_center + width/2) * img_w / input_size)
                    y2 = int((y_center + height/2) * img_h / input_size)
                    
                    # Clamp to image bounds
                    x1 = max(0, min(x1, img_w))
                    y1 = max(0, min(y1, img_h))
                    x2 = max(0, min(x2, img_w))
                    y2 = max(0, min(y2, img_h))
                    
                    # Skip invalid boxes
                    if x1 >= x2 or y1 >= y2:
                        continue
                    
                    # Get class ID from predictions (columns 5+ contain class probabilities)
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
        
        # Draw stats
        stats_text = f"FPS: {self.stats['fps']:.1f} | Frame: {self.stats['frame_count']} | Detected: {len(detections)}"
        cv2.putText(output, stats_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return output
    
    def run(self):
        """Run detection loop"""
        if not self.cap or not self.sess:
            logger.error("Cannot start detection - model or camera not initialized")
            return False
        
        logger.info("Starting detection loop...")
        logger.info(f"Confidence threshold: {self.confidence}")
        logger.info("Press Ctrl+C to stop")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    logger.info("End of input or camera disconnected")
                    break
                
                # Check max frames
                if self.max_frames and self.stats['frame_count'] >= self.max_frames:
                    logger.info(f"Reached max frames limit: {self.max_frames}")
                    break
                
                # Run detection
                start_time = time.time()
                detections = self.detect_potholes(frame)
                process_time = time.time() - start_time
                
                # Draw detections
                output_frame = self.draw_detections(frame, detections)
                
                # Write output video
                if self.out:
                    self.out.write(output_frame)
                
                # Update statistics
                self.stats['frame_count'] += 1
                self.stats['total_detections'] += len(detections)
                
                for det in detections:
                    class_id = det['class']
                    self.stats['detections_per_class'][class_id] += 1
                
                # Calculate FPS
                self.frame_times.append(time.time())
                if len(self.frame_times) > 1:
                    elapsed = self.frame_times[-1] - self.frame_times[0]
                    if elapsed > 0:
                        self.stats['fps'] = len(self.frame_times) / elapsed
                
                # Log every 30 frames
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame {self.stats['frame_count']}: "
                              f"{len(detections)} detections | "
                              f"FPS: {self.stats['fps']:.1f} | "
                              f"Time: {process_time*1000:.1f}ms")
        
        except KeyboardInterrupt:
            logger.info("\nInterrupted by user")
        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return False
        finally:
            self.cleanup()
        
        return True
    
    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        if self.out:
            self.out.release()
        
        logger.info("\n" + "="*60)
        logger.info("DETECTION COMPLETE - SUMMARY")
        logger.info("="*60)
        logger.info(f"Total frames processed: {self.stats['frame_count']}")
        logger.info(f"Total detections: {self.stats['total_detections']}")
        logger.info(f"Average FPS: {self.stats['fps']:.1f}")
        logger.info(f"\nDetections by class:")
        for class_id, count in self.stats['detections_per_class'].items():
            class_name = self.class_names[class_id]
            logger.info(f"  {class_name}: {count}")
        
        if self.output_video:
            logger.info(f"\nOutput video: {self.output_video}")


def main():
    parser = argparse.ArgumentParser(description='Pothole Detection - Headless Mode')
    parser.add_argument('--model', default='best_slim.onnx', help='Path to ONNX model')
    parser.add_argument('--source', default='0', help='Camera device (0) or video file path')
    parser.add_argument('--confidence', type=float, default=0.4, help='Detection confidence threshold')
    parser.add_argument('--output', help='Output video file path')
    parser.add_argument('--max-frames', type=int, help='Maximum frames to process')
    
    args = parser.parse_args()
    
    # Try to parse source as integer (camera device index)
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Create detector
    detector = PotholeDetectorHeadless(
        model_path=args.model,
        input_source=source,
        confidence=args.confidence,
        output_video=args.output,
        max_frames=args.max_frames
    )
    
    # Run detection
    success = detector.run()
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
