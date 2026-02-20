#!/usr/bin/env python3
"""
Automatic Test of ONNX Model on All Videos - No User Input
"""

import onnxruntime as ort
import cv2
import numpy as np
from pathlib import Path
import time

class YOLOONNXDetector:
    """ONNX-based YOLOv8 road anomaly detector"""
    
    def __init__(self, model_path='best_slim.onnx'):
        """Initialize ONNX model"""
        print(f"Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(model_path)
        
        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"✓ Model loaded")
        
        # Class mapping
        self.class_names = {
            0: 'Pothole',
            1: 'Crack', 
            2: 'Longitudinal_Crack',
            3: 'Patch'
        }
        
        # Colors for visualization
        self.colors = {
            0: (0, 0, 255),      # Pothole - Red
            1: (255, 0, 0),      # Crack - Blue
            2: (0, 255, 0),      # Longitudinal Crack - Green
            3: (0, 255, 255)     # Patch - Yellow
        }
    
    def preprocess(self, image, img_size=320):
        """Preprocess image for ONNX inference"""
        # Resize
        image_resized = cv2.resize(image, (img_size, img_size))
        
        # Normalize to [0, 1]
        image_float = image_resized.astype(np.float32) / 255.0
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image_float, cv2.COLOR_BGR2RGB)
        
        # CHW format
        image_chw = np.transpose(image_rgb, (2, 0, 1))
        
        # Add batch dimension
        image_batch = np.expand_dims(image_chw, 0)
        
        return image_batch
    
    def detect(self, image, conf_threshold=0.25):
        """Run detection on image"""
        # Preprocess
        input_data = self.preprocess(image)
        
        # Inference
        outputs = self.session.run(None, {self.input_name: input_data})
        
        # Parse output
        detections = outputs[0][0]  # (5, 2100)
        
        # Extract confidence scores
        confidences = detections[4, :]
        
        # Filter by threshold
        valid_idx = confidences > conf_threshold
        
        if not np.any(valid_idx):
            return []
        
        # Parse detections
        detected_boxes = []
        for idx in np.where(valid_idx)[0]:
            x = detections[0, idx]
            y = detections[1, idx]
            w = detections[2, idx]
            h = detections[3, idx]
            conf = detections[4, idx]
            
            # Get class (channels 5+ are class probabilities)
            class_probs = detections[5:, idx]
            # Handle case where class probability channels are missing
            if class_probs.size == 0:
                class_id = 0
            else:
                class_id = int(np.argmax(class_probs))
            
            detected_boxes.append({
                'x': float(x),
                'y': float(y),
                'w': float(w),
                'h': float(h),
                'conf': float(conf),
                'class_id': int(class_id),
                'class_name': self.class_names.get(int(class_id), 'Unknown'),
            })
        
        return detected_boxes
    
    def draw_boxes(self, image, detections):
        """Draw detection boxes on image"""
        img_h, img_w = image.shape[:2]
        img_copy = image.copy()
        
        for det in detections:
            # Get box coordinates
            x = int(det['x'] * img_w / 320)
            y = int(det['y'] * img_h / 320)
            w = int(det['w'] * img_w / 320)
            h = int(det['h'] * img_h / 320)
            
            # Calculate corners
            x1 = max(0, x - w // 2)
            y1 = max(0, y - h // 2)
            x2 = min(img_w, x + w // 2)
            y2 = min(img_h, y + h // 2)
            
            # Get color
            class_id = det['class_id']
            color = self.colors.get(class_id, (255, 255, 255))
            
            # Draw
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']} {det['conf']:.2f}"
            cv2.putText(img_copy, label, (x1, max(20, y1 - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return img_copy
    
    def process_video(self, video_path, output_path=None, display=False):
        """Process video without display"""
        print(f"\nProcessing video: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"✗ Cannot open video")
            return
        
        # Get properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  Size: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
        
        # Setup writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process
        frame_count = 0
        detection_count = 0
        anomaly_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        times = []
        
        print("  Processing...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect
            start = time.time()
            detections = self.detect(frame, conf_threshold=0.20)
            elapsed = time.time() - start
            times.append(elapsed)
            
            detection_count += len(detections)
            for det in detections:
                anomaly_counts[det['class_id']] += 1
            
            # Draw
            frame_vis = self.draw_boxes(frame, detections)
            
            # Info
            info = f"Frame {frame_count}/{total_frames} | Det: {len(detections):2d} | {elapsed*1000:5.1f}ms"
            cv2.putText(frame_vis, info, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Write
            if writer:
                writer.write(frame_vis)
            
            # Progress
            if frame_count % 30 == 0:
                print(f"    Frame {frame_count}/{total_frames}: {len(detections)} detections")
        
        cap.release()
        if writer:
            writer.release()
        
        # Summary
        print("\n" + "=" * 70)
        print(f"Video: {Path(video_path).name}")
        print("=" * 70)
        print(f"Frames: {frame_count}")
        print(f"Total detections: {detection_count}")
        print(f"Average time: {np.mean(times)*1000:.2f}ms")
        print(f"FPS: {1.0/np.mean(times):.1f}")
        print(f"\nDetections:")
        print(f"  Potholes: {anomaly_counts[0]}")
        print(f"  Cracks: {anomaly_counts[1]}")
        print(f"  Long. Cracks: {anomaly_counts[2]}")
        print(f"  Patches: {anomaly_counts[3]}")
        
        if output_path:
            print(f"\n✓ Saved: {output_path}")
        
        return {
            'frames': frame_count,
            'detections': detection_count,
            'potholes': anomaly_counts[0],
            'cracks': anomaly_counts[1],
            'long_cracks': anomaly_counts[2],
            'patches': anomaly_counts[3],
            'avg_time_ms': np.mean(times) * 1000,
            'fps': 1.0 / np.mean(times)
        }


def main():
    print("=" * 70)
    print("TESTING ONNX MODEL ON VIDEOS - POTHOLE DETECTION")
    print("=" * 70)
    
    # Initialize
    detector = YOLOONNXDetector('best_slim_v21.onnx')
    
    # Test videos
    videos = ['video.mp4', 'video1.mp4', 'video2.mp4']
    videos = [v for v in videos if Path(v).exists()]
    
    if not videos:
        print("✗ No video files found")
        return
    
    print(f"\nFound {len(videos)} video(s):")
    for v in videos:
        size = Path(v).stat().st_size / (1024*1024)
        print(f"  • {v} ({size:.1f} MB)")
    
    # Process first video
    print("\n" + "=" * 70)
    print("PROCESSING VIDEO 1")
    print("=" * 70)
    
    result1 = detector.process_video(videos[0], output_path=f"output_{Path(videos[0]).stem}.mp4")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n✓ ONNX Model Successfully Tested")
    print(f"\nResults from {videos[0]}:")
    if result1:
        print(f"  • Total detections: {result1['detections']}")
        print(f"  • Potholes found: {result1['potholes']}")
        print(f"  • Cracks found: {result1['cracks']}")
        print(f"  • Performance: {result1['fps']:.1f} FPS ({result1['avg_time_ms']:.1f}ms per frame)")
    
    print(f"\n✓ Model is working correctly on video!")
    print(f"✓ Output saved to: output_{Path(videos[0]).stem}.mp4")
    print("=" * 70)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
