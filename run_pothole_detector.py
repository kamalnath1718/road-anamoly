#!/usr/bin/env python3
"""
Pothole Detection System for Raspberry Pi 5 with Camera Module
Supports both real camera and video file input with HTTP streaming
"""

import cv2
import numpy as np
import onnxruntime as rt
import threading
import logging
import time
from pathlib import Path
from collections import deque
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
from datetime import datetime
import sys
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PotholeDetectorStreamServer:
    """Pothole detector with HTTP streaming and video output"""
    
    def __init__(self, model_path, input_source=0, confidence=0.45, use_video=False):
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.is_running = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.detections = []
        self.stats = {
            'fps': 0,
            'frame_count': 0,
            'total_potholes': 0,
            'current_detections': 0
        }
        self.use_video = use_video
        
        # Initialize model
        logger.info(f"Loading model: {self.model_path}")
        try:
            self.sess = rt.InferenceSession(
                str(self.model_path), 
                providers=['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        self.input_name = self.sess.get_inputs()[0].name
        self.input_shape = self.sess.get_inputs()[0].shape
        self.output_names = [output.name for output in self.sess.get_outputs()]
        logger.info(f"Model loaded. Input shape: {self.input_shape}")
        
        # Initialize camera or video
        logger.info("Initializing input source...")
        self.cap = self._init_input(input_source, use_video)
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open input source")
        
        # Video writer for output
        self.out = None
        self.output_path = Path("pothole_detection_output.avi")
        self.fps = 30
        
    def _init_input(self, input_source, use_video):
        """Initialize camera or video file"""
        if use_video and isinstance(input_source, str):
            logger.info(f"Opening video file: {input_source}")
            cap = cv2.VideoCapture(input_source)
        else:
            logger.info(f"Opening camera device: {input_source}")
            cap = cv2.VideoCapture(int(input_source) if isinstance(input_source, str) else input_source)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
        
        if cap.isOpened():
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            logger.info(f"Input source ready: {width}x{height} @ {self.fps:.1f}fps")
        
        return cap
    
    def _preprocess(self, frame):
        """Preprocess frame for model"""
        img = cv2.resize(frame, (self.input_shape[3], self.input_shape[2]))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0)
        return img
    
    def _postprocess(self, outputs, frame_shape):
        """Postprocess model outputs"""
        detections = []
        predictions = outputs[0]
        
        if predictions.ndim == 3:
            predictions = predictions[0]
        
        img_h, img_w = frame_shape[:2]
        
        for pred in predictions:
            if len(pred) >= 5:
                x_center, y_center, width, height, conf = pred[:5]
                
                if conf > self.confidence:
                    x = int((x_center - width/2) * img_w)
                    y = int((y_center - height/2) * img_h)
                    w = int(width * img_w)
                    h = int(height * img_h)
                    
                    detections.append({
                        'box': (max(0, x), max(0, y), min(img_w, x+w), min(img_h, y+h)),
                        'confidence': float(conf)
                    })
        
        return detections
    
    def detect_frame(self, frame):
        """Detect potholes in frame"""
        start_time = time.time()
        input_data = self._preprocess(frame)
        outputs = self.sess.run(self.output_names, {self.input_name: input_data})
        detections = self._postprocess(outputs, frame.shape)
        processing_time = time.time() - start_time
        
        return detections, processing_time
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes on frame"""
        output_frame = frame.copy()
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['box']
            conf = det['confidence']
            
            # Draw box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"Pothole {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(output_frame, (x1, y1-label_size[1]-4), (x1+label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(output_frame, label, (x1, y1-2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        # Draw stats
        stats_text = f"Frame: {self.stats['frame_count']} | FPS: {self.stats['fps']:.1f} | Detected: {len(detections)}"
        cv2.putText(output_frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return output_frame
    
    def capture_loop(self):
        """Main capture and detection loop"""
        self.is_running = True
        frame_times = deque(maxlen=30)
        
        # Initialize video writer
        frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        self.out = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (frame_width, frame_height))
        
        logger.info(f"Starting capture loop. Output: {self.output_path}")
        logger.info("Press Ctrl+C to stop")
        
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret:
                    logger.info("End of input or camera disconnected")
                    break
                
                # Detect potholes
                detections, _ = self.detect_frame(frame)
                
                # Draw detections
                frame_with_boxes = self.draw_detections(frame, detections)
                
                # Write to video file
                if self.out:
                    self.out.write(frame_with_boxes)
                
                # Store for HTTP stream
                with self.frame_lock:
                    self.current_frame = frame_with_boxes
                    self.detections = detections
                
                # Update stats
                self.stats['frame_count'] += 1
                self.stats['total_potholes'] += len(detections)
                self.stats['current_detections'] = len(detections)
                
                # Calculate FPS
                frame_times.append(time.time())
                if len(frame_times) > 1:
                    fps = len(frame_times) / (frame_times[-1] - frame_times[0])
                    self.stats['fps'] = fps
                
                # Log periodically
                if self.stats['frame_count'] % 30 == 0:
                    logger.info(f"Frame: {self.stats['frame_count']}, FPS: {self.stats['fps']:.1f}, "
                              f"Detected: {len(detections)}, Total: {self.stats['total_potholes']}")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Error in capture loop: {e}")
        finally:
            self.stop()
    
    def stop(self):
        """Stop detection"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        if self.out:
            self.out.release()
        logger.info(f"Detection stopped. Output saved to {self.output_path}")
        logger.info(f"Final statistics: {self.stats}")


class StreamHandler(BaseHTTPRequestHandler):
    """HTTP request handler for live streaming"""
    detector = None
    
    def do_GET(self):
        """Handle GET requests"""
        if self.path == '/':
            self.send_html_page()
        elif self.path == '/frame':
            self.send_frame()
        elif self.path == '/stats':
            self.send_stats()
        else:
            self.send_response(404)
            self.end_headers()
    
    def send_html_page(self):
        """Send HTML page with live stream"""
        html = """
        <html>
        <head>
            <title>Pothole Detection - Raspberry Pi</title>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                * { margin: 0; padding: 0; box-sizing: border-box; }
                body { 
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                    padding: 20px;
                }
                .container { 
                    max-width: 1000px; 
                    margin: 0 auto; 
                    background: white; 
                    padding: 25px; 
                    border-radius: 15px; 
                    box-shadow: 0 10px 40px rgba(0,0,0,0.2);
                }
                h1 { 
                    color: #333; 
                    margin-bottom: 10px;
                    text-align: center;
                }
                .subtitle {
                    text-align: center;
                    color: #666;
                    font-size: 14px;
                    margin-bottom: 20px;
                }
                .video-container {
                    position: relative;
                    width: 100%;
                    margin-bottom: 20px;
                    border-radius: 10px;
                    overflow: hidden;
                    background: #f0f0f0;
                }
                img {
                    width: 100%;
                    height: auto;
                    display: block;
                }
                .stats-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                    margin-bottom: 20px;
                }
                .stat-card {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 20px;
                    border-radius: 10px;
                    text-align: center;
                }
                .stat-label {
                    font-size: 12px;
                    text-transform: uppercase;
                    opacity: 0.8;
                    margin-bottom: 5px;
                }
                .stat-value {
                    font-size: 28px;
                    font-weight: bold;
                }
                .info-box {
                    background: #f9f9f9;
                    padding: 15px;
                    border-left: 4px solid #667eea;
                    border-radius: 5px;
                    font-size: 13px;
                    color: #666;
                }
                footer {
                    text-align: center;
                    margin-top: 20px;
                    padding-top: 20px;
                    border-top: 1px solid #eee;
                    color: #999;
                    font-size: 12px;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Pothole Detection System</h1>
                <p class="subtitle">Real-time Road Anomaly Detection with Raspberry Pi 5</p>
                
                <div class="video-container">
                    <img id="video" src="/frame" alt="Live Stream">
                </div>
                
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="stat-label">Frames/Sec</div>
                        <div class="stat-value" id="fps">0.0</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Total Frames</div>
                        <div class="stat-value" id="frames">0</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Current Detections</div>
                        <div class="stat-value" id="current">0</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Total Potholes</div>
                        <div class="stat-value" id="total">0</div>
                    </div>
                </div>
                
                <div class="info-box">
                    <strong>Status:</strong> Live Detection Active<br>
                    <strong>Model:</strong> ONNX YOLOv8 Pothole Detector<br>
                    <strong>Resolution:</strong> 640x480<br>
                    <strong>Updated:</strong> <span id="timestamp">-</span>
                </div>
                
                <footer>
                    Pothole Detection System v1.0 | Raspberry Pi 5 with Camera Module
                </footer>
            </div>
            
            <script>
                function updateStreamAndStats() {
                    // Update frame
                    var img = document.getElementById('video');
                    img.src = '/frame?' + new Date().getTime();
                    
                    // Update stats
                    fetch('/stats')
                        .then(r => r.json())
                        .then(data => {
                            document.getElementById('fps').textContent = data.fps.toFixed(1);
                            document.getElementById('frames').textContent = data.frame_count;
                            document.getElementById('total').textContent = data.total_potholes;
                            document.getElementById('current').textContent = data.current_detections;
                            document.getElementById('timestamp').textContent = new Date().toLocaleTimeString();
                        })
                        .catch(e => {
                            console.error('Error fetching stats:', e);
                            document.getElementById('video').src = '/frame?' + new Date().getTime();
                        });
                }
                
                // Update every 500ms
                setInterval(updateStreamAndStats, 500);
                updateStreamAndStats();
            </script>
        </body>
        </html>
        """.encode('utf-8')
        
        self.send_response(200)
        self.send_header('Content-type', 'text/html; charset=utf-8')
        self.send_header('Content-length', len(html))
        self.end_headers()
        self.wfile.write(html)
    
    def send_frame(self):
        """Send current frame as JPEG"""
        try:
            if self.detector is None or self.detector.current_frame is None:
                self.send_response(204)
                self.end_headers()
                return
            
            with self.detector.frame_lock:
                frame = self.detector.current_frame.copy() if self.detector.current_frame is not None else None
            
            if frame is None:
                self.send_response(204)
                self.end_headers()
                return
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            self.send_response(200)
            self.send_header('Content-type', 'image/jpeg')
            self.send_header('Content-length', len(buffer))
            self.end_headers()
            self.wfile.write(buffer.tobytes())
        except Exception as e:
            self.send_response(500)
            self.end_headers()
    
    def send_stats(self):
        """Send statistics as JSON"""
        try:
            stats = {
                'fps': self.detector.stats['fps'] if self.detector else 0,
                'frame_count': self.detector.stats['frame_count'] if self.detector else 0,
                'total_potholes': self.detector.stats['total_potholes'] if self.detector else 0,
                'current_detections': self.detector.stats['current_detections'] if self.detector else 0
            }
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(stats).encode())
        except Exception as e:
            self.send_response(500)
            self.end_headers()
    
    def log_message(self, format, *args):
        """Suppress log messages"""
        return


def find_model():
    """Find available ONNX model"""
    model_dir = Path(__file__).parent
    for model in ['best_slim_v21.onnx', 'best_slim.onnx', 'best.onnx']:
        model_path = model_dir / model
        if model_path.exists():
            logger.info(f"Found model: {model_path}")
            return model_path
    raise FileNotFoundError("No ONNX model found")


def start_http_server(detector, port=8080):
    """Start HTTP server for streaming"""
    StreamHandler.detector = detector
    server_address = ('', port)
    httpd = HTTPServer(server_address, StreamHandler)
    logger.info(f"HTTP streaming server started")
    logger.info(f"  Local:   http://localhost:{port}")
    logger.info(f"  Network: http://<raspberry-pi-ip>:{port}")
    httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description='Pothole Detection for Raspberry Pi 5')
    parser.add_argument('--input', type=str, default='0', help='Camera device (0) or video file path')
    parser.add_argument('--video', action='store_true', help='Input is a video file')
    parser.add_argument('--confidence', type=float, default=0.45, help='Detection confidence threshold')
    parser.add_argument('--port', type=int, default=8080, help='HTTP server port')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Pothole Detection System - Raspberry Pi 5")
    logger.info("=" * 60)
    
    try:
        # Find model
        model_path = find_model()
        
        # Initialize detector
        detector = PotholeDetectorStreamServer(
            model_path, 
            input_source=args.input,
            confidence=args.confidence,
            use_video=args.video
        )
        
        # Start capture thread
        capture_thread = threading.Thread(target=detector.capture_loop, daemon=True)
        capture_thread.start()
        
        # Wait a moment for first frame
        time.sleep(1)
        
        # Start HTTP server
        logger.info("\nStarting HTTP streaming server...")
        start_http_server(detector, port=args.port)
    
    except KeyboardInterrupt:
        logger.info("\nShutdown requested")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise


if __name__ == '__main__':
    main()
