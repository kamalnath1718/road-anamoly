#!/usr/bin/env python3
"""Run ONNX detector on video2 and play output with OpenCV."""
from test_onnx_auto import YOLOONNXDetector
import cv2
from pathlib import Path

# Process video2
print("=" * 70)
print("PROCESSING VIDEO2 WITH ONNX MODEL")
print("=" * 70)

detector = YOLOONNXDetector('best_slim_v21.onnx')
result = detector.process_video('video2.mp4', output_path='output_video2.mp4')

print("\n" + "=" * 70)
print("PLAYING OUTPUT WITH OPENCV")
print("=" * 70)

# Play output video
video_path = Path('output_video2.mp4')
if not video_path.exists():
    print(f"✗ Video not found: {video_path}")
    raise SystemExit(1)

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    print("✗ Failed to open video")
    raise SystemExit(1)

paused = False
print("Press 'q' to quit, 'p' to pause/resume")

while cap.isOpened():
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow('Video2 - Pothole Detection', frame)
    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    if key == ord('p'):
        paused = not paused

cap.release()
cv2.destroyAllWindows()

print("\n✓ Playback finished")
print(f"\nDetection Summary:")
print(f"  Total detections: {result['detections']}")
print(f"  Performance: {result['fps']:.1f} FPS")
