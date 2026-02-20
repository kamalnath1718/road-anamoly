#!/usr/bin/env python3
"""
Camera-only pothole detection script.
Prefers picamera2 on Raspberry Pi; falls back to OpenCV camera but DOES NOT use video files.
Logs to stdout/stderr; displays a window if DISPLAY is set.
"""
import logging
import time
import sys
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort

# Try picamera2
try:
    from picamera2 import Picamera2
    HAS_PICAMERA2 = True
except Exception:
    HAS_PICAMERA2 = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('pothole_camera')

MODEL_PATH = Path('best_slim.onnx')
CONF_THRESHOLD = 0.45


def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    sess = ort.InferenceSession(str(model_path))
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape  # [1, 3, H, W]
    output_names = [o.name for o in sess.get_outputs()]
    logger.info(f"Loaded model {model_path} -> input: {input_shape}")
    return sess, input_name, input_shape, output_names


def init_camera():
    """Return tuple (source_type, cam_obj, width, height, fps)
    source_type: 'picam2' or 'opencv'
    cam_obj: Picamera2 instance or cv2.VideoCapture
    """
    if HAS_PICAMERA2:
        try:
            logger.info("Initializing picamera2...")
            picam2 = Picamera2()
            config = picam2.create_preview_configuration()
            picam2.configure(config)
            picam2.start()
            w = config['main']['size'][0]
            h = config['main']['size'][1]
            fps = 30
            logger.info(f"Camera ready (picamera2): {w}x{h} @ {fps}fps")
            return 'picam2', picam2, w, h, fps
        except Exception as e:
            logger.warning(f"picamera2 init failed: {e}")

    # Fallback to OpenCV camera
    logger.info("Initializing OpenCV camera (index 0)...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        for idx in range(1, 4):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                logger.info(f"OpenCV camera opened at index {idx}")
                break
        else:
            raise RuntimeError("No camera available (picamera2 not present and OpenCV camera failed)")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    logger.info(f"Camera ready (OpenCV): {w}x{h} @ {fps}fps")
    return 'opencv', cap, w, h, fps


def preprocess(frame, input_shape):
    _, c, h, w = input_shape
    img = cv2.resize(frame, (w, h))
    img = img.astype(np.float32) / 255.0
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    return img


def parse_outputs(outputs, frame_w, frame_h, model_w=320, model_h=320, conf_thresh=0.45):
    # outputs expected shape: [1,5,2100]
    out = outputs[0]
    if out.ndim == 3:
        out = out[0]
    # out shape now [5,2100]
    detections = []
    if out.shape[0] < 5:
        return detections
    xs = out[0]
    ys = out[1]
    ws = out[2]
    hs = out[3]
    confs = out[4]
    scale_x = frame_w / model_w
    scale_y = frame_h / model_h
    for x, y, w_, h_, c in zip(xs, ys, ws, hs, confs):
        if c < conf_thresh:
            continue
        cx = x * scale_x
        cy = y * scale_y
        ww = w_ * scale_x
        hh = h_ * scale_y
        x1 = int(cx - ww/2)
        y1 = int(cy - hh/2)
        x2 = int(cx + ww/2)
        y2 = int(cy + hh/2)
        detections.append((x1, y1, x2, y2, float(c)))
    return detections


def main():
    try:
        sess, input_name, input_shape, output_names = load_model(MODEL_PATH)
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        sys.exit(1)

    try:
        source_type, cam, w, h, fps = init_camera()
    except Exception as e:
        logger.error(f"Camera init failed: {e}")
        sys.exit(1)

    logger.info("Starting camera detection loop (camera-only)")
    last_time = time.time()
    frame_count = 0

    try:
        while True:
            frame = None
            if source_type == 'picam2':
                try:
                    arr = cam.capture_array()
                    if arr is None:
                        time.sleep(0.01)
                        continue
                    # picamera2 returns RGB or RGBA depending on config; normalize to BGR
                    if arr.shape[2] == 4:
                        frame = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                    else:
                        frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                except Exception as e:
                    logger.warning(f"picamera2 capture error: {e}")
                    break
            else:
                ret, frame = cam.read()
                if not ret or frame is None:
                    logger.warning("OpenCV camera read failed")
                    time.sleep(0.05)
                    continue

            frame_count += 1
            inp = preprocess(frame, input_shape)
            outputs = sess.run(output_names, {input_name: inp})
            dets = parse_outputs(outputs, frame.shape[1], frame.shape[0], model_w=320, model_h=320, conf_thresh=CONF_THRESHOLD)

            # Draw detections
            for (x1, y1, x2, y2, conf) in dets:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{conf:.2f}", (x1, max(y1-6,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            # FPS
            now = time.time()
            if now - last_time >= 1.0:
                fps = frame_count / (now - last_time)
                frame_count = 0
                last_time = now
                logger.info(f"FPS: {fps:.1f} | Detections: {len(dets)}")

            # Show window if display available
            try:
                cv2.imshow('Pothole Camera (press q to quit)', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            except Exception:
                # In case DISPLAY is not set or imshow fails, just continue
                pass

    finally:
        logger.info("Stopping camera")
        try:
            if source_type == 'picam2' and cam:
                cam.stop()
        except Exception:
            pass
        try:
            if source_type == 'opencv' and cam:
                cam.release()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
