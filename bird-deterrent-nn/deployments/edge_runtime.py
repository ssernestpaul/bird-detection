# Edge runtime template for optimized models (ONNX, TFLite, etc)
# Designed to run on resource-constrained devices like Raspberry Pi

import cv2
import argparse
import time
import os

# Note: Ultralytics handles ONNX directly, but for true edge you might use ONNXRuntime directly.
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Edge Runtime Bird Detection")
    parser.add_argument("--source", type=str, default="0", help="Camera index or path to video")
    parser.add_argument("--model", type=str, default="runs/detect/bird_unified/weights/best.onnx", help="Path to exported edge model")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    if not os.path.exists(args.model):
        print(f"[EDGE ERROR] Model not found at {args.model}. Please run src/export.py first.")
        return

    print(f"[EDGE INIT] Loading highly-optimized model: {args.model}")
    # The ultralytics YOLO class can transparently load ONNX or TFLite if the backend is installed.
    # For a completely dependency-free edge setup, one would use cv2.dnn or onnxruntime directly.
    model = YOLO(args.model)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[EDGE ERROR] Cannot open stream: {source}")
        return

    print("[EDGE RUNTIME] Starting inference loop...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()
        
        # Inference
        results = model(frame, conf=0.45, verbose=False)
        
        end_time = time.time()
        fps = 1.0 / (end_time - start_time)

        # Plot
        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f"Edge FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Edge Bird Deterrence", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
