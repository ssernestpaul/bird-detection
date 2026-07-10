# Vision-Based Bird Deterrence System

## Abstract/Overview
A real-time, highly efficient computer vision system designed to identify specific avian species that threaten agricultural yields or property. The system utilizes a unified, single-stage YOLOv8 Nano (`yolov8n`) architecture to detect and classify birds simultaneously with high precision, eliminating the overhead of secondary classification models.

> **Hardware Note:** While we trained a robust neural network on thousands of images, the underlying architecture (`yolov8n.pt`) is extremely lightweight. This "Nano" model is specifically designed for high-speed inference. When optimized using frameworks like ONNX or TensorRT, this system can successfully run in real-time on resource-constrained hardware such as a Raspberry Pi 4/5 or Jetson Nano, making it viable for field deployments.

## System Architecture Diagram
```mermaid
graph TD
    A[Camera Feed / Video Source] --> B[YOLOv8n Neural Network]
    B --> C{Bird Detected?}
    C -- Yes --> D[Bounding Box & Classification]
    D --> E[Trigger Deterrence Mechanism]
    C -- No --> A
```

## Optimization Matrix
| Model Architecture | Parameters | Input Size | Speed (Inference/img) | Accuracy (mAP50-95) |
|--------------------|------------|------------|-----------------------|---------------------|
| Two-Stage (YOLO + MobileNetV2) | >5.5M      | 224x224 (Cropped) | ~15ms | Unstable |
| **Unified YOLOv8n (Current)** | **3.0M** | **640x640 (Full)** | **~3.2ms** | **0.653** |

## Species Limitation Notice
> **IMPORTANT**: This neural network has been explicitly trained and calibrated *only* for the following specific species:
> - Crows
> - Mynahs
> - Parakeets
> - Peacocks
> - Pigeons
> - Sparrows
>
> Any other bird species outside of this training distribution will not be identified correctly. Expanding the model's knowledge requires sourcing new datasets and retraining the system on those specific targets. 

## Running the Pipeline

### Inference
To run real-time inference on a video source or webcam:
```bash
# Webcam inference
python src/inference.py --source 0

# Video inference
python src/inference.py --source /path/to/video.mp4

# Batch processing a folder of videos
python src/inference.py --folder /path/to/folder --save-dir results/
```

### Training
To retrain the model on new data:
```bash
python src/train.py
```

### Datasets & Weights
Raw image datasets and massive binary weight files (`.pt`, `.onnx`) are deliberately excluded from this repository via `.gitignore` to maintain version control integrity and prevent bloat. If you need the raw dataset, please reach out to the repository maintainer for the hosted dataset link (e.g., Roboflow or Kaggle).
