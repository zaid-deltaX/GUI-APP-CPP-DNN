# EdgeAI YOLOv8 OpenCV DNN App

A C++/Qt desktop app for testing YOLOv8 inference through OpenCV DNN. This project mirrors the Qt GUI and performance logging used by the C++ ONNX Runtime app, but the detector backend uses `cv::dnn::readNetFromONNX()` and `net.forward()`.

![Home page](screenshots/home_page.png)

![Live inferencing](screenshots/live_inferencing.png)


## Features

- Real-time webcam object detection
- Static image detection through a file picker
- YOLOv8 ONNX Runtime inference on CPU
- COCO class labels with confidence scores
- Camera refresh and camera selection controls
- Console performance metrics for FPS, inference latency, CPU time, and memory use

## Project Structure

```text
.
├── CMakeLists.txt
├── models/
│   └── yolov8n.onnx
├── onnxruntime-linux-x64-1.20.1/
├── screenshots/
│   ├── home_page.png
│   └── live_inferencing.png
├── src/
│   ├── detector/
│   ├── gui/
│   └── main.cpp
└── yaml/
    └── coco.names
```

## Requirements

- Linux x86_64
- CMake 3.16 or newer
- C++17 compiler
- Qt5 Widgets
- OpenCV
- ONNX Runtime 1.20.1

## Build

```bash
cmake -S . -B build
cmake --build build -j$(nproc)
```

## Run

```bash
./build/edgeai-app-dnn
```

The app loads:

- Model: `models/yolov8n.onnx`
- Classes: `yaml/coco.names`


## Performance Logs

When the model is supported by the installed OpenCV version, the app prints:

```text
[C++ DNN] OpenCV DNN model load | model=... | load_ms=... | ready=true
[C++ DNN] Webcam performance | frames=30 | fps=... | avg_frame_ms=... | avg_inference_ms=... | detections=... | cpu_ms=... | max_rss_mb=...
[C++ DNN] Image performance | file=... | total_ms=... | inference_ms=... | detections=... | process_cpu_s=... | max_rss_mb=...
```

## Compatibility Note

On this machine, OpenCV reports version `4.5.4`. That version builds the app successfully, but fails to import the tested YOLOv8 ONNX graph with an ONNX importer error in the YOLOv8 head.

This is still useful for the comparison report: it documents that the OpenCV DNN path has stricter ONNX compatibility requirements than ONNX Runtime or Python Ultralytics. For a full DNN runtime benchmark, use a newer OpenCV build with better YOLOv8 ONNX support, or provide an OpenCV-DNN-compatible YOLO export.
