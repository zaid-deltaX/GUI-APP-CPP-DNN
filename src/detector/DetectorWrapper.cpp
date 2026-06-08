#include "DetectorWrapper.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

// ─────────────────────────────────────────────────────────────────────────────
DetectorWrapper::DetectorWrapper()
    : inputWidth(640)
    , inputHeight(640)
    , confidenceThreshold(0.4f)
    , iouThreshold(0.45f)   // tightened from 0.5 – better duplicate suppression
    , lastInferenceTimeMs(0.0)
    , lastDetections(0)
{
}

// ─────────────────────────────────────────────────────────────────────────────
bool DetectorWrapper::initialize(
    const std::string& modelPath,
    const std::string& classesPath)
{
    // ── 1. Load class names ──────────────────────────────────────────────────
    std::cout << "Loading classes..." << std::endl;
    std::ifstream file(classesPath);
    if (!file.is_open())
    {
        std::cerr << "[DetectorWrapper] Cannot open class names file: "
                  << classesPath << "\n";
        return false;
    }

    std::string line;
    while (std::getline(file, line))
    {
        // Strip trailing \r so Windows-style files work on Linux
        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        if (!line.empty())
            classNames.push_back(line);
    }

    if (classNames.empty())
    {
        std::cerr << "[DetectorWrapper] Class names file is empty: "
                  << classesPath << "\n";
        return false;
    }

    // ── 2. Load ONNX model ───────────────────────────────────────────────────
    try
    {
        std::cout << "Loading ONNX..." << std::endl;
        net = cv::dnn::readNetFromONNX(modelPath);
    }
    catch (const std::exception& e)
    {
        std::cerr << "[DetectorWrapper] readNetFromONNX failed: "
                  << e.what()
                  << " (OpenCV " << CV_VERSION << ")\n";
        return false;
    }

    if (net.empty())
    {
        std::cerr << "[DetectorWrapper] Loaded net is empty.\n";
        return false;
    }

    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::cout << "Model loaded..." << std::endl;

    // ── 3. Warmup: run one forward pass so the first real frame is fast ──────
    {
        std::cout << "Starting warmup..." << std::endl;
        cv::Mat dummy = cv::Mat::zeros(inputHeight, inputWidth, CV_8UC3);
        float   dummyScale = 1.0f;
        cv::Mat blob = preprocess(dummy, dummyScale);
        net.setInput(blob);
        // net.forward(); // result discardede 
    }

    std::cout << "[DetectorWrapper] Ready. "
              << classNames.size() << " classes, model: " << modelPath << "\n";
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Letterbox resize: fit the frame inside inputWidth×inputHeight while keeping
// aspect ratio. Pad the remainder with black (top-left placement).
// Sets `scale` = factor to map blob-space coords → original-frame coords.
cv::Mat DetectorWrapper::preprocess(const cv::Mat& frame, float& scale) const
{
    const float scaleX = inputWidth  / static_cast<float>(frame.cols);
    const float scaleY = inputHeight / static_cast<float>(frame.rows);
    const float resizeScale = std::min(scaleX, scaleY);   // keep aspect ratio

    const int resizedW = static_cast<int>(frame.cols * resizeScale);
    const int resizedH = static_cast<int>(frame.rows * resizeScale);

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(resizedW, resizedH));

    // Pad to exact inputHeight × inputWidth
    cv::Mat padded = cv::Mat::zeros(inputHeight, inputWidth, CV_8UC3);
    resized.copyTo(padded(cv::Rect(0, 0, resizedW, resizedH)));

    scale = 1.0f / resizeScale;   // inverse: blob-space → original-space

    // BUG FIX: pass cv::Size() so blobFromImage does NOT resize again.
    // We already produced a 640×640 image above; a second resize would
    // stretch the letterbox padding and corrupt coordinates.
    return cv::dnn::blobFromImage(
        padded,
        1.0 / 255.0,    // normalize pixels to [0.0, 1.0]
        cv::Size(),     // ← no additional resize
        cv::Scalar(),   // no mean subtraction
        true,           // swapRB: BGR (OpenCV default) → RGB (YOLO trained on)
        false,          // no crop
        CV_32F
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// YOLOv8 ONNX output shape: [1, (4 + numClasses), numCandidates]
//   • 4 leading rows  = cx, cy, w, h  (in blob/padded-image coordinates)
//   • remaining rows  = per-class confidence scores (no separate objectness)
//
// Memory layout from net.forward() is row-major, so:
//   element [row][col] = data[row * numCandidates + col]
std::vector<DetectorWrapper::Detection> DetectorWrapper::postprocess(
    const cv::Mat& output,
    const cv::Size& originalSize,
    float scale) const
{
    // ── Validate output tensor shape ─────────────────────────────────────────
    // Expected: dims == 3, size = [1, 4+numClasses, numCandidates]
    if (output.dims != 3)
    {
        std::cerr << "[DetectorWrapper] Unexpected output dims: "
                  << output.dims << " (expected 3)\n";
        return {};
    }

    const int batchSize      = output.size[0]; // should be 1
    const int dimensions     = output.size[1]; // 4 + numClasses
    const int numCandidates  = output.size[2]; // typically 8400 for 640 input
    const int numClasses     = static_cast<int>(classNames.size());

    if (batchSize != 1 || dimensions != 4 + numClasses)
    {
        std::cerr << "[DetectorWrapper] Output shape mismatch: ["
                  << batchSize << ", " << dimensions << ", " << numCandidates
                  << "]. Expected [1, " << (4 + numClasses) << ", N].\n";
        return {};
    }

    const float* data = reinterpret_cast<const float*>(output.data);

    std::vector<int>      classIds;
    std::vector<float>    confidences;
    std::vector<cv::Rect> boxes;

    // ── Parse each candidate anchor ──────────────────────────────────────────
    for (int i = 0; i < numCandidates; ++i)
    {
        // Find the class with the highest score for this anchor
        float maxScore = 0.0f;
        int   classId  = -1;

        for (int c = 0; c < numClasses; ++c)
        {
            // Row (4+c), column i  →  index (4+c)*numCandidates + i
            const float score = data[(4 + c) * numCandidates + i];
            if (score > maxScore)
            {
                maxScore = score;
                classId  = c;
            }
        }

        if (maxScore < confidenceThreshold)
            continue;

        // cx, cy, w, h are in the padded-640×640 coordinate space
        const float cx = data[0 * numCandidates + i];
        const float cy = data[1 * numCandidates + i];
        const float w  = data[2 * numCandidates + i];
        const float h  = data[3 * numCandidates + i];

        // Convert center format → top-left format, then scale to original frame
        int left   = static_cast<int>((cx - 0.5f * w) * scale);
        int top    = static_cast<int>((cy - 0.5f * h) * scale);
        int width  = static_cast<int>(w * scale);
        int height = static_cast<int>(h * scale);

        // Clamp to frame boundaries
        left   = std::max(0, std::min(left,   originalSize.width  - 1));
        top    = std::max(0, std::min(top,    originalSize.height - 1));
        width  = std::max(1, std::min(width,  originalSize.width  - left));
        height = std::max(1, std::min(height, originalSize.height - top));

        classIds.push_back(classId);
        confidences.push_back(maxScore);
        boxes.emplace_back(left, top, width, height);
    }

    // ── Non-Maximum Suppression ──────────────────────────────────────────────
    std::vector<int> nmsIndices;
    cv::dnn::NMSBoxes(boxes, confidences, confidenceThreshold, iouThreshold, nmsIndices);

    std::vector<Detection> detections;
    detections.reserve(nmsIndices.size());

    for (int idx : nmsIndices)
    {
        detections.push_back({ classIds[idx], confidences[idx], boxes[idx] });
    }

    return detections;
}

// ─────────────────────────────────────────────────────────────────────────────
void DetectorWrapper::drawDetection(cv::Mat& frame, const Detection& det) const
{
    if (det.classId < 0 || det.classId >= static_cast<int>(classNames.size()))
        return;

    // Bounding box
    cv::rectangle(frame, det.box, cv::Scalar(0, 255, 0), 2);

    // Label text: "className  0.87"
    const std::string label =
        classNames[det.classId] + "  " + cv::format("%.2f", det.confidence);

    int      baseline = 0;
    cv::Size textSize = cv::getTextSize(
        label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);

    // Position the label background just above the box
    const int labelTop = std::max(0, det.box.y - textSize.height - 8);

    cv::rectangle(
        frame,
        cv::Point(det.box.x, labelTop),
        cv::Point(det.box.x + textSize.width + 2, det.box.y),
        cv::Scalar(0, 255, 0),
        cv::FILLED);

    cv::putText(
        frame,
        label,
        cv::Point(det.box.x + 1, std::max(textSize.height, det.box.y - 5)),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(0, 0, 0),
        1,
        cv::LINE_AA);
}

// ─────────────────────────────────────────────────────────────────────────────
cv::Mat DetectorWrapper::detect(const cv::Mat& frame)
{
    cv::Mat outputFrame = frame.clone();

    if (net.empty() || frame.empty())
        return outputFrame;

    // ── Preprocess ───────────────────────────────────────────────────────────
    float   scale = 1.0f;
    cv::Mat blob  = preprocess(frame, scale);

    // ── Forward pass ─────────────────────────────────────────────────────────
    net.setInput(blob);

    const auto t0  = std::chrono::steady_clock::now();
    cv::Mat output = net.forward();
    const auto t1  = std::chrono::steady_clock::now();

    lastInferenceTimeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    // ── Postprocess + draw ───────────────────────────────────────────────────
    const std::vector<Detection> detections =
        postprocess(output, frame.size(), scale);

    lastDetections = static_cast<int>(detections.size());

    for (const Detection& det : detections)
        drawDetection(outputFrame, det);

    return outputFrame;
}

// ─────────────────────────────────────────────────────────────────────────────
double DetectorWrapper::lastInferenceMs() const { return lastInferenceTimeMs; }
int    DetectorWrapper::lastDetectionCount() const { return lastDetections;   }