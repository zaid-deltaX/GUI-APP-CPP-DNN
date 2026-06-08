#ifndef DETECTORWRAPPER_H
#define DETECTORWRAPPER_H

#include <string>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>

class DetectorWrapper
{
public:
    DetectorWrapper();

    // Load the ONNX model and class names file.
    // Returns false on failure.
    bool initialize(
        const std::string& modelPath,
        const std::string& classesPath
    );

    // Run detection on a single frame.
    // Returns a new frame with bounding boxes drawn on it.
    cv::Mat detect(const cv::Mat& frame);

    // Time taken by net.forward() on the last detect() call, in milliseconds.
    double lastInferenceMs() const;

    // Number of detections surviving NMS on the last detect() call.
    int lastDetectionCount() const;

private:
    struct Detection
    {
        int       classId;
        float     confidence;
        cv::Rect  box;
    };

    // Letterbox-resize frame to inputWidth x inputHeight, build DNN blob.
    // Writes the scale factor (blob-space → original-space) into `scale`.
    cv::Mat preprocess(const cv::Mat& frame, float& scale) const;

    // Parse the raw network output tensor and apply NMS.
    // `scale`       – from preprocess()
    // `originalSize`– frame.size() before preprocessing
    std::vector<Detection> postprocess(
        const cv::Mat& output,
        const cv::Size& originalSize,
        float scale
    ) const;

    // Draw one detection on `frame` in-place.
    void drawDetection(cv::Mat& frame, const Detection& det) const;

    cv::dnn::Net             net;
    std::vector<std::string> classNames;

    int   inputWidth;
    int   inputHeight;
    float confidenceThreshold;
    float iouThreshold;

    double lastInferenceTimeMs;
    int    lastDetections;
};

#endif // DETECTORWRAPPER_H