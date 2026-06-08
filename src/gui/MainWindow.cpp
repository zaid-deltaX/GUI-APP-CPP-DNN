#include "MainWindow.h"

#include <QFileDialog>
#include <QHBoxLayout>
#include <QImage>
#include <QMessageBox>
#include <QPixmap>
#include <QVBoxLayout>

#include <opencv2/core/utils/logger.hpp>

#include <iostream>
#include <string>
#include <sys/resource.h>

namespace
{
double processCpuSeconds()
{
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);

    return usage.ru_utime.tv_sec
        + usage.ru_utime.tv_usec / 1000000.0
        + usage.ru_stime.tv_sec
        + usage.ru_stime.tv_usec / 1000000.0;
}
}

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent),
      detectorReady(false),
      frameCount(0),
      reportInterval(30),
      totalProcessingMs(0.0),
      totalInferenceMs(0.0),
      reportStartTime(std::chrono::steady_clock::now()),
      reportStartCpuSeconds(processCpuSeconds())

{
      cv::utils::logging::setLogLevel(
        cv::utils::logging::LOG_LEVEL_ERROR
    );
    QWidget* centralWidget = new QWidget(this);
    setCentralWidget(centralWidget);

    setWindowTitle("YOLOv8 Object Detection - OpenCV DNN");
    resize(1200, 800);

    videoLabel = new QLabel("Camera Feed");
    videoLabel->setMinimumSize(1000, 650);
    videoLabel->setAlignment(Qt::AlignCenter);
    videoLabel->setStyleSheet("border: 1px solid black;");

    cameraCombo = new QComboBox();
    refreshButton = new QPushButton("Refresh Cameras");
    startButton = new QPushButton("Start Webcam");
    stopButton = new QPushButton("Stop Webcam");
    imageButton = new QPushButton("Open Image");
    exitButton = new QPushButton("Exit");

    QHBoxLayout* topLayout = new QHBoxLayout();
    topLayout->addWidget(cameraCombo);
    topLayout->addWidget(refreshButton);

    QHBoxLayout* buttonLayout = new QHBoxLayout();
    buttonLayout->addWidget(startButton);
    buttonLayout->addWidget(stopButton);
    buttonLayout->addWidget(imageButton);
    buttonLayout->addWidget(exitButton);

    QVBoxLayout* mainLayout = new QVBoxLayout();
    mainLayout->addLayout(topLayout);
    mainLayout->addWidget(videoLabel);
    mainLayout->addLayout(buttonLayout);
    centralWidget->setLayout(mainLayout);

    timer = new QTimer(this);

    connect(refreshButton, &QPushButton::clicked, this, &MainWindow::refreshCameras);
    connect(startButton, &QPushButton::clicked, this, &MainWindow::startWebcam);
    connect(stopButton, &QPushButton::clicked, this, &MainWindow::stopWebcam);
    connect(imageButton, &QPushButton::clicked, this, &MainWindow::openImage);
    connect(exitButton, &QPushButton::clicked, this, &MainWindow::close);
    connect(timer, &QTimer::timeout, this, &MainWindow::updateFrame);

    refreshCameras();

    const std::string projectDir = APP_SOURCE_DIR;
    const auto modelLoadStart = std::chrono::steady_clock::now();


    detectorReady = detector.initialize(
        projectDir + "/models/yolov8n.onnx",
        projectDir + "/yaml/coco.names"
    );

    const auto modelLoadEnd = std::chrono::steady_clock::now();
    const double modelLoadMs = std::chrono::duration<double, std::milli>(
        modelLoadEnd - modelLoadStart
    ).count();

    std::cout
        << "[C++ DNN] OpenCV DNN model load | model=" << projectDir << "/models/yolov8n.onnx"
        << " | load_ms=" << modelLoadMs
        << " | ready=" << (detectorReady ? "true" : "false")
        << std::endl;

    if(!detectorReady)
    {
        QMessageBox::warning(
            this,
            "YOLO Initialization",
            "Failed to load YOLO model with OpenCV DNN. Check the console for the OpenCV importer error."
        );
    }

    std::cout << "[C++ DNN] Application initialized" << std::endl;
}

MainWindow::~MainWindow()
{
    stopWebcam();
}


void MainWindow::refreshCameras()
{
    cameraCombo->clear();

    for(int i = 0; i < 3; i++)
    {
        cv::VideoCapture test(i, cv::CAP_V4L2);

        if(test.isOpened())
        {
            cameraCombo->addItem(QString("Camera %1").arg(i), i);
            test.release();
        }
    }
}

void MainWindow::startWebcam()
{
    stopWebcam();

    int cameraIndex = cameraCombo->currentData().toInt();
    cap.open(cameraIndex, cv::CAP_V4L2);

    if(!cap.isOpened())
    {
        QMessageBox::warning(this, "Camera Error", "Unable to open selected camera.");
        return;
    }

    frameCount = 0;
    totalProcessingMs = 0.0;
    totalInferenceMs = 0.0;
    reportStartTime = std::chrono::steady_clock::now();
    reportStartCpuSeconds = processCpuSeconds();

    std::cout << "[C++ DNN] Webcam started | camera=" << cameraIndex << std::endl;

    timer->start(30);
}

void MainWindow::stopWebcam()
{
    timer->stop();

    if(cap.isOpened())
    {
        cap.release();
        std::cout << "[C++ DNN] Webcam stopped" << std::endl;
    }
}

void MainWindow::updateFrame()
{
    if(!cap.isOpened())
    {
        return;
    }

    const auto frameStartTime = std::chrono::steady_clock::now();

    cv::Mat frame;
    cap >> frame;

    if(frame.empty())
    {
        return;
    }

    if(detectorReady)
    {
        frame = detector.detect(frame);
    }

    displayMat(frame);

    const auto frameEndTime = std::chrono::steady_clock::now();
    const double frameTimeMs = std::chrono::duration<double, std::milli>(
        frameEndTime - frameStartTime
    ).count();

    frameCount++;
    totalProcessingMs += frameTimeMs;

    if(detectorReady)
    {
        totalInferenceMs += detector.lastInferenceMs();
    }

    if(frameCount % reportInterval == 0)
    {
        const auto now = std::chrono::steady_clock::now();
        const double elapsedSeconds = std::chrono::duration<double>(
            now - reportStartTime
        ).count();
        const double fps = elapsedSeconds > 0.0 ? reportInterval / elapsedSeconds : 0.0;
        const double avgFrameMs = totalProcessingMs / reportInterval;
        const double avgInferenceMs = totalInferenceMs / reportInterval;
        const double currentCpuSeconds = processCpuSeconds();
        const double cpuMs = (currentCpuSeconds - reportStartCpuSeconds) * 1000.0;

        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
        const double memoryMb = usage.ru_maxrss / 1024.0;

        std::cout
            << "[C++ DNN] Webcam performance | frames=" << frameCount
            << " | fps=" << fps
            << " | avg_frame_ms=" << avgFrameMs
            << " | avg_inference_ms=" << avgInferenceMs
            << " | detections=" << detector.lastDetectionCount()
            << " | cpu_ms=" << cpuMs
            << " | max_rss_mb=" << memoryMb
            << std::endl;

        reportStartTime = now;
        reportStartCpuSeconds = currentCpuSeconds;
        totalProcessingMs = 0.0;
        totalInferenceMs = 0.0;
    }
}

void MainWindow::openImage()
{
    QString fileName = QFileDialog::getOpenFileName(
        this,
        "Open Image",
        "",
        "Images (*.png *.jpg *.jpeg *.bmp)"
    );

    if(fileName.isEmpty())
    {
        return;
    }

    cv::Mat image = cv::imread(fileName.toStdString());

    if(image.empty())
    {
        QMessageBox::warning(this, "Image Error", "Unable to load image.");
        return;
    }

    if(detectorReady)
    {
        const auto imageStartTime = std::chrono::steady_clock::now();
        image = detector.detect(image);
        const auto imageEndTime = std::chrono::steady_clock::now();

        const double totalMs = std::chrono::duration<double, std::milli>(
            imageEndTime - imageStartTime
        ).count();

        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
        const double memoryMb = usage.ru_maxrss / 1024.0;
        const double cpuSeconds = processCpuSeconds();

        std::cout
            << "[C++ DNN] Image performance | file=" << fileName.toStdString()
            << " | total_ms=" << totalMs
            << " | inference_ms=" << detector.lastInferenceMs()
            << " | detections=" << detector.lastDetectionCount()
            << " | process_cpu_s=" << cpuSeconds
            << " | max_rss_mb=" << memoryMb
            << std::endl;
    }

    displayMat(image);
}

void MainWindow::displayMat(const cv::Mat& frame)
{
    cv::Mat rgbFrame;
    cv::cvtColor(frame, rgbFrame, cv::COLOR_BGR2RGB);

    QImage image(
        rgbFrame.data,
        rgbFrame.cols,
        rgbFrame.rows,
        rgbFrame.step,
        QImage::Format_RGB888
    );

    videoLabel->setPixmap(
        QPixmap::fromImage(image).scaled(
            videoLabel->size(),
            Qt::KeepAspectRatio,
            Qt::SmoothTransformation
        )
    );
}
