#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QComboBox>
#include <QLabel>
#include <QMainWindow>
#include <QPushButton>
#include <QTimer>

#include <chrono>
#include <opencv2/opencv.hpp>

#include "../detector/DetectorWrapper.h"

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private slots:
    void refreshCameras();
    void startWebcam();
    void stopWebcam();
    void updateFrame();
    void openImage();

private:
    void displayMat(const cv::Mat& frame);

    QLabel* videoLabel;

    QPushButton* startButton;
    QPushButton* stopButton;
    QPushButton* imageButton;
    QPushButton* exitButton;
    QPushButton* refreshButton;

    QComboBox* cameraCombo;
    QTimer* timer;
    cv::VideoCapture cap;

    DetectorWrapper detector;
    bool detectorReady;

    int frameCount;
    int reportInterval;
    double totalProcessingMs;
    double totalInferenceMs;
    std::chrono::steady_clock::time_point reportStartTime;
    double reportStartCpuSeconds;
};

#endif
