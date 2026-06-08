cmake_minimum_required(VERSION 3.16)

project(edgeai-app-dnn)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

# Force OpenCV 4.13 from /usr/local
set(OpenCV_DIR "/usr/local/lib/cmake/opencv4")

find_package(Qt5 REQUIRED COMPONENTS Widgets)
find_package(OpenCV 4.13 REQUIRED)

message(STATUS "OpenCV Version: ${OpenCV_VERSION}")
message(STATUS "OpenCV Include Dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV Libraries: ${OpenCV_LIBS}")

add_executable(
    edgeai-app-dnn
    src/main.cpp
    src/gui/MainWindow.cpp
    src/detector/DetectorWrapper.cpp
)

target_include_directories(
    edgeai-app-dnn
    PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        src/gui
        src/detector
)

target_compile_definitions(
    edgeai-app-dnn
    PRIVATE
        APP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(
    edgeai-app-dnn
    PRIVATE
        Qt5::Widgets
        ${OpenCV_LIBS}
)