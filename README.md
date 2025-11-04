# Soft Computing - Computer Vision Projects

This repository contains two computer vision projects developed for the Soft Computing course, demonstrating object detection and counting techniques using OpenCV.

## Projects Overview

### 1. Duck Counter 
**Image-based object counting using edge detection and binarization techniques**

Two different approaches for counting ducks in images:
- **Method 1**: Edge Detection with Canny + Morphological Operations
- **Method 2**: Otsu's Thresholding + Hierarchical Contour Analysis

**Key Features:**
- Center cropping and Gaussian blur preprocessing
- Adaptive contour filtering based on area
- ROI (Region of Interest) based detection
- Performance evaluation with MAE and MSE metrics

### 2. Buzzy Beetle Counter
**Video-based object tracking and boundary crossing detection**

Real-time tracking of blue creatures (Buzzy Beetles) crossing a boundary in video streams.

**Key Features:**
- Background subtraction using MOG2
- HSV color space filtering for blue objects
- Object tracking across frames with distance-based matching
- Boundary crossing detection and counting
- Visual feedback with bounding boxes and annotations

## Methodology

### Duck Counter

**Method 1: Edge Detection**
1. Load and crop image to center region
2. Apply Gaussian blur (15x15 kernel)
3. Canny edge detection
4. Morphological operations (dilation → erosion → dilation)
5. Contour detection with size and position filtering
6. Adaptive area-based filtering

**Method 2: Binarization**
1. Load image and convert to grayscale
2. Otsu's thresholding for binarization
3. Binary inversion
4. Morphological operations (erosion + dilation)
5. Hierarchical contour detection
6. ROI-based filtering with area constraints

### Buzzy Beetle Counter

1. Background subtraction (MOG2)
2. HSV color space conversion and blue color masking
3. Mask combination (foreground + color)
4. Contour detection with size filtering
5. Object tracking with distance-based matching
6. Boundary crossing detection and counting

## Results

Both projects include comprehensive evaluation:
- **MAE (Mean Absolute Error)** - Average counting error
- **MSE (Mean Squared Error)** - Squared error metric
- Comparison tables showing true vs. detected counts
- Visual plots for performance analysis

## Technologies Used

- **OpenCV (cv2)** - Image and video processing
- **NumPy** - Numerical operations
- **Pandas** - Data manipulation and analysis
- **Matplotlib** - Visualization
- **scikit-learn** - Metrics calculation
