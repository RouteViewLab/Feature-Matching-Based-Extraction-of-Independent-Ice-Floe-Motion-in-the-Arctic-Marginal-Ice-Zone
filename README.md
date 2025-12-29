# Feature-Matching-Based-Extraction-of-Independent-Ice-Floe-Motion-in-the-Arctic-Marginal-Ice-Zone
A framework for extracting independent ice floe motion in the Arctic MIZ using A-KAZE feature matching on MODIS imagery.
# Feature-Based Extraction of Independent Ice Floe Drift and Rotation (IIFME)

This repository contains the official implementation of the **IIFME (Independent Ice Floe Motion Extraction)** framework, as described in our paper. 

The algorithm integrates **Ice Floe Contour Masking** with **A-KAZE Feature Tracking** to extract high-precision motion data (drift and rotation) from time-series MODIS imagery in the Arctic Marginal Ice Zone (MIZ).

## 📋 Requirements

To run this code, you need the following environment:

### MATLAB
* **MATLAB R2020a** (or later)
  * *Used for initial ice floe contour extraction.*

### Python
* **Python 3.9**
* **Key Libraries:**
  * `numpy`
  * `matplotlib`
  * `gdal` (osgeo)
  * `opencv-python` (**Must be built with CUDA/GPU support for acceleration**)

> **Note:** Standard `pip install opencv-python` usually does not include CUDA support. Please ensure you have a GPU-supported build of OpenCV to utilize the hardware acceleration features in this project.

## 📂 Dataset

We provide a sample dataset located in the `Data/` directory to demonstrate the workflow. 

* **Source:** MODIS MOD09 (250m resolution).
* **Date:** Day 137 and Day 138 of 2020.
* **Files:**
  * `2020137.tif`: RGB composite (Band 1 & 2) for Day 137.
  * `2020138.tif`: RGB composite (Band 1 & 2) for Day 138.

## 🚀 Usage / Workflow

The processing pipeline consists of four main steps. Please follow the order below:

### Step 1: Preprocessing (RGB to Grayscale)
Convert the raw MODIS RGB images into grayscale format for segmentation.
* **Script:** `rgb to gray.py`
* **Input:** `2020137.tif`, `2020138.tif`
* **Output:** Grayscale images.

### Step 2: Ice Floe Contour Extraction
Extract the boundaries of individual ice floes using MATLAB.
* **Script:** `Ice Floe Contour Extraction.m`
* **Input:** Grayscale images from Step 1.
* **Output:** Contour data / Binary boundaries.

### Step 3: Projection & Mask Generation
Project the extracted contours, perform registration (co-registration), and binarize them into mask images.
* **Script:** `Projection.py`
* **Input:** Contour data from Step 2.
* **Output:** Geo-referenced binary mask images.

### Step 4: Motion Extraction (IIFME)
Extract independent ice floe motion (drift vectors and rotation angles) using the A-KAZE algorithm with the generated masks.
* **Script:** `AKAZE_Ice Floe Matching.py`
* **Input:** Original images and Mask images from Step 3.
* **Output:** Motion vectors (displacement and rotation).
