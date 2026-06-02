# XLPE Cable Aging Classification using Leakage Current and Deep Learning

## Overview

This project focuses on classifying the thermal aging condition of XLPE (Cross-Linked Polyethylene) cables using leakage current signals and recurrence plot (RP) representations. Leakage current signals are transformed into recurrence plot images, which are then used as input to various deep learning models for aging classification.

The objective is to provide a reliable and automated method for cable condition monitoring and early detection of insulation degradation.

---

## Motivation

XLPE cables are widely used in power transmission and distribution systems due to their excellent insulation properties and thermal stability. However, prolonged thermal stress degrades the insulation, resulting in increased leakage current and possible cable failure.

This work aims to utilize leakage current analysis and deep learning to classify different aging levels of XLPE cable insulation.

---

## Methodology

### Complete Pipeline

Leakage Current Signal
→ Disturbance Signal Extraction
→ Recurrence Plot Generation
→ Deep Learning Models
→ Aging Classification

### Aging Classes

* VL : Very Light Aging
* L : Light Aging
* M : Moderate Aging
* H : High Aging

---

## Deep Learning Models Used

* Custom CNN
* AlexNet
* VGG16
* ResNet50
* ConvNeXt
* DenseNet201

---

## Experimental Setup

The experimental setup consists of:

* High Voltage Test System
* XLPE Cable Sample
* Sensing Circuit
* Oscilloscope
* Data Acquisition System

Leakage current signals are recorded from thermally aged cable samples and used for further analysis.

---

## Results

| Model       | Accuracy (%) |
| ----------- | ------------ |
| AlexNet     | 98.125       |
| VGG16       | 98.125       |
| ResNet50    | 96.875       |
| ConvNeXt    | 96.875       |
| CustomCNN   | 95.625       |
| DenseNet201 | 93.750       |

### Key Observations

* VGG16 and AlexNet achieved the highest classification accuracy.
* Deep learning models successfully extracted aging-related features from recurrence plot images.
* t-SNE visualization showed good separation between aging classes.
* Small confusion was observed between intermediate aging levels due to gradual degradation behavior.

---

## Feature Visualization

t-SNE was used to visualize features extracted from the final layers of each model.

The visualization showed:

* Clear clustering of different aging classes.
* Strong feature separability for VGG16 and AlexNet.
* Better discrimination between highly aged and lightly aged cable samples.

---

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Scikit-Learn
* Matplotlib
* OpenCV

---

## Future Scope

* Real-time cable condition monitoring
* Testing under noisy environments
* Larger and more diverse datasets
* Integration with IoT-based monitoring systems
* Classification of additional insulation defects

---

## Author

Rahul Chouhan

Department of Electrical Engineering

Indian Institute of Technology (BHU), Varanasi
