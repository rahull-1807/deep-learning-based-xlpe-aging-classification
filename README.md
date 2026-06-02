# XLPE Cable Aging Classification using Leakage Current and Deep Learning

## Overview

This project focuses on the classification of thermally aged XLPE (Cross-Linked Polyethylene) cable insulation using leakage current analysis and deep learning techniques.

Leakage current signals obtained from XLPE cable samples are transformed into Recurrence Plot (RP) images. These images are then used as input to deep learning models for automatic classification of cable aging levels.

The proposed approach helps in non-destructive condition monitoring of power cable insulation and enables early detection of insulation degradation.

---

## Experimental Setup

![Experimental Setup](assets/setup.png)

The experimental setup consists of:

* High Voltage AC Test System
* XLPE Cable Sample
* Leakage Current Sensing Circuit
* Oscilloscope
* Data Acquisition System

Leakage current signals are measured under different thermal aging conditions and recorded for further processing.

---

## Methodology

![Pipeline](assets/pipeline.png)

### Workflow

1. Leakage current signal acquisition
2. Signal preprocessing
3. Recurrence Plot generation
4. Deep learning model training
5. Aging level classification

The recurrence plot converts time-series leakage current signals into image representations suitable for deep learning analysis.

---

## Thermal Aging Classes

The dataset consists of four aging conditions:

| Class | Description    |
| ----- | -------------- |
| VL    | Very Low Aging |
| L     | Low Aging      |
| M     | Medium Aging   |
| H     | High Aging     |

As thermal aging increases, insulation degradation becomes more severe, causing larger leakage current distortion and non-linear behavior.

---

## Deep Learning Models Used

* Custom CNN
* AlexNet
* VGG16
* ResNet50
* ConvNeXt
* DenseNet201

---

## Classification Results

![Accuracy Comparison](assets/accuracy.png)

| Model       | Accuracy (%) |
| ----------- | ------------ |
| AlexNet     | 98.125       |
| VGG16       | 98.125       |
| ResNet50    | 96.875       |
| ConvNeXt    | 96.875       |
| CustomCNN   | 95.625       |
| DenseNet201 | 93.750       |

### Key Observations

* AlexNet and VGG16 achieved the highest classification accuracy.
* Transfer learning significantly improved performance.
* Deep learning models successfully extracted aging-related features from recurrence plots.
* High classification accuracy demonstrates the effectiveness of leakage current based diagnostics.

---

## Feature Visualization using t-SNE

![t-SNE Visualization](assets/tsne.png)

t-SNE was used to visualize features extracted from the deep learning models.

### Observations

* Distinct clusters are formed for different aging levels.
* Better separation indicates stronger feature extraction capability.
* VGG16 and AlexNet showed the clearest class separation.

---

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib
* Scikit-Learn

---

## Applications

* Condition monitoring of power cables
* Predictive maintenance
* Insulation health assessment
* Smart grid monitoring systems
* Early fault detection

---

## Future Scope

* Real-time online cable monitoring
* Larger industrial datasets
* Multi-fault classification
* Edge deployment for field monitoring
* Integration with IoT-based diagnostic systems

---

## Author

Rahul Chouhan

Department of Electrical Engineering

Indian Institute of Technology (BHU), Varanasi

---

## Repository Structure

```text
assets/      -> Figures and visualizations
results/     -> Classification reports and plots
src/         -> Deep learning training and evaluation scripts
tsne/        -> t-SNE visualization scripts
README.md    -> Project documentation
```
