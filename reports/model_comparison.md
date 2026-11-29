# Model Evaluation & Benchmark Report

## 1. Binary Image Classification (`224x224` Unseen Test Split)
Evaluated across three architectures trained on 2,662 training images (1,414 Birds, 1,248 Drones), validated on 442 images, and tested on 215 unseen images (121 Birds, 94 Drones):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `custom_cnn` | 0.8000 | 0.8120 | 0.7843 | 0.7895 | 143.37 |
| `mobilenetv2` | 0.9721 | 0.9716 | 0.9716 | 0.9716 | **87.05** |
| `efficientnetb0` | **0.9814** | **0.9811** | **0.9811** | **0.9811** | 124.20 |

### Key Findings (Classification)
* **Transfer Learning Gain:** Pretrained ImageNet feature extractors (`MobileNetV2` and `EfficientNetB0`) improved test accuracy by **+17.21% to +18.14%** over the from-scratch `custom_cnn` baseline while converging in less training time.
* **Production Model Selection:** `EfficientNetB0` achieved the strongest overall performance (**98.14% accuracy**, **0.9811 Macro F1**), while `MobileNetV2` provided a fast, lightweight alternative (**97.21% accuracy** in **87.05s**). Only the two top-performing transfer learning models (`efficientnetb0.keras` and `mobilenetv2.keras`) are packaged in `models/` for inference.

---

## 2. Real-Time Object Detection: YOLOv8n (`640x640` Unseen Test Split)
Trained for 30 epochs (`batch=16`, `AdamW`, mosaic disabled for the final 10 epochs) on 2,728 training images (3,923 bounding boxes), validated on 448 images, and evaluated on 224 unseen test images (273 bounding boxes + 9 empty background frames):

| Split / Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (All)** | 448 | 663 | 0.8570 | 0.7780 | 0.8330 | 0.5250 |
| **Test (All)** | 224 | 273 | **0.8193** | **0.7733** | **0.8125** | **0.5177** |
| **Test — Bird** | 121 | 177 | 0.7640 | 0.6780 | 0.7268 | 0.4360 |
| **Test — Drone** | 94 | 96 | 0.8740 | 0.8680 | **0.8983** | **0.5990** |

### Key Findings (Object Detection)
* **Generalization:** Unseen test `mAP@50` (`0.8125`) and `mAP@50-95` (`0.5177`) closely align with validation scores (`0.8330` and `0.5250`), confirming minimal overfitting.
* **Class-Level Performance:** Drone detection reached **0.8983 mAP@50** (`0.8680` recall) due to distinct structural geometry, whereas small-scale, distant bird silhouettes accounted for most false negatives (`0.6780` recall, `0.7268` mAP@50).
* **Inference Latency:** **4.7 ms/image** on Tesla T4 GPU (`8.6 GFLOPs`, `3.13M` fused parameters).

---

## 3. Architectural Trade-Off Summary

| Dimension | Image Classification (`EfficientNetB0`) | Object Detection (`YOLOv8n`) |
| :--- | :--- | :--- |
| **Output** | Single image-level class label + probability | Multiple bounding boxes (`xyxy`) + class + confidence |
| **Headline Test Score** | `98.14%` Accuracy / `0.9811` Macro F1 | `0.8125` mAP@50 / `0.5177` mAP@50-95 |
| **Multi-Target & Background Handling** | Assumes single centered target | Detects multiple overlapping targets & rejects empty skies |
| **Recommended Deployment** | Secondary verification on cropped regions of interest | Primary wide-field real-time aerial surveillance |