# Aerial Object Classification & Detection (Bird vs. Drone)

An end-to-end computer vision project comparing **whole-image binary classification** (`Custom CNN`, `MobileNetV2`, `EfficientNetB0`) and **real-time object detection** (`YOLOv8n`) to distinguish birds from unmanned aerial vehicles (drones) in aerial imagery.

## Repository Structure

```text
aerial_object_classification_detection/
├── app/
│   └── streamlit_app.py                # Interactive Streamlit web app (Detection + Classification)
├── models/
│   ├── efficientnetb0.keras            # Best image classifier (98.14% test accuracy)
│   ├── mobilenetv2.keras               # Fast transfer learning classifier (97.21% test accuracy)
│   └── yolov8n_best.pt                 # Trained YOLOv8n detector (0.8125 test mAP@50)
├── notebooks/
│   ├── 01_classification_pipeline.ipynb # Keras/TensorFlow training, augmentation & evaluation
│   └── 02_yolov8_detection.ipynb        # Ultralytics YOLOv8n training & unseen test evaluation
├── reports/
│   ├── plots/
│   │   ├── yolo/                       # YOLOv8n PR/F1 curves, confusion matrices & test batch grids
│   │   ├── cm_*.png                    # Classifier confusion matrices
│   │   ├── curves_*.png                # Classifier training/validation accuracy & loss curves
│   │   └── sample_images.png           # Dataset sample grid
│   ├── model_comparison.csv            # Classification test metrics
│   ├── yolo_test_metrics.csv           # YOLOv8n test metrics
│   └── model_comparison.md             # Full benchmark & error analysis report
├── requirements.txt
└── README.md
```

## Benchmark Results (Unseen Test Sets)

### 1. Binary Image Classification (`224x224`)
| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | 80.00% | 0.8120 | 0.7843 | 0.7895 | 143.37 |
| MobileNetV2 | 97.21% | 0.9716 | 0.9716 | 0.9716 | **87.05** |
| **EfficientNetB0** | **98.14%** | **0.9811** | **0.9811** | **0.9811** | 124.20 |

### 2. Object Detection (`YOLOv8n @ 640x640`)
| Target Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 | Inference (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | 224 | 273 | **0.8193** | **0.7733** | **0.8125** | **0.5177** | **4.7 ms** |
| Bird | 121 | 177 | 0.7640 | 0.6780 | 0.7268 | 0.4360 | — |
| Drone | 94 | 96 | 0.8740 | 0.8680 | **0.8983** | **0.5990** | — |

See [`reports/model_comparison.md`](reports/model_comparison.md) for detailed class-level error analysis and architectural trade-offs.

## Quickstart (Run Locally)

```bash
git clone https://github.com/Brian-Fernandes/aerial_object_classification_detection.git
cd aerial_object_classification_detection
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```