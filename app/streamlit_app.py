import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Aerial Bird vs. Drone Vision",
    page_icon="🛸",
    layout="wide"
)

st.title("Aerial Object Classification & Detection (Bird vs. Drone)")
st.markdown(
    "Compare **YOLOv8n Object Detection** (multi-object bounding-box localization) against "
    "**Transfer Learning Classifiers** (`EfficientNetB0` & `MobileNetV2`) on aerial imagery."
)

CLASS_NAMES = ["Bird", "Drone"]
IMG_SIZE = (224, 224)


@st.cache_resource
def load_yolo_model(path: str):
    return YOLO(path)


@st.cache_resource
def load_keras_model(path: str):
    return tf.keras.models.load_model(path)


# Sidebar Controls
st.sidebar.header("Pipeline Settings")
mode = st.sidebar.radio(
    "Select Task Mode",
    ["Object Detection (YOLOv8n)", "Image Classification (Transfer Learning)"]
)

if mode == "Object Detection (YOLOv8n)":
    conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05)
    iou_thresh = st.sidebar.slider("NMS IoU Threshold", 0.10, 0.90, 0.45, 0.05)
else:
    clf_choice = st.sidebar.selectbox(
        "Select Classifier Backbone",
        [
            "EfficientNetB0 (98.14% Test Acc)",
            "MobileNetV2 (97.21% Test Acc)"
        ]
    )

st.sidebar.markdown("---")
st.sidebar.caption("Unseen Test Benchmarks:")
st.sidebar.caption("• YOLOv8n: 0.8125 mAP@50 (Drone: 0.8983, Bird: 0.7268)")
st.sidebar.caption("• EfficientNetB0: 98.14% Acc | 0.9811 Macro F1")
st.sidebar.caption("• MobileNetV2: 97.21% Acc | 0.9716 Macro F1")

uploaded_file = st.file_uploader(
    "Upload an aerial image (JPG, JPEG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    if mode == "Object Detection (YOLOv8n)":
        yolo_path = "models/yolov8n_best.pt"
        if not os.path.exists(yolo_path):
            st.error(f"Model file not found at `{yolo_path}`.")
        else:
            model = load_yolo_model(yolo_path)
            results = model.predict(
                source=image,
                imgsz=640,
                conf=conf_thresh,
                iou=iou_thresh,
                verbose=False
            )
            annotated_rgb = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)
            with col2:
                st.subheader("YOLOv8n Detections")
                st.image(annotated_rgb, use_container_width=True)

            boxes = results[0].boxes
            if len(boxes) > 0:
                detections = []
                for box in boxes:
                    cls_id = int(box.cls[0])
                    detections.append({
                        "Class": model.names[cls_id],
                        "Confidence": round(float(box.conf[0]), 4),
                        "Bounding Box [x1, y1, x2, y2]": [round(float(v), 1) for v in box.xyxy[0]]
                    })
                st.subheader(f"Detected Instances ({len(detections)})")
                st.dataframe(detections, use_container_width=True)
            else:
                st.info("No birds or drones detected above the selected confidence threshold.")

    else:
        model_path = (
            "models/efficientnetb0.keras"
            if "EfficientNetB0" in clf_choice
            else "models/mobilenetv2.keras"
        )
        if not os.path.exists(model_path):
            st.error(f"Model file not found at `{model_path}`.")
        else:
            clf_model = load_keras_model(model_path)
            resized = image.resize(IMG_SIZE)
            img_array = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)

            preds = clf_model.predict(img_array, verbose=0)[0]
            if preds.shape[-1] == 1:
                drone_prob = float(preds[0])
                probs = {"Bird": 1.0 - drone_prob, "Drone": drone_prob}
            else:
                probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}

            pred_label = max(probs, key=probs.get)
            pred_conf = probs[pred_label]

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)
            with col2:
                st.subheader("Classification Result")
                st.metric("Predicted Class", pred_label, f"{pred_conf * 100:.2f}% confidence")
                st.bar_chart(probs)