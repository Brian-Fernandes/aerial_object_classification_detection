import base64
import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO
import pandas as pd

st.set_page_config(
    page_title="Aerial Bird vs. Drone Vision Lab",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------------------
# New: Injecting Sky & Silhouettes Backdrop 
# ------------------------------------------------------------------------------
def set_sky_background(image_path: str):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            data = f.read()
        base64_image = base64.b64encode(data).decode()
        
        # We apply an opacity layer and overlay so the dark theme remains highly readable
        background_css = f"""
        <style>
            [data-testid="stAppViewContainer"] {{
                background-image: linear-gradient(rgba(15, 23, 42, 0.85), rgba(15, 23, 42, 0.88)), 
                                  url("data:image/png;base64,{base64_image}");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}
            
            /* Give the sidebar a glassmorphism feel that stands out from the backdrop */
            [data-testid="stSidebar"] {{
                background-color: rgba(15, 23, 42, 0.95) !important;
                border-right: 1px solid rgba(255, 255, 255, 0.1);
            }}
            
            /* Enhance readability of standard containers and cards on top of the backdrop */
            .metric-card {{
                background-color: rgba(30, 41, 59, 0.85) !important;
                backdrop-filter: blur(10px);
                border-left: 5px solid #00C896;
                padding: 15px;
                border-radius: 8px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.05);
            }}
            
            .main-title {{
                font-weight: 800;
                background: linear-gradient(90deg, #00C896, #3B82F6);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }}
        </style>
        """
        st.markdown(background_css, unsafe_allow_html=True)

# Run the background loader
set_sky_background("assets/sky_backdrop.png")

# ------------------------------------------------------------------------------
# Rest of your app/streamlit_app.py continues below...
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="Aerial Bird vs. Drone Classification & DetectionS",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom dark-theme-friendly CSS for polish
st.markdown("""
<style>
    .metric-card {
        background-color: #1E293B;
        border-left: 5px solid #00C896;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .main-title {
        font-weight: 800;
        background: linear-gradient(90deg, #00C896, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <div style="font-size: 2.6rem; font-weight: 800; line-height: 1.2; margin-bottom: 0.5rem;">
        🛸 <span class="main-title">Aerial Bird vs. Drone Classification & Detection</span>
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown(
    "Identify, localize, and classify airborne objects using benchmarked CV models. "
    "Switch between detection, classification, and benchmark modes below."
)

CLASS_NAMES = ["Bird", "Drone"]
IMG_SIZE = (224, 224)

# ------------------------------------------------------------------------------
# 1. Resource Caching
# ------------------------------------------------------------------------------
@st.cache_resource
def load_yolo_model(path: str):
    if os.path.exists(path):
        return YOLO(path)
    return None

@st.cache_resource
def load_keras_model(path: str):
    if os.path.exists(path):
        return tf.keras.models.load_model(path)
    return None

# Load Models
yolo_model = load_yolo_model("models/yolov8n_best.pt")
effnet_model = load_keras_model("models/efficientnetb0.keras")
mobilenet_model = load_keras_model("models/mobilenetv2.keras")

# ------------------------------------------------------------------------------
# 2. Sidebar Controls
# ------------------------------------------------------------------------------
st.sidebar.header("🔧 Pipeline Settings")
task_mode = st.sidebar.selectbox(
    "Select Workflow",
    [
        "🔍 Single-Model Inference",
        "⚔️ Side-by-Side Model Comparison",
        "📊 Interactive Benchmark Dashboard"
    ]
)
st.sidebar.markdown("---")
# ------------------------------------------------------------------------------
# 3. Mode Logic
# ------------------------------------------------------------------------------
if task_mode == "📊 Interactive Benchmark Dashboard":
    st.header("📊 Interactive Benchmark Dashboard")
    st.markdown("Inspect precision-recall curves, training history, and side-by-side metric tables.")
    
    tab1, tab2 = st.tabs(["🏆 Pipeline Metric Comparisons", "📈 Evaluation & Curve Plots"])
    
    with tab1:
        st.subheader("Image Classification Models vs. YOLOv8n Detector")
        # Load Comparison Table
        if os.path.exists("reports/model_comparison.csv"):
            clf_df = pd.read_csv("reports/model_comparison.csv")
            st.markdown("**Classification Split (215 unseen crops)**")
            st.dataframe(clf_df, use_container_width=True, hide_index=True)
        else:
            st.info("Missing `reports/model_comparison.csv`. Run pipelines to yield standard CSV.")
            
        if os.path.exists("reports/yolo_test_metrics.csv"):
            yolo_df = pd.read_csv("reports/yolo_test_metrics.csv")
            st.markdown("**YOLOv8n Object Detection Split (224 unseen scenes)**")
            st.dataframe(yolo_df, use_container_width=True, hide_index=True)
        else:
            st.info("Missing `reports/yolo_test_metrics.csv`.")
            
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Training Progress & Metrics")
            if os.path.exists("reports/plots/curves_efficientnetb0.png"):
                st.image("reports/plots/curves_efficientnetb0.png", caption="EfficientNetB0 Training Curves", use_container_width=True)
            if os.path.exists("reports/plots/yolo/train_results.png"):
                st.image("reports/plots/yolo/train_results.png", caption="YOLOv8n Detection Progress", use_container_width=True)
        with col2:
            st.subheader("Confusion Matrices & Errors")
            if os.path.exists("reports/plots/cm_efficientnetb0.png"):
                st.image("reports/plots/cm_efficientnetb0.png", caption="EfficientNetB0 Confusion Matrix", use_container_width=True)
            if os.path.exists("reports/plots/yolo/test_confusion_matrix.png"):
                st.image("reports/plots/yolo/test_confusion_matrix.png", caption="YOLOv8n Test Confusion Matrix", use_container_width=True)

else:
    # --------------------------------------------------------------------------
    # 4. Built-in Test Assets (One-Click Sample Picker)
    # --------------------------------------------------------------------------
    st.subheader("📥 Upload Scene or Select Demo Asset")
    
    # Check for test/train grid batch frames as good sample alternatives
    sample_options = {
        "None (Upload my own image)": None,
        "Ambiguous Aerial Collage": "reports/plots/sample_images.png",
        "YOLO Test Set Visual Case 0": "reports/plots/yolo/test_val_batch0_labels.jpg",
        "YOLO Test Set Visual Case 1": "reports/plots/yolo/test_val_batch1_labels.jpg",
        "YOLO Test Set Visual Case 2": "reports/plots/yolo/test_val_batch2_labels.jpg"
    }
    
    # Display only available images
    available_samples = {k: v for k, v in sample_options.items() if v is None or os.path.exists(v)}
    sample_choice = st.selectbox("🎯 Want to try a demo image quickly? Choose below:", list(available_samples.keys()))
    
    image_to_process = None
    uploaded_file = st.file_uploader("Or, drag & drop a custom image:", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        image_to_process = Image.open(uploaded_file).convert("RGB")
    elif available_samples[sample_choice] is not None:
        image_to_process = Image.open(available_samples[sample_choice]).convert("RGB")
        st.success(f"Running on selected sample: `{sample_choice}`")

    if image_to_process is not None:
        # Single-Model Inference Flow
        if task_mode == "🔍 Single-Model Inference":
            sub_mode = st.radio("Pipeline Mode:", ["Object Detection (YOLOv8n)", "Classifier Backbone (Keras)"], horizontal=True)
            
            if sub_mode == "Object Detection (YOLOv8n)":
                if yolo_model is None:
                    st.error("Missing `models/yolov8n_best.pt`. Please upload the weights first.")
                else:
                    conf = st.sidebar.slider("Conf Threshold", 0.10, 0.90, 0.35, 0.05)
                    iou = st.sidebar.slider("NMS IoU Threshold", 0.10, 0.90, 0.45, 0.05)
                    
                    results = yolo_model.predict(source=image_to_process, imgsz=640, conf=conf, iou=iou, verbose=False)
                    annotated = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
                    
                    boxes = results[0].boxes
                    num_birds = sum(1 for b in boxes if int(b.cls[0]) == 0)
                    num_drones = sum(1 for b in boxes if int(b.cls[0]) == 1)
                    
                    # Interactively rendered summary metrics
                    kpi1, kpi2, kpi3 = st.columns(3)
                    with kpi1:
                        st.markdown(f"<div class='metric-card'><h4>🎯 Total Objects</h4><h2>{len(boxes)}</h2></div>", unsafe_allow_html=True)
                    with kpi2:
                        st.markdown(f"<div class='metric-card' style='border-left-color: #3B82F6;'><h4>🦅 Birds Detected</h4><h2>{num_birds}</h2></div>", unsafe_allow_html=True)
                    with kpi3:
                        st.markdown(f"<div class='metric-card' style='border-left-color: #EF4444;'><h4>🛸 Drones Detected</h4><h2>{num_drones}</h2></div>", unsafe_allow_html=True)
                        
                    st.write("") # Margin
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("Original Image")
                        st.image(image_to_process, use_container_width=True)
                    with col2:
                        st.subheader("YOLOv8n Detections")
                        st.image(annotated, use_container_width=True)
                        
                    if len(boxes) > 0:
                        rows = []
                        for b in boxes:
                            cls_id = int(b.cls[0])
                            rows.append({
                                "Target Class": yolo_model.names[cls_id],
                                "Certainty score": f"{float(b.conf[0]):.4f}",
                                "Box region [x1, y1, x2, y2]": [round(float(v), 1) for v in b.xyxy[0]]
                            })
                        st.markdown("### Box Predictions Map")
                        st.dataframe(rows, use_container_width=True)
                    else:
                        st.info("Nothing spotted above the selected confidence threshold.")
            
            else: # Classification
                clf_picker = st.radio("Classifier:", ["EfficientNetB0 (98.14%)", "MobileNetV2 (97.21%)"], horizontal=True)
                active_model = effnet_model if "EfficientNetB0" in clf_picker else mobilenet_model
                
                if active_model is None:
                    st.error("Missing selected Keras model. Ensure it is copied to the `models/` directory.")
                else:
                    resized = image_to_process.resize(IMG_SIZE)
                    array = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
                    
                    preds = active_model.predict(array, verbose=0)[0]
                    if preds.shape[-1] == 1:
                        drone_p = float(preds[0])
                        probs = {"Bird": 1.0 - drone_p, "Drone": drone_p}
                    else:
                        probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
                        
                    winner = max(probs, key=probs.get)
                    confidence_pct = probs[winner] * 100
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("Original Image")
                        st.image(image_to_process, use_container_width=True)
                    with col2:
                        st.subheader("Classification Outcome")
                        st.metric("Model Pred", winner, f"{confidence_pct:.2f}% Confidence Score")
                        st.bar_chart(probs)

        # Side-by-Side Model Comparison Tab
        elif task_mode == "⚔️ Side-by-Side Model Comparison":
            st.header("⚔️ Parallel Network Execution (Detection vs. Classification)")
            st.markdown("Run your single-image classifiers in lockstep with localized bounding box algorithms.")
            
            # Setup side-by-side workspace
            colA, colB, colC = st.columns(3)
            
            with colA:
                st.subheader("🎯 YOLOv8n (Object Detection)")
                if yolo_model is None:
                    st.warning("Ensure YOLO file is loaded.")
                else:
                    conf = st.sidebar.slider("Comparison Conf", 0.10, 0.90, 0.35, 0.05, key="comp_conf")
                    results = yolo_model.predict(source=image_to_process, imgsz=640, conf=conf, verbose=False)
                    annotated = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
                    st.image(annotated, use_container_width=True)
                    
                    boxes = results[0].boxes
                    if len(boxes) > 0:
                        det_summary = pd.Series([yolo_model.names[int(b.cls[0])] for b in boxes]).value_counts()
                        st.write("Counts Map:")
                        st.dataframe(det_summary)
                    else:
                        st.info("No objects detected in the scene.")
            
            with colB:
                st.subheader("🖼️ EfficientNetB0 (Classification)")
                if effnet_model is None:
                    st.warning("EfficientNetB0 not found.")
                else:
                    resized = image_to_process.resize(IMG_SIZE)
                    array = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
                    preds = effnet_model.predict(array, verbose=0)[0]
                    
                    if preds.shape[-1] == 1:
                        drone_p = float(preds[0])
                        probs = {"Bird": 1.0 - drone_p, "Drone": drone_p}
                    else:
                        probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
                    
                    winner = max(probs, key=probs.get)
                    st.image(image_to_process, use_container_width=True)
                    st.metric("Predicted Label", winner, f"{probs[winner]*100:.2f}% Confidence")
                    st.bar_chart(probs)
            
            with colC:
                st.subheader("⚡ MobileNetV2 (Classification)")
                if mobilenet_model is None:
                    st.warning("MobileNetV2 not found.")
                else:
                    resized = image_to_process.resize(IMG_SIZE)
                    array = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
                    preds = mobilenet_model.predict(array, verbose=0)[0]
                    
                    if preds.shape[-1] == 1:
                        drone_p = float(preds[0])
                        probs = {"Bird": 1.0 - drone_p, "Drone": drone_p}
                    else:
                        probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
                    
                    winner = max(probs, key=probs.get)
                    st.image(image_to_process, use_container_width=True)
                    st.metric("Predicted Label", winner, f"{probs[winner]*100:.2f}% Confidence")
                    st.bar_chart(probs)