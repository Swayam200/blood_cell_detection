import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# App Configuration
st.set_page_config(page_title="Blood Cell Detection", page_icon="🩸", layout="wide")

st.title("🩸 Blood Cell Detection via YOLOv8")
st.markdown("Upload a microscopy blood smear image to detect **Platelets**, **RBCs**, and **WBCs** in real-time.")

# Load Model with caching to prevent reloading on every interaction
@st.cache_resource
def load_model():
    # Load the best weights from the standard training output directory
    model_path = "runs/detect/yolo_training/weights/best.pt"
    return YOLO(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Failed to load model. Ensure you have trained the model first: {e}")
    st.stop()

# Sidebar Configuration
st.sidebar.header("Configuration")
conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.01, max_value=1.0, value=0.25, step=0.01)

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV format for YOLO
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, 1)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    st.markdown("---")
    
    with st.spinner('Running AI Detection...'):
        # Run YOLO prediction
        results = model.predict(image_bgr, conf=conf_threshold)
        result = results[0]
        
        # Plot detections on the image
        result_img_bgr = result.plot()
        result_img_rgb = cv2.cvtColor(result_img_bgr, cv2.COLOR_BGR2RGB)
        
    # Layout rendering
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image_rgb, use_container_width=True)
    with col2:
        st.subheader("Detection Results")
        st.image(result_img_rgb, use_container_width=True)
        
    # Metrics and Summary
    total_detections = len(result.boxes)
    if total_detections == 0:
         st.warning("No cells detected matching the confidence threshold.")
    else:
        st.success(f"Successfully tracked {total_detections} object(s).")
        
        # Aggregate counts by class
        class_counts = {}
        for box in result.boxes:
            cls_name = result.names[int(box.cls[0])]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            
        # Display detection distribution
        st.subheader("Detection Summary")
        cols = st.columns(len(class_counts))
        
        for idx, (cls_name, count) in enumerate(sorted(class_counts.items(), key=lambda x: x[1], reverse=True)):
            with cols[idx]:
                st.metric(label=cls_name, value=count)
