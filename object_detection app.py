import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Load your model
model = YOLO("yolov8_best.pt")  # Replace with your model path

# --- Page Config ---
st.set_page_config(page_title="YOLO Object Detection", layout="centered")


# --- Custom CSS with Navy Background ---
st.markdown("""
    <style>
        body {
            background-color: navy !important;
            color: white !important;
            font-family: 'Segoe UI', sans-serif;
        }

        .title {
            font-size: 2.5rem;
            font-weight: bold;
            color: white;
            background-color: #42688A;
            padding: 1rem 2rem;
            border-radius: 40px;
            text-align: center;
            text-decoration: underline;
            font-style: italic;
            margin-bottom: 2rem;
        }

        .stFileUploader, .stSelectbox, .stButton {
            margin-bottom: 1rem;
        }

        .css-1aumxhk {
            color: white;
        }
    </style>
""", unsafe_allow_html=True)

# --- Title ---
st.markdown('<div class="title">YOLO Object Detection</div>', unsafe_allow_html=True)

# --- Confidence Level Dropdown ---
conf_threshold = st.selectbox(
    "Select Confidence Threshold:",
    options=[0.1, 0.25, 0.5, 0.75, 0.9],
    index=1
)

# --- Upload Image ---
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# --- Detection ---
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    # Run YOLO
    results = model.predict(image, conf=conf_threshold)
    annotated_frame = results[0].plot()

    # Show only annotated image
    st.image(annotated_frame, caption="Detected Image", use_container_width=True)

    # Download button
    result_img = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
    img_bytes = np.array(cv2.imencode('.jpg', cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))[1]).tobytes()

    st.download_button(
        label="Download Annotated Image",
        data=img_bytes,
        file_name="detected.jpg",
        mime="image/jpeg"
    )
