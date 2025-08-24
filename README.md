# Object Detection with YOLOv8

This project demonstrates object detection using a YOLOv8n model trained on a COCO-128 dataset, with an interactive **Streamlit app**.

## Features
- Detects multiple objects in images.
- Provides bounding boxes and class labels with confidence scores.
- Includes a **Streamlit web app** for simple UI-based detection.
- Trained weights (`best.pt`) included for quick inference.

## Modules Used
- Python
- YOLOv8n (Ultralytics)
- Streamlit
- OpenCV
- NumPy
- Pillow

## Files in this Repo
- `object_detection.ipynb` → Notebook for training & evaluation  
- `object_detection_app.py` → Streamlit app for running detections with UI  
- `yolov8_best.pt` → Trained YOLOv8 weights  
- `README.md` → Project documentation  

## Setup
Create and activate a Python environment, then install dependencies:
```
pip install -r requirements.txt
