"""Local PCB defect detection demo."""

import time

import cv2
import numpy as np
import streamlit as st

from pcb_app_core import available_checkpoints, predict_frame


st.set_page_config(page_title="PCB Defect Detection", page_icon="🔎", layout="wide")
st.title("PCB Defect Detection")
st.caption("Six defect classes · local YOLO checkpoints · webcam on this computer")


@st.cache_resource(show_spinner="Loading detection model…")
def load_model(path: str, modified_at: float):
    from ultralytics import YOLO

    return YOLO(path)


def stop_camera() -> None:
    capture = st.session_state.pop("pcb_camera", None)
    if capture is not None:
        capture.release()
    st.session_state.pop("pcb_frame_time", None)


checkpoints = available_checkpoints()
mode = st.sidebar.radio("Feature", ["Image detection", "Webcam detection", "Train model"])

if mode != "Webcam detection":
    stop_camera()

if mode == "Train model":
    st.header("Train model")
    st.write("Run the existing ingestion → validation → training pipeline. It downloads the configured dataset from Google Drive and trains YOLO26n for 100 epochs; this can take hours.")
    st.info("The current dataset split has confirmed source leakage. New training on it does not establish performance on unseen PCB boards.")
    if st.button("Start training", type="primary"):
        try:
            from PCBDefects.pipeline.training_pipeline import TrainPipeline

            with st.spinner("Training is running. Keep this app session open."):
                TrainPipeline().run_pipeline()
            load_model.clear()
            st.success("Training completed. Select ‘Newly trained model’ in a detection view.")
        except Exception as error:
            st.error(f"Training failed: {error}")
else:
    if not checkpoints:
        st.error("No checkpoint found in the models folder. Add a trained .pt file before detecting defects.")
        st.stop()

    selected = st.sidebar.selectbox("Checkpoint", list(checkpoints))
    confidence = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    checkpoint = checkpoints[selected]
    st.sidebar.caption(f"Using {checkpoint.name}")
    st.sidebar.caption("Reported test accuracy may be optimistic because the dataset split contains related boards across splits.")

    try:
        model = load_model(str(checkpoint), checkpoint.stat().st_mtime)
    except Exception as error:
        st.error(f"Could not load checkpoint: {error}")
        st.stop()

    if mode == "Image detection":
        st.header("Image detection")
        uploaded = st.file_uploader("Upload a PCB image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded is not None:
            image = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                st.error("This file could not be decoded as an image.")
            else:
                left, right = st.columns(2)
                left.image(image, caption="Original", channels="BGR", width="stretch")
                try:
                    with st.spinner("Detecting defects…"):
                        annotated = predict_frame(model, image, confidence)
                    right.image(annotated, caption="Detected defects", channels="BGR", width="stretch")
                except Exception as error:
                    right.error(f"Detection failed: {error}")

    else:
        st.header("Webcam detection")
        st.write("Uses the webcam attached to the computer running Streamlit. Start and Stop control the live feed.")

        @st.fragment(run_every="0.2s")
        def webcam_view():
            capture = st.session_state.get("pcb_camera")
            left, right = st.columns(2)
            if left.button("Start webcam", disabled=capture is not None):
                capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not capture.isOpened():
                    capture.release()
                    capture = cv2.VideoCapture(0)
                if capture.isOpened():
                    st.session_state.pcb_camera = capture
                    st.session_state.pcb_frame_time = None
                else:
                    capture.release()
                    capture = None
                    st.error("Could not open the local webcam. Check camera permissions and whether another app is using it.")

            if right.button("Stop webcam", disabled=capture is None):
                stop_camera()
                capture = None

            if capture is None:
                st.info("Webcam is stopped.")
                return

            ok, frame = capture.read()
            if not ok:
                stop_camera()
                st.error("Could not read a webcam frame.")
                return

            try:
                annotated = predict_frame(model, frame, confidence)
            except Exception as error:
                stop_camera()
                st.error(f"Webcam detection failed: {error}")
                return

            st.image(annotated, channels="BGR", width="stretch")
            now = time.monotonic()
            previous = st.session_state.get("pcb_frame_time")
            if previous is not None and now > previous:
                st.caption(f"Processed FPS: {1 / (now - previous):.1f}")
            st.session_state.pcb_frame_time = now

        webcam_view()
