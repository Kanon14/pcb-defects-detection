"""Small inference helpers shared by the Streamlit views."""

from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parent / "models"


def available_checkpoints() -> dict[str, Path]:
    """Return local weights, ordered by the reported test mAP50–95."""
    candidates = {
        "YOLO12n · 50 epochs (best mAP50–95)": MODELS_DIR / "pcb-defects-yolo12n-50ep.pt",
        "YOLO12n · 100 epochs (best recall)": MODELS_DIR / "pcb-defects-yolo12n-100ep.pt",
        "YOLO11n · 50 epochs": MODELS_DIR / "pcb-defects-yolo11n-50ep.pt",
        "YOLO26n · 100 epochs (fastest measured)": MODELS_DIR / "pcb-defects-yolo26n-100ep.pt",
        "YOLO26n · 50 epochs": MODELS_DIR / "pcb-defects-yolo26n-50ep.pt",
        "Newly trained model": Path(__file__).resolve().parent / "artifacts" / "model_trainer" / "best.pt",
    }
    return {label: path for label, path in candidates.items() if path.is_file()}


def predict_frame(model, frame, confidence: float):
    """Detect defects and return the annotated OpenCV BGR image."""
    result = model.predict(source=frame, conf=confidence, verbose=False)[0]
    return result.plot()
