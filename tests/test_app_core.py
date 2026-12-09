import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from pcb_app_core import available_checkpoints, predict_frame


class AppCoreTests(unittest.TestCase):
    def test_prefers_highest_reported_map_checkpoint(self):
        with patch("pcb_app_core.MODELS_DIR", Path("models")):
            with patch.object(Path, "is_file", return_value=True):
                checkpoints = available_checkpoints()
        self.assertEqual(next(iter(checkpoints)), "YOLO12n · 50 epochs (best mAP50–95)")

    def test_predict_frame_passes_confidence_and_returns_annotated_frame(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        class Result:
            def plot(self):
                return np.ones_like(frame)

        class Model:
            def predict(self, **kwargs):
                self.kwargs = kwargs
                return [Result()]

        model = Model()
        output = predict_frame(model, frame, 0.35)
        self.assertEqual(output.shape, frame.shape)
        self.assertEqual(int(output[0, 0, 0]), 1)
        self.assertIs(model.kwargs["source"], frame)
        self.assertEqual(model.kwargs["conf"], 0.35)


if __name__ == "__main__":
    unittest.main()
