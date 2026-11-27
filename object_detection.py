"""OpenCV DNN wrapper for YOLOv4 object detection."""

from pathlib import Path

import cv2
import numpy as np


class ObjectDetection:
    """Run YOLOv4 through OpenCV's DNN module.

    Args:
        weights_path: Path to ``yolov4.weights``.
        cfg_path: Path to ``yolov4.cfg``.
        classes_path: Path to the class-name file.
        use_cuda: Prefer the CUDA backend when OpenCV can see a CUDA device.
    """

    def __init__(
        self,
        weights_path="dnn_model/yolov4.weights",
        cfg_path="dnn_model/yolov4.cfg",
        classes_path="dnn_model/classes.txt",
        use_cuda=True,
    ):
        weights = Path(weights_path)
        if not weights.is_file():
            raise FileNotFoundError(
                f"Missing YOLOv4 weights at {weights}. See README.md for the download command."
            )

        self.nms_threshold = 0.4
        self.conf_threshold = 0.5
        self.image_size = 608
        self.classes = self._load_class_names(classes_path)
        self.colors = np.random.default_rng(7).uniform(
            0, 255, size=(len(self.classes), 3)
        )

        net = cv2.dnn.readNet(str(weights), str(cfg_path))
        self.device = "cpu"
        if use_cuda:
            try:
                if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                    self.device = "cuda"
            except (AttributeError, cv2.error):
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.model = cv2.dnn_DetectionModel(net)
        self.model.setInputParams(
            size=(self.image_size, self.image_size), scale=1.0 / 255.0
        )

    @staticmethod
    def _load_class_names(classes_path):
        path = Path(classes_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing class names at {path}")
        with path.open("r", encoding="utf-8") as file_object:
            return [line.strip() for line in file_object if line.strip()]

    def detect(self, frame):
        """Return class ids, confidences, and boxes for one BGR frame."""
        return self.model.detect(
            frame,
            nmsThreshold=self.nms_threshold,
            confThreshold=self.conf_threshold,
        )
