import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from io_utils import Image, read_classnames

COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

DEFAULT_WEIGHTS: Dict[str, str] = {
    "yolov8": os.path.join("models", "yolov8n.onnx"),
    "yolov5": os.path.join("models", "yolov5s.onnx"),
    "ssd": os.path.join("models", "ssd_mobilenet.onnx"),
}


class ModelWrapper(ABC):
    """Абстрактный класс-обертка для ONNX-моделей в OpenCV DNN."""

    def __init__(
        self,
        weights_path: str,
        class_names: Optional[List[str]] = None,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        target_classes: Tuple[str, ...] = ("car",),
    ):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Файл весов ONNX не найден: {weights_path}. "
                f"Поместите модель в папку models/ или укажите путь через --weights."
            )
        self.net = cv2.dnn.readNetFromONNX(weights_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.class_names = class_names if class_names is not None else COCO_CLASSES
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.target_classes = {c.lower() for c in target_classes}

    @abstractmethod
    def set_input(self, image: Image) -> None:
        """Подготовка входного тензора и передача в сеть."""
        pass

    def inference(self) -> List[np.ndarray]:
        """Прямой проход по сети."""
        out_layers = self.net.getUnconnectedOutLayersNames()
        return self.net.forward(out_layers)

    @abstractmethod
    def process_output(
        self, outputs: List[np.ndarray], image: Image
    ) -> List[dict]:
        """Декодирование выходов сети, обратное масштабирование координат и NMS."""
        pass

    def predict(self, raw_image: np.ndarray) -> List[dict]:
        img = Image(raw_image)
        self.set_input(img)
        outputs = self.inference()
        return self.process_output(outputs, img)

    def _apply_nms(
        self,
        boxes_xywh: List[List[float]],
        confidences: List[float],
        class_ids: List[int],
        image: Image,
    ) -> List[dict]:
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, confidences, self.conf_threshold, self.nms_threshold
        )
        detections = []
        if len(indices) == 0:
            return detections

        for idx in indices.flatten():
            x, y, w, h = boxes_xywh[idx]
            x1, y1, x2, y2 = image.unscale_box(x, y, x + w, y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            cls_id = class_ids[idx]
            cls_name = (
                self.class_names[cls_id]
                if cls_id < len(self.class_names)
                else str(cls_id)
            )
            detections.append(
                {
                    "box": [x1, y1, x2, y2],
                    "confidence": float(confidences[idx]),
                    "class_id": cls_id,
                    "class_name": "CAR" if cls_name.lower() == "car" else cls_name,
                }
            )
        return detections

    @staticmethod
    def create(
        model_type: str,
        weights_path: Optional[str] = None,
        classes_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ) -> "ModelWrapper":
        mtype = model_type.lower()
        if mtype not in DEFAULT_WEIGHTS:
            raise ValueError(
                f"Неизвестный тип модели: {model_type}. Доступны: {', '.join(DEFAULT_WEIGHTS)}"
            )

        resolved_weights = weights_path if weights_path else DEFAULT_WEIGHTS[mtype]
        class_names = read_classnames(classes_path) if classes_path else COCO_CLASSES

        if mtype == "yolov8":
            return YOLOv8Wrapper(resolved_weights, class_names, conf_threshold, nms_threshold)
        if mtype == "yolov5":
            return YOLOv5Wrapper(resolved_weights, class_names, conf_threshold, nms_threshold)
        return MobileNetSSDWrapper(resolved_weights, class_names, conf_threshold, nms_threshold)


class YOLOv8Wrapper(ModelWrapper):
    """Обертка для моделей семейства YOLOv8 (формат выхода [1, 4 + num_classes, N])."""

    INPUT_SIZE = (640, 640)

    def set_input(self, image: Image) -> None:
        blob = image.to_blob(
            size=self.INPUT_SIZE,
            scale=1.0 / 255.0,
            mean=(0, 0, 0),
            swap_rb=True,
            keep_aspect=True,
            pad_color=114,
        )
        self.net.setInput(blob)

    def process_output(
        self, outputs: List[np.ndarray], image: Image
    ) -> List[dict]:
        preds = np.squeeze(outputs[0]).T  # [8400, 84]
        scores_matrix = preds[:, 4:]
        best_class_ids = np.argmax(scores_matrix, axis=1)
        best_scores = scores_matrix[np.arange(len(preds)), best_class_ids]

        mask = best_scores >= self.conf_threshold
        filtered_preds = preds[mask]
        filtered_cls = best_class_ids[mask]
        filtered_scores = best_scores[mask]

        boxes_xywh, confidences, class_ids = [], [], []
        for row, cls_id, score in zip(filtered_preds, filtered_cls, filtered_scores):
            cls_name = (
                self.class_names[cls_id].lower()
                if cls_id < len(self.class_names)
                else ""
            )
            if cls_name not in self.target_classes:
                continue

            cx, cy, w, h = row[:4]
            left = float(cx - 0.5 * w)
            top = float(cy - 0.5 * h)
            boxes_xywh.append([left, top, float(w), float(h)])
            confidences.append(float(score))
            class_ids.append(int(cls_id))

        return self._apply_nms(boxes_xywh, confidences, class_ids, image)


class YOLOv5Wrapper(ModelWrapper):
    """Обертка для моделей семейства YOLOv5 (формат выхода [1, N, 5 + num_classes])."""

    INPUT_SIZE = (640, 640)

    def set_input(self, image: Image) -> None:
        blob = image.to_blob(
            size=self.INPUT_SIZE,
            scale=1.0 / 255.0,
            mean=(0, 0, 0),
            swap_rb=True,
            keep_aspect=True,
            pad_color=114,
        )
        self.net.setInput(blob)

    def process_output(
        self, outputs: List[np.ndarray], image: Image
    ) -> List[dict]:
        preds = np.squeeze(outputs[0])  # [25200, 85]
        valid = preds[preds[:, 4] >= self.conf_threshold]

        boxes_xywh, confidences, class_ids = [], [], []
        for row in valid:
            class_scores = row[5:]
            cls_id = int(np.argmax(class_scores))
            conf = float(row[4] * class_scores[cls_id])
            if conf < self.conf_threshold:
                continue

            cls_name = (
                self.class_names[cls_id].lower()
                if cls_id < len(self.class_names)
                else ""
            )
            if cls_name not in self.target_classes:
                continue

            cx, cy, w, h = row[:4]
            left = float(cx - 0.5 * w)
            top = float(cy - 0.5 * h)
            boxes_xywh.append([left, top, float(w), float(h)])
            confidences.append(conf)
            class_ids.append(cls_id)

        return self._apply_nms(boxes_xywh, confidences, class_ids, image)


class MobileNetSSDWrapper(ModelWrapper):
    """Обертка для SSD-моделей в формате ONNX (выход [1, 1, N, 7])."""

    INPUT_SIZE = (300, 300)

    def set_input(self, image: Image) -> None:
        blob = image.to_blob(
            size=self.INPUT_SIZE,
            scale=1.0 / 127.5,
            mean=(127.5, 127.5, 127.5),
            swap_rb=True,
            keep_aspect=False,
        )
        self.net.setInput(blob)

    def process_output(
        self, outputs: List[np.ndarray], image: Image
    ) -> List[dict]:
        detections_raw = outputs[0][0, 0]  # [N, 7]
        target_w, target_h = self.INPUT_SIZE

        boxes_xywh, confidences, class_ids = [], [], []
        for row in detections_raw:
            conf = float(row[2])
            if conf < self.conf_threshold:
                continue

            cls_id = int(row[1])
            cls_name = (
                self.class_names[cls_id].lower()
                if cls_id < len(self.class_names)
                else ""
            )
            if cls_name not in self.target_classes:
                continue

            x1 = float(row[3] * target_w)
            y1 = float(row[4] * target_h)
            x2 = float(row[5] * target_w)
            y2 = float(row[6] * target_h)

            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(conf)
            class_ids.append(cls_id)

        return self._apply_nms(boxes_xywh, confidences, class_ids, image)
