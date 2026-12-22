import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generator, List, Optional, Tuple
import cv2
import numpy as np


def read_image(image_path: str) -> np.ndarray:
    """Чтение изображения с поддержкой кириллицы в пути."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")
    data = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось декодировать изображение: {image_path}")
    return image


def read_classnames(classes_path: str) -> List[str]:
    """Чтение списка имен классов из текстового файла."""
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"Файл классов не найден: {classes_path}")
    with open(classes_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


class Image:
    """Класс для предобработки изображения (letterbox / resize) и формирования 4D-тензора."""

    def __init__(self, image: np.ndarray):
        self.raw = image
        self.orig_h, self.orig_w = image.shape[:2]
        self.scale_x: float = 1.0
        self.scale_y: float = 1.0
        self.pad_x: int = 0
        self.pad_y: int = 0

    def to_blob(
        self,
        size: Tuple[int, int],
        scale: float = 1.0 / 255.0,
        mean: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        swap_rb: bool = True,
        keep_aspect: bool = True,
        pad_color: int = 114,
    ) -> np.ndarray:
        """
        Формирует 4D-тензор (1, C, H, W).
        """
        target_w, target_h = size

        if keep_aspect:
            ratio = min(target_w / self.orig_w, target_h / self.orig_h)
            new_w = int(round(self.orig_w * ratio))
            new_h = int(round(self.orig_h * ratio))

            resized = cv2.resize(self.raw, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            dw = (target_w - new_w) / 2.0
            dh = (target_h - new_h) / 2.0
            top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
            left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

            prepared = cv2.copyMakeBorder(
                resized,
                top,
                bottom,
                left,
                right,
                cv2.BORDER_CONSTANT,
                value=(pad_color, pad_color, pad_color),
            )
            self.scale_x = ratio
            self.scale_y = ratio
            self.pad_x = left
            self.pad_y = top
        else:
            prepared = cv2.resize(
                self.raw, (target_w, target_h), interpolation=cv2.INTER_LINEAR
            )
            self.scale_x = target_w / self.orig_w
            self.scale_y = target_h / self.orig_h
            self.pad_x = 0
            self.pad_y = 0

        return cv2.dnn.blobFromImage(
            prepared,
            scalefactor=scale,
            size=(target_w, target_h),
            mean=mean,
            swapRB=swap_rb,
            crop=False,
        )

    def unscale_box(self, x1: float, y1: float, x2: float, y2: float) -> List[int]:
        """Перевод координат из пространства входа сети обратно в исходный кадр."""
        orig_x1 = int(round((x1 - self.pad_x) / self.scale_x))
        orig_y1 = int(round((y1 - self.pad_y) / self.scale_y))
        orig_x2 = int(round((x2 - self.pad_x) / self.scale_x))
        orig_y2 = int(round((y2 - self.pad_y) / self.scale_y))

        orig_x1 = max(0, min(self.orig_w, orig_x1))
        orig_y1 = max(0, min(self.orig_h, orig_y1))
        orig_x2 = max(0, min(self.orig_w, orig_x2))
        orig_y2 = max(0, min(self.orig_h, orig_y2))
        return [orig_x1, orig_y1, orig_x2, orig_y2]


def draw_rectangles(
    image: np.ndarray,
    detections: List[dict],
    color: Tuple[int, int, int] = (0, 220, 0),
) -> np.ndarray:
    """Отрисовка окаймляющих прямоугольников, фона и подписей."""
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        label = f"{det['class_name']}: {det['confidence']:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        y_text = max(y1, text_h + 6)
        cv2.rectangle(
            annotated,
            (x1, y_text - text_h - 6),
            (x1 + text_w + 4, y_text + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, y_text - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated


class FrameReader(ABC):
    """Абстрактный класс для пакетного чтения кадров."""

    def __init__(self, source_path: str, batch_size: int = 8, step: int = 1):
        self.source_path = source_path
        self.batch_size = batch_size
        self.step = max(1, step)

    @abstractmethod
    def __iter__(self) -> Generator[List[Tuple[int, str, np.ndarray]], None, None]:
        pass

    @abstractmethod
    def get_fps(self) -> float:
        pass

    @abstractmethod
    def release(self) -> None:
        pass

    @staticmethod
    def create(source_path: str, batch_size: int = 8, step: int = 1) -> "FrameReader":
        if os.path.isdir(source_path):
            return DirectoryFrameReader(source_path, batch_size=batch_size, step=step)
        if os.path.isfile(source_path):
            return VideoFrameReader(source_path, batch_size=batch_size, step=step)
        raise FileNotFoundError(f"Источник данных не найден: {source_path}")


class DirectoryFrameReader(FrameReader):
    """Чтение последовательности изображений из директории пачками."""

    SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, source_path: str, batch_size: int = 8, step: int = 1):
        super().__init__(source_path, batch_size, step)
        files = sorted(
            f
            for f in os.listdir(source_path)
            if Path(f).suffix.lower() in self.SUPPORTED_EXTS
        )
        if not files:
            raise ValueError(f"В директории {source_path} нет изображений.")
        self.files = files[:: self.step]

    def _extract_frame_id(self, filename: str, fallback_idx: int) -> int:
        digits = "".join(ch for ch in Path(filename).stem if ch.isdigit())
        return int(digits) if digits else fallback_idx

    def __iter__(self) -> Generator[List[Tuple[int, str, np.ndarray]], None, None]:
        batch = []
        for idx, fname in enumerate(self.files):
            full_path = os.path.join(self.source_path, fname)
            frame = read_image(full_path)
            frame_id = self._extract_frame_id(fname, idx * self.step)
            batch.append((frame_id, fname, frame))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def get_fps(self) -> float:
        return 25.0 / self.step

    def release(self) -> None:
        pass


class VideoFrameReader(FrameReader):
    """Потоковое чтение кадров из видеофайла пачками."""

    def __init__(self, source_path: str, batch_size: int = 8, step: int = 1):
        super().__init__(source_path, batch_size, step)
        self.cap = cv2.VideoCapture(source_path)
        if not self.cap.isOpened():
            raise ValueError(f"Не удалось открыть видеофайл: {source_path}")

    def __iter__(self) -> Generator[List[Tuple[int, str, np.ndarray]], None, None]:
        batch = []
        frame_id = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            if frame_id % self.step == 0:
                batch.append((frame_id, f"frame_{frame_id:06d}.jpg", frame))
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
            frame_id += 1
        if batch:
            yield batch

    def get_fps(self) -> float:
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        base_fps = fps if fps and fps > 0 else 25.0
        return base_fps / self.step

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


class FrameWriter(ABC):
    """Абстрактный класс для записи результатов детектирования."""

    @abstractmethod
    def write_batch(self, frames: List[Tuple[str, np.ndarray]]) -> None:
        pass

    def write_all(self, batches: List[List[Tuple[str, np.ndarray]]]) -> None:
        for batch in batches:
            self.write_batch(batch)

    @abstractmethod
    def release(self) -> None:
        pass

    @staticmethod
    def create(output_path: str, fps: float = 25.0) -> "FrameWriter":
        ext = Path(output_path).suffix.lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv"}:
            return VideoFrameWriter(output_path, fps=fps)
        return DirectoryFrameWriter(output_path)


class DirectoryFrameWriter(FrameWriter):
    """Сохранение кадров в виде отдельных изображений в директорию."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def write_batch(self, frames: List[Tuple[str, np.ndarray]]) -> None:
        for fname, frame in frames:
            out_file = os.path.join(self.output_dir, fname)
            ext = Path(fname).suffix or ".jpg"
            ok, encoded = cv2.imencode(ext, frame)
            if ok:
                encoded.tofile(out_file)

    def release(self) -> None:
        pass


class VideoFrameWriter(FrameWriter):
    """Запись обработанных кадров в видеофайл."""

    def __init__(self, output_video: str, fps: float = 25.0):
        self.output_video = output_video
        parent = os.path.dirname(output_video)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.fps = fps
        self.writer: Optional[cv2.VideoWriter] = None

    def write_batch(self, frames: List[Tuple[str, np.ndarray]]) -> None:
        for _, frame in frames:
            if self.writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.writer = cv2.VideoWriter(self.output_video, fourcc, self.fps, (w, h))
            self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
