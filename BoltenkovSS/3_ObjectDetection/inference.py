import logging
from collections.abc import Iterator
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np

from frames import Frame, FrameReader, FrameWriter
from image_io import read_image
from models import Detection, ModelWrapper


def draw_rectangles(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    result = image.copy()
    height, width = image.shape[:2]
    color = (40, 170, 45)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        left, top = floor(x1), floor(y1)
        right = min(ceil(x2) - 1, width - 1)
        bottom = min(ceil(y2) - 1, height - 1)
        cv2.rectangle(result, (left, top), (right, bottom), color, 2)

        text = f"{detection.class_name} {detection.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, font, 0.5, 1)
        label_height = text_height + baseline + 4
        label_left = max(0, min(left, width - text_width - 5))
        label_top = top - label_height if top >= label_height else top
        label_right = min(label_left + text_width + 4, width - 1)
        label_bottom = min(label_top + label_height, height - 1)
        text_origin = (label_left + 2, label_top + text_height + 2)
        cv2.rectangle(result, (label_left, label_top), (label_right, label_bottom), color, cv2.FILLED)
        cv2.putText(result, text, text_origin, font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def detect(image: np.ndarray, model: ModelWrapper) -> list[Detection]:
    model.set_input(image)
    return model.process_output(model.inference())


def image_inference_pipeline(
    path: Path, model: ModelWrapper, frame_id: int = 0,
) -> tuple[Frame, list[Detection]]:
    image = read_image(path)
    return Frame(frame_id, image, path.name), detect(image, model)


def video_inference_pipeline(
    reader: FrameReader,
    model: ModelWrapper,
    batch_size: int,
    writer: FrameWriter | None = None,
) -> Iterator[tuple[Frame, list[Detection]]]:
    processed = 0
    next_report = 250
    for batch in reader.batches(batch_size):
        results = [(frame, detect(frame.image, model)) for frame in batch]
        if writer is not None:
            writer.write_batch(
                Frame(frame.id, draw_rectangles(frame.image, boxes), frame.name)
                for frame, boxes in results
            )
        yield from results
        processed += len(batch)
        if processed >= next_report:
            logging.info("Processed %d frames", processed)
            next_report = processed + 250
    logging.info("Finished processing %d frames", processed)
