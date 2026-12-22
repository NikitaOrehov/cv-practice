import os

from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from typing import Dict, List, Tuple


def load_ground_truth(
    gt_path: str, target_class: str = "CAR"
) -> Dict[int, List[List[int]]]:
    """
    Загружает разметку из файла формата:
    <id кадра> <класс> <x1> <y1> <x2> <y2>
    """
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Файл разметки не найден: {gt_path}")

    gt_data: Dict[int, List[List[int]]] = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            frame_id = int(parts[0])
            cls_name = parts[1].upper()
            if cls_name != target_class.upper():
                continue
            x1, y1, x2, y2 = map(int, map(float, parts[2:6]))
            gt_data[frame_id].append([x1, y1, x2, y2])
    return dict(gt_data)


def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    """Вычисление Intersection over Union (IoU) двух прямоугольников [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def calculate_frame_stats(
    pred_detections: List[dict],
    gt_boxes: List[List[int]],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int]:
    """Подсчет TP, FP, FN на одном кадре с жадным сопоставлением по убыванию confidence."""
    sorted_preds = sorted(pred_detections, key=lambda d: d["confidence"], reverse=True)
    matched_gt = set()
    tp = 0
    fp = 0

    for pred in sorted_preds:
        pred_box = pred["box"]
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def evaluate_dataset(
    predictions_by_frame: Dict[int, List[dict]],
    gt_by_frame: Dict[int, List[List[int]]],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int]:
    """Агрегация TP, FP, FN по всем обработанным кадрам."""
    total_tp, total_fp, total_fn = 0, 0, 0
    evaluated_frame_ids = sorted(predictions_by_frame.keys())

    for frame_id in evaluated_frame_ids:
        preds = predictions_by_frame.get(frame_id, [])
        gts = gt_by_frame.get(frame_id, [])
        tp, fp, fn = calculate_frame_stats(preds, gts, iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    return total_tp, total_fp, total_fn


def calculate_metrics(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    """
    TPR (Recall / полнота) = TP / (TP + FN)
    FDR (доля ложных обнаружений) = FP / (TP + FP)
    """
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    fdr = fp / (tp + fp) if (tp + fp) > 0 else None
    return {"TPR": tpr, "FDR": fdr}
