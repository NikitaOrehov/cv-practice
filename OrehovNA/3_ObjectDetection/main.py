import argparse
import logging
import os
import sys
from typing import Dict, List, Optional

from io_utils import FrameReader, FrameWriter, draw_rectangles, read_image
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from models import ModelWrapper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Детектирование автомобилей через OpenCV DNN")
    parser.add_argument("-m", "--mode", required=True, choices=["image", "video", "validate"], help="Режим работы")
    parser.add_argument("-i", "--input", required=True, help="Путь к картинке, видео или папке кадров")
    parser.add_argument("--model_type", default="yolov8", choices=["yolov8", "yolov5", "ssd"], help="Тип сети")
    parser.add_argument("-w", "--weights", default=None, help="Путь к .onnx (по умолчанию models/<модель>.onnx)")
    parser.add_argument("-c", "--classes", default=None, help="Путь к списку классов (опционально)")
    parser.add_argument("-g", "--ground_truth", default=None, help="Путь к файлу разметки для validate")
    parser.add_argument("-o", "--output", default=None, help="Директория или .mp4 для сохранения результатов")
    parser.add_argument("--conf_thresh", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--nms_thresh", type=float, default=0.45, help="Порог NMS")
    parser.add_argument("--iou_thresh", type=float, default=0.5, help="Порог IoU для метрик")
    parser.add_argument("--batch_size", type=int, default=8, help="Размер батча кадров")
    parser.add_argument("--step", type=int, default=1, help="Шаг выборки кадров")
    return parser.parse_args()


def run_single_image(img_path: str, detector: ModelWrapper, out_dir: Optional[str]) -> List[dict]:
    frame = read_image(img_path)
    found = detector.predict(frame)
    logger.info(f"Найдено CAR: {len(found)}")
    for item in found:
        x1, y1, x2, y2 = item["box"]
        logger.info(f"  {item['class_name']} ({item['confidence']:.3f}): [{x1}, {y1}, {x2}, {y2}]")

    if out_dir:
        vis = draw_rectangles(frame, found)
        writer = FrameWriter.create(out_dir)
        writer.write_batch([(os.path.basename(img_path), vis)])
        writer.release()
    return found


def run_sequence(
    src_path: str,
    detector: ModelWrapper,
    batch_sz: int,
    step: int,
    out_path: Optional[str],
) -> Dict[int, List[dict]]:
    reader = FrameReader.create(src_path, batch_size=batch_sz, step=step)
    writer = FrameWriter.create(out_path, fps=reader.get_fps()) if out_path else None
    all_preds: Dict[int, List[dict]] = {}

    try:
        for batch in reader:
            vis_batch = []
            for fid, fname, frame in batch:
                dets = detector.predict(frame)
                all_preds[fid] = dets
                if writer:
                    vis_batch.append((fname, draw_rectangles(frame, dets)))
            if writer and vis_batch:
                writer.write_batch(vis_batch)
    finally:
        reader.release()
        if writer:
            writer.release()

    logger.info(f"Обработано кадров: {len(all_preds)}")
    return all_preds


def main() -> None:
    args = parse_args()
    try:
        detector = ModelWrapper.create(
            model_type=args.model_type,
            weights_path=args.weights,
            classes_path=args.classes,
            conf_threshold=args.conf_thresh,
            nms_threshold=args.nms_thresh,
        )

        if args.mode == "image":
            run_single_image(args.input, detector, args.output)
        elif args.mode == "video":
            run_sequence(args.input, detector, args.batch_size, args.step, args.output)
        elif args.mode == "validate":
            if not args.ground_truth:
                raise ValueError("Укажите путь к разметке через --ground_truth")
            gt_boxes = load_ground_truth(args.ground_truth, target_class="CAR")
            preds = run_sequence(args.input, detector, args.batch_size, args.step, args.output)
            tp, fp, fn = evaluate_dataset(preds, gt_boxes, iou_threshold=args.iou_thresh)
            res = calculate_metrics(tp, fp, fn)
            logger.info(f"TP={tp}, FP={fp}, FN={fn} | TPR={res['TPR']:.4f}, FDR={res['FDR']:.4f}")
    except Exception as exc:
        logger.error(f"Сбой: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
