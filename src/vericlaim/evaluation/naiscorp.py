"""Evaluate Naiscorp's pretrained detector against the VehiDE validation split.

Metrics are box metrics: VIA polygon annotations are converted to axis-aligned
boxes, matching the convention used by this repository's YOLO agent.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
VEHIDE_ROOT = ROOT / "data" / "vehide"
DEFAULT_ANNOTATIONS = VEHIDE_ROOT / "0Val_via_annos.json"
DEFAULT_IMAGES = VEHIDE_ROOT / "validation" / "validation"
DEFAULT_MODEL = "Naiscorp/car-damage-detection"
DEFAULT_OUTPUT = ROOT / "results" / "image-agent" / "naiscorp" / "evaluation.json"

# Prediction class ID order published by Naiscorp -> VehiDE label in this repo.
PREDICTED_CLASS_TO_VEHIDE = {
    0: "mop_lom", 1: "tray_son", 2: "rach", 3: "mat_bo_phan",
    4: "thung", 5: "be_den", 6: "vo_kinh",
}
CLASS_NAMES = ["be_den", "mat_bo_phan", "mop_lom", "rach", "thung", "tray_son", "vo_kinh"]
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]


class EvaluationError(ValueError):
    """Invalid data, model dependency, or model loading error."""


def _load_annotations(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Cannot read VIA annotations at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvaluationError("Expected a VIA annotation JSON object.")
    return payload


def _gt_box(region: dict[str, Any], width: int, height: int) -> list[float] | None:
    xs, ys = region.get("all_x"), region.get("all_y")
    if not isinstance(xs, list) or not isinstance(ys, list) or not xs or len(xs) != len(ys):
        return None
    try:
        x1, x2 = max(0.0, min(map(float, xs))), min(float(width), max(map(float, xs)))
        y1, y2 = max(0.0, min(map(float, ys))), min(float(height), max(map(float, ys)))
    except (TypeError, ValueError):
        return None
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [x1, y1, x2, y2]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _average_precision(tp_flags: list[int], fp_flags: list[int], gt_count: int) -> float:
    if gt_count == 0:
        return float("nan")
    if not tp_flags:
        return 0.0
    tp_cum, fp_cum = [], []
    tp_sum = fp_sum = 0
    for tp, fp in zip(tp_flags, fp_flags):
        tp_sum += tp
        fp_sum += fp
        tp_cum.append(tp_sum)
        fp_cum.append(fp_sum)
    recalls = [v / gt_count for v in tp_cum]
    precisions = [tp / max(1, tp + fp) for tp, fp in zip(tp_cum, fp_cum)]
    # COCO-style 101-point interpolated AP.
    return sum(max((p for p, r in zip(precisions, recalls) if r >= target), default=0.0)
               for target in [i / 100 for i in range(101)]) / 101


def _class_ap(predictions: list[dict[str, Any]], truths: dict[str, list[list[float]]],
              class_name: str, iou_threshold: float) -> float:
    gt_count = sum(len(boxes) for boxes in truths.values())
    if gt_count == 0:
        return float("nan")
    matched: dict[str, set[int]] = defaultdict(set)
    tp_flags, fp_flags = [], []
    for pred in sorted(predictions, key=lambda row: row["score"], reverse=True):
        image = pred["image"]
        candidates = truths.get(image, [])
        best_iou, best_index = 0.0, -1
        for index, gt_box in enumerate(candidates):
            if index in matched[image]:
                continue
            overlap = _iou(pred["box"], gt_box)
            if overlap > best_iou:
                best_iou, best_index = overlap, index
        if best_iou >= iou_threshold:
            matched[image].add(best_index)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)
    return _average_precision(tp_flags, fp_flags, gt_count)


def _operating_metrics(predictions: list[dict[str, Any]], truths: dict[str, list[list[float]]],
                       threshold: float) -> dict[str, float | int]:
    selected = [p for p in predictions if p["score"] >= threshold]
    matched: dict[str, set[int]] = defaultdict(set)
    tp = fp = 0
    for pred in sorted(selected, key=lambda row: row["score"], reverse=True):
        image = pred["image"]
        candidates = truths.get(image, [])
        options = [(_iou(pred["box"], gt), index) for index, gt in enumerate(candidates)
                   if index not in matched[image]]
        best_iou, best_index = max(options, default=(0.0, -1))
        if best_iou >= 0.5:
            matched[image].add(best_index)
            tp += 1
        else:
            fp += 1
    gt_count = sum(len(boxes) for boxes in truths.values())
    fn = gt_count - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gt_count if gt_count else 0.0
    return {"confidence_threshold": threshold, "iou_threshold": 0.5, "tp": tp, "fp": fp,
            "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def evaluate(annotations_path: Path, image_dir: Path, model_id: str, output_path: Path,
             limit: int | None, report_threshold: float, device_name: str | None) -> dict[str, Any]:
    try:
        import torch
        from PIL import Image
        from cardamage import AutoModel
    except ImportError as exc:
        raise EvaluationError(
            "Install the optional dependency with `python -m pip install -r requirements-naiscorp.txt`."
        ) from exc
    if not annotations_path.is_file():
        raise EvaluationError(f"Annotation file not found: {annotations_path}")
    if not image_dir.is_dir():
        raise EvaluationError(f"Validation image directory not found: {image_dir}")

    entries = sorted(_load_annotations(annotations_path).items(), key=lambda row: row[0].casefold())
    if limit is not None:
        entries = entries[:limit]
    device = device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = AutoModel.from_pretrained(model_id).to(device).eval()
    except Exception as exc:
        raise EvaluationError(f"Could not load {model_id}: {exc}. Check Hugging Face access/login.") from exc
    # Retain low-score candidates so AP and PR can be computed across thresholds.
    model.score_thresh = 0.001

    truths_by_class: dict[str, dict[str, list[list[float]]]] = {
        name: defaultdict(list) for name in CLASS_NAMES
    }
    predictions_by_class: dict[str, list[dict[str, Any]]] = {name: [] for name in CLASS_NAMES}
    images_used = missing_images = unreadable_images = invalid_regions = gt_total = prediction_total = 0
    unreadable_files: list[dict[str, str]] = []
    for index, (filename, image_annotation) in enumerate(entries, 1):
        image_path = image_dir / filename
        if not image_path.is_file():
            missing_images += 1
            continue
        try:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
                image.load()
        except (OSError, ValueError) as exc:
            unreadable_images += 1
            unreadable_files.append({"file": filename, "error": str(exc)})
            print(f"Skipping unreadable image {filename}: {exc}", file=sys.stderr)
            continue
        image_key = str(image_path.resolve())
        for region in image_annotation.get("regions", []):
            if not isinstance(region, dict):
                invalid_regions += 1
                continue
            class_name = region.get("class")
            box = _gt_box(region, image.width, image.height)
            if class_name not in truths_by_class or box is None:
                invalid_regions += 1
                continue
            truths_by_class[class_name][image_key].append(box)
            gt_total += 1

        result = model.predict(image)
        boxes = result["boxes"].tolist()
        scores = result["scores"].tolist()
        class_ids = result["classes"].tolist()
        for box, score, class_id in zip(boxes, scores, class_ids):
            class_name = PREDICTED_CLASS_TO_VEHIDE.get(int(class_id))
            if class_name is None:
                continue
            predictions_by_class[class_name].append({
                "image": image_key,
                "box": [float(value) for value in box],
                "score": float(score),
            })
            prediction_total += 1
        images_used += 1
        if index % 50 == 0:
            print(f"Processed {index}/{len(entries)} validation paths...")

    per_class: dict[str, Any] = {}
    all_ap50, all_ap5095 = [], []
    for class_name in CLASS_NAMES:
        class_truths = truths_by_class[class_name]
        ap50 = _class_ap(predictions_by_class[class_name], class_truths, class_name, 0.5)
        ap_values = [_class_ap(predictions_by_class[class_name], class_truths, class_name, threshold)
                     for threshold in IOU_THRESHOLDS]
        if ap50 == ap50:  # Exclude NaN for classes absent from this selected subset.
            all_ap50.append(ap50)
            all_ap5095.append(sum(ap_values) / len(ap_values))
        per_class[class_name] = {
            "ground_truth_instances": sum(len(v) for v in class_truths.values()),
            "predictions": len(predictions_by_class[class_name]),
            "ap50": ap50,
            "ap50_95": sum(ap_values) / len(ap_values) if ap_values and ap_values[0] == ap_values[0] else None,
        }

    all_predictions = [p for rows in predictions_by_class.values() for p in rows]
    # Aggregate threshold metrics with class-aware matching, as required for detection.
    tp_total = fp_total = 0
    class_operating = {}
    for class_name in CLASS_NAMES:
        metrics = _operating_metrics(predictions_by_class[class_name], truths_by_class[class_name], report_threshold)
        class_operating[class_name] = metrics
        tp_total += int(metrics["tp"])
        fp_total += int(metrics["fp"])
    fn_total = gt_total - tp_total
    precision = tp_total / (tp_total + fp_total) if tp_total + fp_total else 0.0
    recall = tp_total / gt_total if gt_total else 0.0
    report = {
        "model": model_id,
        "evaluation": "VehiDE validation; bounding-box matching against axis-aligned boxes from VIA polygons",
        "device": str(device),
        "images": images_used,
        "validation_paths": len(entries),
        "missing_images": missing_images,
        "unreadable_images": unreadable_images,
        "unreadable_files": unreadable_files,
        "invalid_or_unmapped_regions": invalid_regions,
        "ground_truth_instances": gt_total,
        "predictions_before_report_threshold": prediction_total,
        "iou_thresholds_for_map": IOU_THRESHOLDS,
        "map50": sum(all_ap50) / len(all_ap50) if all_ap50 else None,
        "map50_95": sum(all_ap5095) / len(all_ap5095) if all_ap5095 else None,
        "operating_point_iou50": {
            "confidence_threshold": report_threshold, "tp": tp_total, "fp": fp_total, "fn": fn_total,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        },
        "per_class": per_class,
        "operating_point_per_class": class_operating,
        "caveat": (
            "A limited run uses the first sorted validation filenames and is only a smoke/sample evaluation. "
            "Metrics are box-based; source polygons are reduced to axis-aligned boxes. Do not tune thresholds "
            "on validation results and report the same scores as an unbiased test result."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure Naiscorp car-damage detections on VehiDE validation labels.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, help="Optional sorted image subset; full validation is the real evaluation.")
    parser.add_argument("--report-threshold", type=float, default=0.5,
                        help="Confidence cutoff for precision/recall/F1 (AP still uses all scores).")
    parser.add_argument("--device", help="Torch device such as cuda or cpu; auto-detected by default.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("evaluate-naiscorp: --limit must be positive", file=sys.stderr)
        return 2
    if not 0 <= args.report_threshold <= 1:
        print("evaluate-naiscorp: --report-threshold must be between 0 and 1", file=sys.stderr)
        return 2
    try:
        report = evaluate(args.annotations, args.images, args.model, args.output,
                          args.limit, args.report_threshold, args.device)
    except (EvaluationError, OSError, ValueError, KeyError) as exc:
        print(f"evaluate-naiscorp: error: {exc}", file=sys.stderr)
        return 2
    print(f"Images: {report['images']}; GT: {report['ground_truth_instances']}; predictions: {report['predictions_before_report_threshold']}")
    print(f"mAP50={report['map50']:.4f}; mAP50-95={report['map50_95']:.4f}")
    op = report["operating_point_iou50"]
    print(f"At confidence {op['confidence_threshold']:.2f}: precision={op['precision']:.4f}, recall={op['recall']:.4f}, F1={op['f1']:.4f}")
    print(f"Full report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
