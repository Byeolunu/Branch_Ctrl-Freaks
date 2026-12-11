"""Run zero-shot, prompt-based vehicle-damage detection with YOLO-World.

This is a fast baseline, not a replacement for the VehiDE-trained detector.
Its prompt labels are not the VehiDE dataset's seven validated classes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "image-agent" / "yolo-world"
DEFAULT_PROMPTS = (
    "broken vehicle headlight",
    "missing vehicle body part",
    "dent in vehicle body",
    "tear in vehicle material",
    "hole in vehicle body",
    "scratch in vehicle paint",
    "broken vehicle glass",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class YoloWorldError(ValueError):
    """An actionable input or dependency error."""


def select_images(source: Path, limit: int | None) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise YoloWorldError(f"Unsupported image file: {source}")
        return [source]
    if not source.is_dir():
        raise YoloWorldError(f"Image source does not exist: {source}")
    images = sorted(
        (p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.as_posix().casefold(),
    )
    if limit is not None:
        images = images[:limit]
    if not images:
        raise YoloWorldError(f"No supported images found in {source}")
    return images


def load_model(model_path: str):
    try:
        from ultralytics import YOLOWorld
    except ImportError as exc:
        raise YoloWorldError(
            "Ultralytics is required. Install it with `python -m pip install -r requirements-vision.txt`."
        ) from exc
    return YOLOWorld(model_path)


def run(
    source: Path,
    output_dir: Path,
    model_path: str,
    prompts: Sequence[str],
    confidence: float,
    max_box_area_ratio: float,
    limit: int | None,
    device: str | None,
) -> int:
    images = select_images(source, limit)
    model = load_model(model_path)
    model.set_classes(list(prompts))

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_dir / "annotated"
    json_dir = output_dir / "json"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    for image_path in images:
        options = {"source": str(image_path), "conf": confidence, "save": True,
                   "project": str(output_dir), "name": "annotated", "exist_ok": True, "verbose": False}
        if device:
            options["device"] = device
        result = model.predict(**options)[0]
        detections = []
        suppressed_large_boxes = 0
        if result.boxes is not None:
            names = model.names
            for box in result.boxes:
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                x1, y1, x2, y2 = xyxy
                image_height, image_width = result.orig_shape
                image_area = max(1, image_width * image_height)
                box_area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / image_area
                # YOLO-World often matches a damage prompt to the entire vehicle/image.
                # Exclude near-full-frame boxes by default; users can relax this filter.
                if box_area_ratio > max_box_area_ratio:
                    suppressed_large_boxes += 1
                    continue
                class_id = int(box.cls[0].item())
                label = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                detections.append({
                    "prompt_id": class_id,
                    "prompt": label,
                    "confidence": round(float(box.conf[0].item()), 6),
                    "box_area_ratio": round(box_area_ratio, 6),
                    "xyxy": [round(v, 2) for v in xyxy],
                })
        payload = {
            "agent": "vericlaim-yolo-world-baseline",
            "image": str(image_path.resolve()),
            "model": model_path,
            "mode": "zero_shot_text_prompt_detection",
            "confidence_threshold": confidence,
            "max_box_area_ratio": max_box_area_ratio,
            "detections": detections,
            "suppressed_large_box_count": suppressed_large_boxes,
            "note": (
                "Exploratory zero-shot detections. Prompts approximate VehiDE damage concepts but are not "
                "trained VehiDE classes. Large boxes may be suppressed; inspect image and annotations. "
                "This output is not a claim decision."
            ),
        }
        (json_dir / f"{image_path.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{image_path.name}: {len(detections)} candidate detection(s)")
    return len(images)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run YOLO-World zero-shot vehicle-damage prompts on an image or folder."
    )
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory (searched recursively).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default="yolov8s-world.pt", help="Ultralytics YOLO-World checkpoint.")
    parser.add_argument("--prompt", action="append", dest="prompts",
                        help="Detection text prompt; repeat to define a custom vocabulary.")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold (default: 0.20).")
    parser.add_argument("--max-box-area-ratio", type=float, default=0.70,
                        help="Suppress boxes covering more of the image than this fraction (default: 0.70).")
    parser.add_argument("--limit", type=int, help="Maximum number of images, sorted by path.")
    parser.add_argument("--device", help="Ultralytics device, for example 0 or cpu.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("yolo-world: --limit must be a positive integer", file=sys.stderr)
        return 2
    if not 0 <= args.conf <= 1 or not 0 < args.max_box_area_ratio <= 1:
        print("yolo-world: --conf must be 0..1 and --max-box-area-ratio must be >0..1", file=sys.stderr)
        return 2
    prompts = args.prompts or list(DEFAULT_PROMPTS)
    try:
        count = run(args.source, args.output_dir, args.model, prompts, args.conf,
                    args.max_box_area_ratio, args.limit, args.device)
    except (YoloWorldError, OSError, ValueError) as exc:
        print(f"yolo-world: error: {exc}", file=sys.stderr)
        return 2
    print(f"Processed {count} image(s). Annotated images: {args.output_dir / 'annotated'}; JSON: {args.output_dir / 'json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
