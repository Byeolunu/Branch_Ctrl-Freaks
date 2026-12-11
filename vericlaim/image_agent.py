"""Standalone YOLO damage detector for the local VehiDE VIA annotations.

The original annotations are polygons. This starter converts each polygon to
an axis-aligned YOLO detection box. It does not modify the original dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VEHIDE_ROOT = ROOT / "data" / "vehide"
OUTPUT_ROOT = ROOT / "artifacts" / "vehide_yolo"
CLASS_NAMES = ["be_den", "mat_bo_phan", "mop_lom", "rach", "thung", "tray_son", "vo_kinh"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class DatasetError(ValueError):
    """Raised when the local VehiDE data cannot be converted safely."""


def _load_annotations(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Cannot read annotations at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetError(f"Expected a VIA annotation object in {path}.")
    return data


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise DatasetError("Pillow is required to prepare the dataset. Install requirements-vision.txt.") from exc
    try:
        with Image.open(path) as image:
            return image.size
    except Exception as exc:
        raise DatasetError(f"Cannot read image dimensions for {path}: {exc}") from exc


def _polygon_to_yolo(region: dict[str, Any], width: int, height: int) -> str | None:
    label = region.get("class")
    if label not in CLASS_TO_ID:
        return None
    xs, ys = region.get("all_x"), region.get("all_y")
    if not isinstance(xs, list) or not isinstance(ys, list) or not xs or len(xs) != len(ys):
        return None
    try:
        x_min = max(0.0, min(float(value) for value in xs))
        x_max = min(float(width), max(float(value) for value in xs))
        y_min = max(0.0, min(float(value) for value in ys))
        y_max = min(float(height), max(float(value) for value in ys))
    except (TypeError, ValueError):
        return None
    box_width, box_height = x_max - x_min, y_max - y_min
    if box_width < 1 or box_height < 1:
        return None
    x_center, y_center = (x_min + x_max) / 2 / width, (y_min + y_max) / 2 / height
    return f"{CLASS_TO_ID[label]} {x_center:.6f} {y_center:.6f} {box_width / width:.6f} {box_height / height:.6f}"


def _link_or_copy(source: Path, destination: Path, copy_images: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    if copy_images:
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError as exc:
        raise DatasetError(
            f"Could not hard-link {source} to {destination}. Use --copy-images to copy the image files."
        ) from exc


def prepare_dataset(
    output_dir: Path = OUTPUT_ROOT,
    limit_per_split: int | None = None,
    copy_images: bool = False,
) -> tuple[Path, dict[str, int]]:
    """Convert VIA polygon annotations to YOLO detection boxes and label files."""
    split_specs = {
        "train": (VEHIDE_ROOT / "0Train_via_annos.json", VEHIDE_ROOT / "image" / "image"),
        "val": (VEHIDE_ROOT / "0Val_via_annos.json", VEHIDE_ROOT / "validation" / "validation"),
    }
    stats = {"images": 0, "boxes": 0, "missing_images": 0, "invalid_regions": 0}
    output_dir = output_dir.resolve()
    for split, (annotations_path, image_dir) in split_specs.items():
        items = list(_load_annotations(annotations_path).items())
        if limit_per_split is not None:
            items = items[:limit_per_split]
        for filename, image_annotation in items:
            source_image = image_dir / filename
            if not source_image.is_file():
                stats["missing_images"] += 1
                continue
            width, height = _image_size(source_image)
            _link_or_copy(source_image, output_dir / "images" / split / filename, copy_images)
            label_path = output_dir / "labels" / split / f"{Path(filename).stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            lines: list[str] = []
            for region in image_annotation.get("regions", []):
                if not isinstance(region, dict) or region.get("class") not in CLASS_TO_ID:
                    stats["invalid_regions"] += 1
                    continue
                line = _polygon_to_yolo(region, width, height)
                if line is None:
                    stats["invalid_regions"] += 1
                    continue
                lines.append(line)
            # Empty files are valid YOLO labels for images with no damage regions.
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            stats["images"] += 1
            stats["boxes"] += len(lines)
    if stats["images"] == 0:
        raise DatasetError("No images were prepared. Check the VehiDE paths and annotation files.")

    yaml_path = output_dir / "dataset.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    yaml_path.write_text(
        f"path: {json.dumps(str(output_dir).replace(os.sep, '/'))}\n"
        "train: images/train\nval: images/val\nnames:\n" + names + "\n",
        encoding="utf-8",
    )
    return yaml_path, stats


def _load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise DatasetError(
            "Ultralytics is not installed. Run `python -m pip install -r requirements-vision.txt`."
        ) from exc
    return YOLO


def train_model(
    dataset_yaml: Path,
    model_name: str,
    resume_from: Path | None,
    epochs: int,
    image_size: int,
    batch_size: int,
    device: str | None,
    project_dir: Path,
) -> None:
    YOLO = _load_yolo()
    if resume_from is not None:
        if not resume_from.is_file():
            raise DatasetError(f"Resume checkpoint not found: {resume_from}")
        model = YOLO(str(resume_from.resolve()))
        model.train(resume=True)
        return
    model = YOLO(model_name)
    arguments: dict[str, Any] = {
        "data": str(dataset_yaml.resolve()), "epochs": epochs, "imgsz": image_size,
        "batch": batch_size, "project": str(project_dir.resolve()),
        "name": "vehide_damage", "workers": 0,
    }
    if device:
        arguments["device"] = device
    model.train(**arguments)


def _select_sources(source: Path, limit: int | None) -> Path | list[str]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise DatasetError(f"Prediction source is not a supported image: {source}")
        return [str(source)] if limit is not None else source
    if not source.is_dir():
        raise DatasetError(f"Prediction source not found: {source}")
    images = sorted(
        (path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.as_posix().casefold(),
    )
    if limit is not None:
        images = images[:limit]
    if not images:
        raise DatasetError(f"No supported images found in {source}")
    return [str(path) for path in images]


def predict(
    model_path: Path, source: Path, output_dir: Path, confidence: float, limit: int | None = None
) -> int:
    YOLO = _load_yolo()
    model = YOLO(str(model_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_source = _select_sources(source, limit)
    results = model.predict(source=selected_source, conf=confidence, save=True,
                            project=str(output_dir), name="predictions")
    model_names = model.names
    for result in results:
        rows = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                rows.append({
                    "class_id": class_id,
                    "class_name": model_names.get(class_id, str(class_id))
                    if isinstance(model_names, dict)
                    else (model_names[class_id] if class_id < len(model_names) else str(class_id)),
                    "confidence": round(float(box.conf[0].item()), 6),
                    "xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
                })
        (output_dir / f"{Path(result.path).stem}.json").write_text(
            json.dumps({"image": result.path, "detections": rows}, indent=2) + "\n", encoding="utf-8"
        )
    return len(results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare, train and run the VehiDE YOLO damage image agent.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Convert VIA polygons to YOLO detection boxes.")
    prepare.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    prepare.add_argument("--limit", type=int, help="Maximum images per split for a quick smoke run.")
    prepare.add_argument("--copy-images", action="store_true", help="Copy instead of hard-linking source images.")
    train = commands.add_parser("train", help="Fine-tune an Ultralytics detection model.")
    train.add_argument("--data", type=Path, default=OUTPUT_ROOT / "dataset.yaml")
    train.add_argument("--model", default="yolo26n.pt")
    train.add_argument("--resume-from", type=Path, help="Resume an interrupted run from its weights/last.pt checkpoint.")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--device", help="For example: 0 for first CUDA GPU, or cpu.")
    train.add_argument("--project", type=Path, default=OUTPUT_ROOT / "runs")
    infer = commands.add_parser("predict", help="Predict damage boxes on an image or directory.")
    infer.add_argument("--weights", type=Path, required=True)
    infer.add_argument("--source", type=Path, required=True)
    infer.add_argument("--output-dir", type=Path, default=ROOT / "results" / "image-agent")
    infer.add_argument("--conf", type=float, default=0.25)
    infer.add_argument("--limit", type=int, help="Maximum images from a directory, chosen in sorted path order.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            if args.limit is not None and args.limit < 1:
                raise DatasetError("--limit must be a positive integer.")
            yaml_path, stats = prepare_dataset(args.output_dir, args.limit, args.copy_images)
            print(f"YOLO dataset config: {yaml_path}")
            print("Prepared: " + ", ".join(f"{key}={value}" for key, value in stats.items()))
        elif args.command == "train":
            if args.resume_from is not None:
                if not args.resume_from.is_file():
                    raise DatasetError(f"Resume checkpoint not found: {args.resume_from}")
                train_model(args.data, args.model, args.resume_from, args.epochs, args.imgsz,
                            args.batch, args.device, args.project)
                return 0
            if not args.data.is_file():
                raise DatasetError(f"Dataset YAML not found: {args.data}. Run prepare first.")
            train_model(args.data, args.model, None, args.epochs, args.imgsz, args.batch,
                        args.device, args.project)
        else:
            if not args.source.exists():
                raise DatasetError(f"Prediction source not found: {args.source}")
            if args.limit is not None and args.limit < 1:
                raise DatasetError("--limit must be a positive integer.")
            count = predict(args.weights, args.source, args.output_dir, args.conf, args.limit)
            print(f"Predicted {count} image(s); annotated images and JSON are under {args.output_dir}.")
        return 0
    except (DatasetError, OSError, ValueError) as exc:
        print(f"image-agent: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
