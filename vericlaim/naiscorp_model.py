"""Try Naiscorp's pretrained car-damage segmentation model on local images.

This stays independent from the VehiDE-trained YOLO and YOLO-World scripts.
The output is exploratory evidence and must be checked against the source image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "image-agent" / "naiscorp"
DEFAULT_MODEL = "Naiscorp/car-damage-detection"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Naiscorp's seven classes in its published class-id order -> this repo's labels.
VEHIDE_CLASS_BY_ID = {
    0: "mop_lom",       # dent
    1: "tray_son",      # paint scratch
    2: "rach",          # tear
    3: "mat_bo_phan",   # missing part
    4: "thung",         # puncture
    5: "be_den",        # broken lamp
    6: "vo_kinh",       # broken glass
}


class NaiscorpModelError(ValueError):
    """Actionable input, dependency, or model-access error."""


def select_images(source: Path, limit: int | None) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise NaiscorpModelError(f"Unsupported image file: {source}")
        return [source]
    if not source.is_dir():
        raise NaiscorpModelError(f"Image source does not exist: {source}")
    images = sorted(
        (p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.as_posix().casefold(),
    )
    if limit is not None:
        images = images[:limit]
    if not images:
        raise NaiscorpModelError(f"No supported images found in {source}")
    return images


def load_model(model_id: str, threshold: float, device_name: str | None):
    try:
        import torch
        from cardamage import AutoModel
    except ImportError as exc:
        raise NaiscorpModelError(
            "Install the model package first: `python -m pip install cardamage`. "
            "Install a compatible PyTorch build if the package does not provide one."
        ) from exc

    device = device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = AutoModel.from_pretrained(model_id).to(device).eval()
    except Exception as exc:
        raise NaiscorpModelError(
            f"Could not load {model_id}: {exc}. Check Hugging Face access/login if the weights are gated."
        ) from exc
    # The model card documents this as the inference score threshold (default 0.7).
    model.score_thresh = threshold
    return model, device


def _as_list(values: Any) -> list[Any]:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def run(source: Path, output_dir: Path, model_id: str, threshold: float,
        limit: int | None, device_name: str | None) -> int:
    try:
        from PIL import Image
    except ImportError as exc:
        raise NaiscorpModelError("Pillow is required; install it with `python -m pip install pillow`.") from exc

    images = select_images(source, limit)
    model, device = load_model(model_id, threshold, device_name)
    json_dir = output_dir / "json"
    overlay_dir = output_dir / "overlays"
    json_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    for image_path in images:
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        result = model.predict(image)
        boxes = _as_list(result["boxes"])
        scores = _as_list(result["scores"])
        classes = _as_list(result["classes"])
        labels_en = result.get("labels_en", [])
        labels_en = _as_list(labels_en) if len(labels_en) else []
        detections = []
        for index, (box, score, class_id) in enumerate(zip(boxes, scores, classes)):
            class_id = int(class_id)
            detections.append({
                "class_id": class_id,
                "label_en": str(labels_en[index]) if index < len(labels_en) else None,
                "vericlaim_class": VEHIDE_CLASS_BY_ID.get(class_id),
                "confidence": round(float(score), 6),
                "xyxy": [round(float(v), 2) for v in box],
            })

        # The model applies model.score_thresh to predict() and inference().
        overlay = model.inference(image, language="en")
        overlay.save(overlay_dir / f"{image_path.stem}.png")
        payload = {
            "agent": "vericlaim-naiscorp-pretrained-baseline",
            "image": str(image_path.resolve()),
            "model": model_id,
            "device": str(device),
            "confidence_threshold": threshold,
            "image_size": {"width": image.width, "height": image.height},
            "detections": detections,
            "note": (
                "Third-party pretrained model output. Its classes are mapped by label meaning to VehiDE names; "
                "weights were trained on a separate, unpublished dataset. Review detections against the image; "
                "this is not a claim decision."
            ),
        }
        (json_dir / f"{image_path.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{image_path.name}: {len(detections)} detection(s)")
    return len(images)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Naiscorp's pretrained car-damage segmentation model on local images."
    )
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory (searched recursively).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Model score threshold; model card notes a visible dent at score 0.57 (default 0.5 here).")
    parser.add_argument("--limit", type=int, help="Maximum number of images, sorted by path.")
    parser.add_argument("--device", help="Torch device, for example cuda or cpu; auto-detected by default.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("naiscorp-model: --limit must be a positive integer", file=sys.stderr)
        return 2
    if not 0 < args.threshold <= 1:
        print("naiscorp-model: --threshold must be >0 and <=1", file=sys.stderr)
        return 2
    try:
        count = run(args.source, args.output_dir, args.model, args.threshold, args.limit, args.device)
    except (NaiscorpModelError, OSError, ValueError, KeyError) as exc:
        print(f"naiscorp-model: error: {exc}", file=sys.stderr)
        return 2
    print(f"Processed {count} image(s). Overlays: {args.output_dir / 'overlays'}; JSON: {args.output_dir / 'json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
