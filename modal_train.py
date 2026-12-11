"""Train the VehiDE YOLO detector on Modal using the `vehide-data` Volume.

Expected Volume layout:
  /vehide_yolo/images/{train,val}/...
  /vehide_yolo/labels/{train,val}/...
  /weights/best.pt (optional, if fine-tuning a local checkpoint)
"""

import modal

APP_NAME = "vehide-training"
VOLUME_NAME = "vehide-data"
VOLUME_MOUNT = "/data"
DATA_ROOT = f"{VOLUME_MOUNT}/vehide_yolo"
DATA_YAML = "/tmp/vehide-dataset.yaml"
RUNS_DIR = f"{VOLUME_MOUNT}/runs"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics")
)


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={VOLUME_MOUNT: volume},
)
def train(
    model_path: str = "yolo26n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    resume_from: str = "",
):
    from pathlib import Path

    from ultralytics import YOLO

    data_root = Path(DATA_ROOT)
    required_dirs = [data_root / "images" / "train", data_root / "images" / "val",
                     data_root / "labels" / "train", data_root / "labels" / "val"]
    missing = [str(path) for path in required_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "The Volume is missing prepared dataset folders: " + ", ".join(missing)
            + ". Upload artifacts/vehide_yolo/images and labels first."
        )

    # The local dataset.yaml contains a Windows path, so create a cloud-path copy.
    Path(DATA_YAML).write_text(
        "path: /data/vehide_yolo\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: be_den\n"
        "  1: mat_bo_phan\n"
        "  2: mop_lom\n"
        "  3: rach\n"
        "  4: thung\n"
        "  5: tray_son\n"
        "  6: vo_kinh\n",
        encoding="utf-8",
    )

    if resume_from:
        if not resume_from.startswith("/data/") or not Path(resume_from).is_file():
            raise FileNotFoundError(
                f"Resume checkpoint must exist inside the mounted Volume: {resume_from}"
            )
        model = YOLO(resume_from)
        checkpoint = getattr(model, "ckpt", None) or {}
        if checkpoint.get("optimizer") is None or int(checkpoint.get("epoch", -1)) < 0:
            raise RuntimeError(
                f"{resume_from} is not an interrupted/resumable checkpoint (optimizer state is missing). "
                "A completed run cannot restore its old optimizer. To start a fresh 50-epoch fine-tune "
                "from these weights, run with --model <checkpoint> --epochs 50 instead of --resume-from."
            )
        # Resumes optimizer/scheduler/epoch state from a still-resumable checkpoint.
        model.add_callback("on_model_save", lambda _trainer: volume.commit())
        model.train(resume=True, data=DATA_YAML)
        volume.commit()
        save_dir = Path(model.trainer.save_dir)
        return {
            "resumed": True,
            "save_dir": str(save_dir),
            "best_weights": str(save_dir / "weights" / "best.pt"),
            "last_weights": str(save_dir / "weights" / "last.pt"),
        }

    if model_path.startswith("/data/") and not Path(model_path).is_file():
        raise FileNotFoundError(
            f"Checkpoint not found in the Volume: {model_path}. Upload it first, or use --model yolo26n.pt."
        )

    model = YOLO(model_path)
    # Persist each saved checkpoint to the Volume, not just the final result.
    model.add_callback("on_model_save", lambda _trainer: volume.commit())
    model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        amp=True,
        workers=8,
        cache=False,
        project=RUNS_DIR,
        name="vehide-modal",
        exist_ok=False,
        save=True,
        save_period=2,
    )
    volume.commit()
    save_dir = Path(model.trainer.save_dir)
    return {
        "save_dir": str(save_dir),
        "best_weights": str(save_dir / "weights" / "best.pt"),
        "last_weights": str(save_dir / "weights" / "last.pt"),
    }


@app.local_entrypoint()
def main(
    model: str = "yolo26n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    resume_from: str = "",
):
    result = train.remote(model_path=model, epochs=epochs, imgsz=imgsz, batch=batch, resume_from=resume_from)
    print(result)
