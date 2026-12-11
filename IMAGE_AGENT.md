# VehiDE YOLO image agent

This agent is separate from the claim pipeline. It converts VehiDE VIA polygon annotations to YOLO detection boxes, trains an Ultralytics model and exports predictions. It preserves the seven dataset labels: `be_den`, `mat_bo_phan`, `mop_lom`, `rach`, `thung`, `tray_son`, `vo_kinh`.

The source labels are polygons, while this starter trains object detection. It uses each polygon's axis-aligned bounding rectangle, so polygon shape is discarded. For instance segmentation, convert the polygon vertices to YOLO segmentation rows instead.

## Prepare the dataset

Expected paths:

- `data/vehide/0Train_via_annos.json` and `data/vehide/image/image/`
- `data/vehide/0Val_via_annos.json` and `data/vehide/validation/validation/`

Smoke-check the conversion first:

```powershell
python -m vericlaim.agents.image_agent prepare --limit 50
```

By default images are hard-linked into `artifacts/vehide_yolo/`, avoiding a second copy of the full dataset. Use `--copy-images` if hard links are unavailable; that requires extra disk space. Once labels look good, prepare all images:

```powershell
python -m vericlaim.agents.image_agent prepare
```

## Install and train

Ultralytics is optional and is not part of the base claim-pipeline requirements. Install a PyTorch build compatible with your CUDA setup first, then:

```powershell
python -m pip install -r requirements-vision.txt
python -m vericlaim.agents.image_agent train --epochs 10 --imgsz 640 --batch 8 --device 0
```

Omit `--device 0` to let Ultralytics choose, or use `--device cpu` for a CPU smoke run. The default pretrained checkpoint is `yolo26n.pt`; first use downloads the checkpoint. Best weights are saved under `artifacts/vehide_yolo/runs/vehide_damage/weights/best.pt`.

If training is interrupted after an epoch, resume from its `last.pt` checkpoint:

```powershell
python -m vericlaim.agents.image_agent train --resume-from artifacts/vehide_yolo/runs/vehide_damage/weights/last.pt
```

Resume restores the saved optimizer, scheduler, epoch and training configuration. Use it for an interrupted run. For a completed run, start a fresh fine-tuning run from `best.pt` with `--model <path-to-best.pt>` and a new epoch count; a completed checkpoint may no longer contain resumable optimizer state.

## Predict

You can check the inference path before training by using the pretrained generic checkpoint:

```powershell
python -m vericlaim.agents.image_agent predict --weights yolo26n.pt --source data/vehide/validation/validation/01102020_143836image693240.jpg
```

The first run downloads the checkpoint. This is only an inference smoke test: the generic checkpoint can detect general classes such as cars, but it has not learned VehiDE's seven damage labels. To assess damage detection, train on VehiDE first.

After training, predict with your fine-tuned weights:

```powershell
python -m vericlaim.agents.image_agent predict --weights artifacts/vehide_yolo/runs/vehide_damage/weights/best.pt --source data/vehide/validation/validation --limit 100
```

`--limit 100` uses the first 100 image paths in sorted order. Omit it to run inference on every image under the source directory.

Annotated images are saved under `results/image-agent/predictions/`, and the agent writes one JSON detection list per image under `results/image-agent/`.

Keep the validation split separate from training and report mAP/precision/recall. A small `--limit` run checks the pipeline only; it is not a representative model evaluation. Keep dataset files and checkpoints out of Git and confirm the source/model license terms for your use.

## Fast zero-shot baseline with YOLO-World

This separate script runs prompt-based detections without training on VehiDE. Install the optional vision dependency as above, then run one image:

```powershell
python -m vericlaim.agents.yolo_world --source data/vehide/validation/validation/01102020_143836image693240.jpg
```

Or process up to 100 sorted images:

```powershell
python -m vericlaim.agents.yolo_world --source data/vehide/validation/validation --limit 100
```

The first run may download `yolov8s-world.pt`. Annotated images and per-image JSON are written under `results/image-agent/yolo-world/`. Repeat `--prompt "..."` to replace the default prompt vocabulary. These exploratory prompt labels are not the seven trained VehiDE classes; inspect the images and compare with annotations before reporting results.

The defaults use more specific prompts, a `0.20` confidence threshold, and suppress boxes covering over 70% of the image (a frequent whole-car false positive in the initial 100-image run). Tune with `--conf 0.15` or `--max-box-area-ratio 0.90` if it misses real damage, but compare the annotated images to labels before treating detections as useful.

## Test the Naiscorp pretrained damage model

This is a separate instance-segmentation baseline, with damage classes that map by meaning to the VehiDE labels. Install its optional package:

```powershell
python -m pip install -r requirements-naiscorp.txt
```

Run one validation image:

```powershell
python -m vericlaim.agents.naiscorp_model --source data/vehide/validation/validation/01102020_143836image693240.jpg --threshold 0.5
```

Or a quick 100-image sample:

```powershell
python -m vericlaim.agents.naiscorp_model --source data/vehide/validation/validation --limit 100 --threshold 0.5
```

The first run downloads the checkpoint from Hugging Face and may require model access/login. JSON detections and mask overlays are written to `results/image-agent/naiscorp/`. The weights were trained on a separate, unpublished dataset and have no verified metrics on VehiDE; the model card also reports a known missed dent at its default 0.7 threshold, so this runner starts at 0.5. The weights have separate proprietary terms: review them before redistributing or presenting them as part of the project.

## Measure Naiscorp on the labeled VehiDE validation split

The evaluator compares predicted boxes with axis-aligned boxes made from the validation VIA polygons. First run a small smoke sample:

```powershell
python -m vericlaim.evaluation.naiscorp --limit 20
```

Then run the full validation set for reported metrics:

```powershell
python -m vericlaim.evaluation.naiscorp
```

The JSON report defaults to `results/image-agent/naiscorp/evaluation.json`. It includes mAP@IoU 0.50, mAP averaged from IoU 0.50 to 0.95, and precision/recall/F1 at IoU 0.50 and confidence 0.50, plus per-class breakdowns. `--report-threshold 0.7` changes the operating-point metrics; AP uses scores from a low model cutoff so it can rank predictions across thresholds. `--limit` is only a smoke/sample run, not a representative final score. Compare with another detector only on the same validation images and box-conversion protocol.

## Train the YOLO agent on Modal

`scripts/modal_train.py` mounts the `vehide-data` Volume at `/data`, creates a Linux-path dataset YAML for `/data/vehide_yolo`, and writes run outputs/checkpoints under `/data/runs`. It expects the prepared `images/` and `labels/` folders to be uploaded under `/vehide_yolo/`. To start a new fine-tuning run from the latest checkpoint of the local second run, upload `last.pt` separately to `/weights/last.pt` and pass that path as `--model`. Without that option the script starts from `yolo26n.pt`.

```powershell
conda activate modal-cli
modal volume put vehide-data .\artifacts\vehide_yolo\images /vehide_yolo/images
modal volume put vehide-data .\artifacts\vehide_yolo\labels /vehide_yolo/labels
modal volume put vehide-data .\artifacts\vehide_yolo\runs\vehide_damage-2\weights\last.pt /weights/last.pt
modal run scripts/modal_train.py --model /data/weights/last.pt --epochs 20 --batch 16
```

The cloud job saves checkpoints to the Volume after each model-save event and commits again at the end. Your completed local 20-epoch run no longer has its optimizer state, so loading its `last.pt` starts fresh fine-tuning from the latest weights. If the **Modal run itself is interrupted before completion**, resume its optimizer/scheduler/epoch state from its Volume checkpoint with:

```powershell
modal run scripts/modal_train.py --resume-from /data/runs/vehide-modal/weights/last.pt
```

This requires a still-resumable checkpoint; a completed run's `last.pt` cannot restore optimizer state. For a brand-new run from Ultralytics' pretrained nano checkpoint, omit `--model`.
