# -*- coding: utf-8 -*-
"""
SpecExtra Stage 2: Figure single/composite classification + subfigure splitting
===============================================================================

Input: Stage-1 output root. Each immediate Figure folder contains:
    figure.png
    caption.txt

Output is written IN PLACE in each Figure folder:
    figure.png
    caption.txt
    sub_001.png ...       # composite only
    results.json

Each results.json initially contains exactly two dictionaries:
{
  "single_composite_classification": {"result": "single"},
  "subfigure_segmentation": {"files": []}
}

For a composite Figure, files contains sub_001.png, sub_002.png, etc.
No root-level summary JSON is created.

Core logic is unchanged:
1) class.pt classifies the whole Figure as composite / single / uncertain.
2) Classification input is white-padded to a square only in memory.
3) Only composite Figures are sent to spectra_segmentation_best.pt.
4) Segmentation/cropping always uses the ORIGINAL figure.png.
5) Cropped subfigures are saved beside figure.png/caption.txt.
6) Re-running Stage 2 rewrites results.json and removes stale Stage-3 type data.
"""

from __future__ import annotations

import argparse
import __main__
import json
import re
from functools import lru_cache
from pathlib import Path
import os
from release_config import PROJECT_ROOT
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO


# ==============================================================================
# 1. USER SETTINGS
# ==============================================================================

# Stage-1 output root. Change this when running directly.
INPUT_ROOT = Path(os.getenv("SPECEXTRA_STAGE_INPUT", str(PROJECT_ROOT / "outputs")))

# Existing SpecExtra models.
FIGURE_CLASSIFIER_MODEL_PATH = Path(
    os.getenv("SPECEXTRA_CLASSIFIER_MODEL", str(PROJECT_ROOT / "models" / "class.pt"))
)
SPECTRA_SEGMENTATION_MODEL_PATH = Path(
    os.getenv("SPECEXTRA_SEGMENTATION_MODEL", str(PROJECT_ROOT / "models" / "spectra_segmentation_best.pt"))
)

# Stage-1 figure filename inside every child folder.
FIGURE_IMAGE_NAME = "figure.png"

# Each Figure folder writes its own compact results.json.
RESULTS_JSON_NAME = "results.json"

# Subfigure files are written beside figure.png and caption.txt.
SUBFIGURE_PREFIX = "sub"

# Re-running Stage 2 removes only old files named sub_###.png.
# figure.png and caption.txt are never deleted or modified.
CLEAR_OLD_SUBFIGURES = True

# Figure single/composite classification settings.
FIGURE_CLASS_IMAGE_SIZE = 640
COMPOSITE_THRESHOLD = 0.80
SINGLE_THRESHOLD = 0.80

# Composite-figure subfigure segmentation settings.
SPECTRA_SPLIT_CONF = 0.25
SPECTRA_SPLIT_IOU = 0.45
SPECTRA_SPLIT_IMGSZ = 1024

# PIL safety for very large scientific figures.
Image.MAX_IMAGE_PIXELS = None


# ==============================================================================
# 2. CHECKPOINT COMPATIBILITY
# ==============================================================================

class PadToSquare:
    """Compatibility helper for older classification checkpoints."""

    def __init__(self, fill: int = 255) -> None:
        self.fill = int(fill)

    def __call__(self, image: Image.Image) -> Image.Image:
        return pad_to_square(image, fill=self.fill)


# Some older checkpoints were serialized while PadToSquare lived in __main__.
setattr(__main__, "PadToSquare", PadToSquare)
try:
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([PadToSquare])
except Exception:
    pass


# ==============================================================================
# 3. BASIC UTILITIES
# ==============================================================================

def validate_file(path: str | Path, description: str) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到{description}：{path}")
    if not path.is_file():
        raise ValueError(f"{description}不是文件：{path}")
    return path


def validate_folder(path: str | Path, description: str) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到{description}：{path}")
    if not path.is_dir():
        raise NotADirectoryError(f"{description}不是文件夹：{path}")
    return path


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def resolve_device(device: int | str | None) -> int | str:
    if device is not None:
        return device
    return 0 if torch.cuda.is_available() else "cpu"


def natural_key(text: str) -> list[Any]:
    """Natural sort: figure_2 before figure_10."""
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", str(text))
    ]


def normalize_class_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    raise TypeError(f"无法解析分类模型类别：{type(names).__name__}")


def get_single_composite_ids(names: dict[int, str]) -> tuple[int, int]:
    name_to_id = {
        str(class_name).strip().lower(): int(class_id)
        for class_id, class_name in names.items()
    }
    if "composite" not in name_to_id:
        raise RuntimeError(f"分类模型中没有 composite 类别：{names}")
    if "single" not in name_to_id:
        raise RuntimeError(f"分类模型中没有 single 类别：{names}")
    return name_to_id["composite"], name_to_id["single"]


def pad_to_square(image: Image.Image, fill: int = 255) -> Image.Image:
    """
    White-pad a figure to a square for the classification model only.
    The segmentation model never receives this padded image.
    """
    image = image.convert("RGB")
    width, height = image.size
    side = max(width, height)
    left = (side - width) // 2
    top = (side - height) // 2

    canvas = Image.new(
        "RGB",
        (side, side),
        (int(fill), int(fill), int(fill)),
    )
    canvas.paste(image, (left, top))
    return canvas


def clear_old_subfigures(folder: Path, prefix: str = SUBFIGURE_PREFIX) -> None:
    if not CLEAR_OLD_SUBFIGURES:
        return
    pattern = re.compile(rf"^{re.escape(prefix)}_\d+\.png$", re.IGNORECASE)
    for path in folder.iterdir():
        if path.is_file() and pattern.match(path.name):
            path.unlink()


def collect_stage1_figure_folders(input_root: Path) -> list[Path]:
    """
    Only read immediate child folders created by Stage 1.
    A valid folder must contain figure.png.
    """
    folders = [
        path
        for path in input_root.iterdir()
        if path.is_dir() and (path / FIGURE_IMAGE_NAME).is_file()
    ]
    folders.sort(key=lambda p: natural_key(p.name))
    return folders


# ==============================================================================
# 4. MODEL LOADING
# ==============================================================================

@lru_cache(maxsize=2)
def _load_yolo_cached(model_path_text: str) -> YOLO:
    return YOLO(model_path_text)


def load_classifier(model_path: str | Path) -> YOLO:
    model_path = validate_file(model_path, "Figure 分类模型")
    model = _load_yolo_cached(str(model_path))
    names = normalize_class_names(model.names)
    get_single_composite_ids(names)
    return model


def repair_legacy_segment_head(segmenter: YOLO) -> int:
    """Restore the missing Detect.forward alias for the legacy Segment head.

    Only patch Segment instances whose current forward implementation uses
    self.detect(self, x) and whose loaded checkpoint lacks that attribute.
    Do not change the network, weights, or segmentation postprocessing.
    """
    import inspect
    from ultralytics.nn.modules.head import Detect, Segment

    repaired = 0
    for module in segmenter.model.modules():
        if not isinstance(module, Segment) or hasattr(module, "detect"):
            continue
        try:
            forward_source = inspect.getsource(type(module).forward)
        except (OSError, TypeError):
            # Do not guess when the implementation cannot be inspected.
            continue
        if not re.search(r"self\.detect\s*\(\s*self\s*,", forward_source):
            continue
        # Assign to the instance: the legacy implementation passes self
        # explicitly. A bound method or class attribute would pass it twice.
        module.detect = Detect.forward
        repaired += 1
    return repaired


def load_segmenter(model_path: str | Path) -> YOLO:
    model_path = validate_file(model_path, "子图切割模型")
    model = _load_yolo_cached(str(model_path))
    repaired = repair_legacy_segment_head(model)
    if repaired:
        print(f"[Step 2][Compatibility] Restored Detect.forward in {repaired} Segment head(s).")
    return model


# ==============================================================================
# 5. MODEL 1: SINGLE / COMPOSITE CLASSIFICATION
# ==============================================================================

def classify_figure(
    figure_path: str | Path,
    classifier: YOLO,
    *,
    image_size: int = FIGURE_CLASS_IMAGE_SIZE,
    composite_threshold: float = COMPOSITE_THRESHOLD,
    single_threshold: float = SINGLE_THRESHOLD,
    device: int | str | None = None,
) -> dict[str, Any]:
    """
    Classify one complete Figure as composite / single / uncertain.

    JSON-facing output is intentionally minimal:
        {"class": "composite", "confidence": 0.991234}
    """
    figure_path = validate_file(figure_path, "Figure 图片")

    if not 0.0 <= composite_threshold <= 1.0:
        raise ValueError("composite_threshold 必须在 0 到 1 之间。")
    if not 0.0 <= single_threshold <= 1.0:
        raise ValueError("single_threshold 必须在 0 到 1 之间。")

    with Image.open(figure_path) as source:
        square_image = pad_to_square(source, fill=255)
        classifier_input = np.asarray(square_image)

    results = classifier.predict(
        source=classifier_input,
        imgsz=int(image_size),
        device=resolve_device(device),
        verbose=False,
        save=False,
    )
    if not results:
        raise RuntimeError(f"分类模型没有返回结果：{figure_path}")

    result = results[0]
    if result.probs is None:
        raise RuntimeError(
            "分类模型没有返回 result.probs，请确认 class.pt 是 YOLO Classification 模型。"
        )

    names = normalize_class_names(result.names)
    composite_id, single_id = get_single_composite_ids(names)

    probabilities = result.probs.data
    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().numpy()
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)

    required_index = max(composite_id, single_id)
    if required_index >= probabilities.size:
        raise RuntimeError(
            f"分类概率数组与类别编号不匹配：classes={names}, n_probs={probabilities.size}"
        )

    composite_probability = float(probabilities[composite_id])
    single_probability = float(probabilities[single_id])

    if composite_probability >= float(composite_threshold):
        final_class = "composite"
        confidence = composite_probability
    elif single_probability >= float(single_threshold):
        final_class = "single"
        confidence = single_probability
    else:
        final_class = "uncertain"
        top1_conf = result.probs.top1conf
        confidence = (
            float(top1_conf.item())
            if hasattr(top1_conf, "item")
            else float(top1_conf)
        )

    return {
        "class": final_class,
        "confidence": round(float(confidence), 6),
    }


# ==============================================================================
# 6. MODEL 2: COMPOSITE-FIGURE SUBFIGURE SEGMENTATION / CROPPING
# ==============================================================================

def split_composite_figure(
    figure_path: str | Path,
    output_folder: str | Path,
    segmenter: YOLO,
    *,
    conf: float = SPECTRA_SPLIT_CONF,
    iou: float = SPECTRA_SPLIT_IOU,
    imgsz: int = SPECTRA_SPLIT_IMGSZ,
    device: int | str | None = None,
    prefix: str = SUBFIGURE_PREFIX,
) -> list[str]:
    """
    Run the existing instance-segmentation idea on the ORIGINAL figure.png.

    Each detected subfigure is saved directly in output_folder:
        sub_001.png
        sub_002.png
        ...

    Returns filenames only, because Stage-2 JSON should stay minimal.
    """
    figure_path = validate_file(figure_path, "Figure 图片")
    output_folder = validate_folder(output_folder, "Figure 子文件夹")

    results = segmenter.predict(
        source=str(figure_path),
        conf=float(conf),
        iou=float(iou),
        imgsz=int(imgsz),
        device=resolve_device(device),
        verbose=False,
        save=False,
    )
    if not results:
        return []

    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes = result.boxes.xyxy.detach().cpu().numpy()
    scores = result.boxes.conf.detach().cpu().numpy()
    class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
    polygons = result.masks.xy if result.masks is not None else None

    # Keep the polygon tied to the original model index, then sort output names
    # into deterministic reading order (top-to-bottom, then left-to-right).
    detections: list[dict[str, Any]] = []
    for model_index, (box, score, class_id) in enumerate(
        zip(boxes, scores, class_ids)
    ):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        detections.append(
            {
                "model_index": int(model_index),
                "box": [x1, y1, x2, y2],
                "score": float(score),
                "class_id": int(class_id),
            }
        )

    detections.sort(
        key=lambda item: (
            round(float(item["box"][1]), 1),
            round(float(item["box"][0]), 1),
        )
    )

    with Image.open(figure_path) as source:
        image = source.convert("RGB")
        width, height = image.size

        saved_names: list[str] = []

        for output_index, detection in enumerate(detections, start=1):
            x1, y1, x2, y2 = detection["box"]
            left = max(0, int(np.floor(x1)))
            top = max(0, int(np.floor(y1)))
            right = min(width, int(np.ceil(x2)))
            bottom = min(height, int(np.ceil(y2)))

            if right <= left or bottom <= top:
                continue

            model_index = int(detection["model_index"])

            # Preserve the previous SpecExtra behavior:
            # use segmentation polygon with a white background when masks exist;
            # otherwise fall back to rectangular box crop.
            if polygons is not None and model_index < len(polygons):
                polygon = polygons[model_index]
                mask = Image.new("L", image.size, 0)
                draw = ImageDraw.Draw(mask)
                draw.polygon(
                    [(float(x), float(y)) for x, y in polygon],
                    fill=255,
                )
                white_background = Image.new(
                    "RGB",
                    image.size,
                    (255, 255, 255),
                )
                extracted = Image.composite(
                    image,
                    white_background,
                    mask,
                ).crop((left, top, right, bottom))
            else:
                extracted = image.crop((left, top, right, bottom))

            filename = f"{prefix}_{output_index:03d}.png"
            save_path = output_folder / filename
            extracted.save(save_path, format="PNG")
            saved_names.append(filename)

    return saved_names


# ==============================================================================
# 7. STAGE-2 PIPELINE
# ==============================================================================

def run_stage2(
    input_root: str | Path,
    classifier_model_path: str | Path = FIGURE_CLASSIFIER_MODEL_PATH,
    segmentation_model_path: str | Path = SPECTRA_SEGMENTATION_MODEL_PATH,
    *,
    device: int | str | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Public Stage-2 entry point.

    Input:
        Stage-1 root containing immediate child folders with figure.png.

    Output in EACH figure folder:
        figure.png
        caption.txt
        sub_###.png        # only for composite figures
        results.json

    results.json initially contains two dictionaries:
        single_composite_classification
        subfigure_segmentation

    Rerunning Stage 2 intentionally rewrites results.json with only these two
    dictionaries, because any previous Stage-3 ``type`` result may be stale if
    the Figure classification or subfigure splitting has changed.
    """
    input_root = validate_folder(input_root, "Stage-1 输出根目录")
    classifier_model_path = validate_file(
        classifier_model_path,
        "Figure 分类模型",
    )
    segmentation_model_path = validate_file(
        segmentation_model_path,
        "子图切割模型",
    )

    figure_folders = collect_stage1_figure_folders(input_root)
    if not figure_folders:
        raise RuntimeError(
            f"在 {input_root} 下没有找到包含 {FIGURE_IMAGE_NAME} 的一级子文件夹。"
        )

    # Remove old root-level summary files from earlier versions.
    for legacy_name in ("stage2_results.json", "processing_summary.json"):
        legacy_path = input_root / legacy_name
        if legacy_path.is_file():
            try:
                legacy_path.unlink()
            except OSError:
                pass

    classifier = load_classifier(classifier_model_path)
    segmenter = load_segmenter(segmentation_model_path)

    all_results: dict[str, dict[str, Any]] = {}
    total = len(figure_folders)

    for index, folder in enumerate(figure_folders, start=1):
        figure_path = folder / FIGURE_IMAGE_NAME
        results_path = folder / RESULTS_JSON_NAME

        # Prevent stale sub_*.png from a previous run.
        clear_old_subfigures(folder, prefix=SUBFIGURE_PREFIX)

        classification = classify_figure(
            figure_path=figure_path,
            classifier=classifier,
            image_size=FIGURE_CLASS_IMAGE_SIZE,
            composite_threshold=COMPOSITE_THRESHOLD,
            single_threshold=SINGLE_THRESHOLD,
            device=device,
        )

        if classification["class"] == "composite":
            subfigure_names = split_composite_figure(
                figure_path=figure_path,
                output_folder=folder,
                segmenter=segmenter,
                conf=SPECTRA_SPLIT_CONF,
                iou=SPECTRA_SPLIT_IOU,
                imgsz=SPECTRA_SPLIT_IMGSZ,
                device=device,
                prefix=SUBFIGURE_PREFIX,
            )
        else:
            subfigure_names = []

        folder_result: dict[str, Any] = {
            "single_composite_classification": {
                "result": str(classification["class"]),
            },
            "subfigure_segmentation": {
                "files": subfigure_names,
            },
        }

        write_json(results_path, folder_result)

        # Delete legacy per-folder filename from the previous revision.
        legacy_stage2 = folder / "stage2.json"
        if legacy_stage2.is_file():
            try:
                legacy_stage2.unlink()
            except OSError:
                pass

        all_results[folder.name] = folder_result

        print(
            f"[{index}/{total}] {folder.name}: "
            f"{classification['class']} "
            f"({classification['confidence']:.4f}), "
            f"subfigures={len(subfigure_names)}"
        )

    print("=" * 80)
    print(f"Stage 2 完成：{total} 个 Figure")
    print("每个 Figure 文件夹写入自己的 results.json；根目录不生成总 JSON。")
    print("=" * 80)

    return all_results


# ==============================================================================
# 8. CLI
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SpecExtra Stage 2: single/composite classification + "
            "composite subfigure segmentation"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_ROOT,
        help="Stage-1 输出根目录",
    )
    parser.add_argument(
        "--classifier-model",
        type=Path,
        default=FIGURE_CLASSIFIER_MODEL_PATH,
        help="class.pt 路径",
    )
    parser.add_argument(
        "--segmentation-model",
        type=Path,
        default=SPECTRA_SEGMENTATION_MODEL_PATH,
        help="spectra_segmentation_best.pt 路径",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="可选，例如 0、1、cpu；默认自动选择 CUDA:0 或 CPU",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()

    device: int | str | None
    if args.device is None:
        device = None
    else:
        value = str(args.device).strip()
        device = int(value) if value.isdigit() else value

    run_stage2(
        input_root=args.input,
        classifier_model_path=args.classifier_model,
        segmentation_model_path=args.segmentation_model,
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
