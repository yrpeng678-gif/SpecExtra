"""
SpecExtra Figure–Caption extractor (cleaned standalone version)
==============================================================

Purpose
-------
Input one scientific PDF and output one folder containing only subfolders:

    output/
    ├── figure_0001/
    │   ├── figure.png
    │   └── caption.txt
    ├── figure_0002/
    │   ├── figure.png
    │   └── caption.txt
    └── ...

The original algorithmic idea is preserved:
1. DocLayout-YOLO detects Figure/Caption/Table layout regions.
2. Figure/Fig regex anchors plus PDF-native layout features recover full captions.
3. Scheme/Table captions are filtered.
4. Same-page and cross-page Figure–Caption candidates are scored.
5. V16 one-to-one/global assignment logic is retained.
6. The hybrid caption-completion pass is retained.

Only engineering redundancy was removed: overwritten historical function definitions,
batch CSV/JSON output, debug visualization, annotated PDFs, caption crops, pair.json,
and old public wrappers.
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path
import os
from release_config import PROJECT_ROOT
from statistics import median
from typing import Any, Iterable, Optional

import cv2
import fitz  # PyMuPDF
import numpy as np
import torch

try:
    from doclayout_yolo import YOLOv10
except ImportError as exc:
    raise ImportError(
        "没有安装 doclayout-yolo。请先运行：pip install doclayout-yolo pymupdf opencv-python numpy torch huggingface-hub"
    ) from exc


# =============================================================================
# Core configuration retained from the original implementation
# =============================================================================

MODEL_PATH = os.getenv("SPECEXTRA_LAYOUT_MODEL", "")

AUTO_DOWNLOAD_MODEL = True

HF_REPO_ID = "juliozhao/DocLayout-YOLO-DocStructBench"

HF_MODEL_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.pt"

MODEL_DOWNLOAD_DIR = Path(__file__).resolve().parent / "models"

CLEAR_OLD_DOCUMENT_OUTPUT = False

RENDER_DPI = 220

MODEL_IMGSZ = 1024

MODEL_CONF_THRESHOLD = 0.20

MODEL_IOU_THRESHOLD = 0.45

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

TARGET_CAPTION_CLASS_IDS: Optional[list[int]] = None

CAPTION_CLASS_EXACT_NAMES = {
    "caption",
    "figure caption",
    "figure title",
    "image caption",
    "image title",
    "picture caption",
    "picture title",
    "table caption",
    "table title",
    "chart caption",
    "chart title",
}

CAPTION_CLASS_KEYWORDS = (
    "caption",
    "figure_title",
    "figure title",
    "table_title",
    "table title",
    "image_title",
    "image title",
)

ONLY_FIGURE_CAPTIONS = True

TABLE_CAPTION_NAME_KEYWORDS = (
    "table caption",
    "table_caption",
    "table title",
    "table_title",
)

FIGURE_CLASS_KEYWORDS = (
    "figure",
    "picture",
    "image",
    "chart",
)

TABLE_CLASS_KEYWORDS = ("table",)

REMOVE_NEAR_DUPLICATE_CAPTIONS = True

DUPLICATE_IOU_THRESHOLD = 0.78

MERGE_ADJACENT_CAPTION_BOXES = True

MERGE_MAX_VERTICAL_GAP_RATIO = 0.90

MERGE_MIN_HORIZONTAL_OVERLAP = 0.48

MERGE_MAX_CENTER_X_DIFF_RATIO = 0.20

MIN_CAPTION_WIDTH = 24

MIN_CAPTION_HEIGHT = 8

MIN_CAPTION_AREA_RATIO = 0.00002

MAX_CAPTION_AREA_RATIO = 0.22

JOIN_LINES_WITH = " "

FIGURE_ID_PATTERN = re.compile(
    r"\b(?:"
    r"Supplementary\s+(?:Figure|Fig\.?)|"
    r"Supplemental\s+(?:Figure|Fig\.?)|"
    r"Extended\s+Data\s+Figure|"
    r"Figures?|Figs?\.?|Schemes?"
    r")\s*(?:S\s*[-–—]?\s*)?\d+[A-Za-z]?"
    r"(?:\s*[-–—]\s*[A-Za-z])?\b",
    re.IGNORECASE,
)

FIGURE_CAPTION_START_PATTERN = re.compile(
    r'^\s*(?:Supplementary\s+(?:Figure|Fig\.?)|Supplemental\s+(?:Figure|Fig\.?)|Extended\s+Data\s+Figure|Figures?|Figs?\.?)\s*(?:S\s*[-–—]?\s*)?\d+[A-Za-z]?',
    re.IGNORECASE,
)

TABLE_CAPTION_START_PATTERN = re.compile(
    r'^\s*Tables?\s*(?:S\s*[-–—]?\s*)?\d+[A-Za-z]?',
    re.IGNORECASE,
)

SCHEME_CAPTION_START_PATTERN = re.compile(
    r'^\s*Schemes?\s*(?:S\s*[-–—]?\s*)?\d+[A-Za-z]?',
    re.IGNORECASE,
)

CONTINUATION_LINE_START_PATTERN = re.compile(
    r'^\s*(?:'
    r'\([a-z0-9]+\)\s*|'
    r'blue\s+trace\b|red\s+trace\b|black\s+trace\b|green\s+trace\b|'
    r'orange\s+trace\b|purple\s+trace\b|gray\s+trace\b|grey\s+trace\b|'
    r'color\s+labels?\s*:|colour\s+labels?\s*:|inset\s*:|note\s*:|'
    r'where\b|which\b|whereas\b|while\b|and\b|or\b|with\b|'
    r'showing\b|corresponding\s+to\b|respectively\b'
    r')',
    re.IGNORECASE,
)

NON_CAPTION_SECTION_PATTERN = re.compile(
    r'^\s*(?:results?\s+and\s+discussion|discussion|conclusions?|methods?(?:\s+and\s+experimental)?|experimental\s+section|references|supporting\s+information|acknowledg(?:e)?ments?)\b',
    re.IGNORECASE,
)

EXCLUDE_SCHEME_CAPTIONS = True

ENABLE_FIGURE_GUIDED_TEXT_FALLBACK = True

FALLBACK_SEARCH_BELOW_PT = 95.0

FALLBACK_SEARCH_ABOVE_PT = 42.0

FALLBACK_MIN_HORIZONTAL_OVERLAP = 0.28

REGEX_ANCHOR_SEARCH_PAD_X_PT = 24.0

REGEX_ANCHOR_SEARCH_PAD_Y_PT = 42.0

REGEX_ANCHOR_MAX_DISTANCE_PT = 70.0

REGEX_ANCHOR_MIN_HORIZONTAL_OVERLAP = 0.08

LAYOUT_SCORE_MAX_LINES = 18

LAYOUT_SCORE_SEARCH_BELOW_PT = 190.0

LAYOUT_SCORE_MAX_NEXT_GAP_RATIO = 2.25

LAYOUT_SCORE_HARD_STOP_GAP_RATIO = 2.80

LAYOUT_SCORE_MODEL_NEAR_DISTANCE_PT = 26.0

LAYOUT_SCORE_MODEL_FAR_DISTANCE_PT = 120.0

LAYOUT_SCORE_FONT_SIZE_TOLERANCE_RATIO = 0.22

LAYOUT_SCORE_FULL_WIDTH_THRESHOLD = 0.60

LAYOUT_SCORE_COLUMN_WIDTH_THRESHOLD = 0.48

LAYOUT_SCORE_TWO_COLUMN_ROW_Y_TOLERANCE = 0.75

LAYOUT_SCORE_PARAGRAPH_INDENT_PT = 18.0

LAYOUT_SCORE_MAX_X0_SHIFT_PT = 95.0

LAYOUT_SCORE_MIN_ANCHOR_OVERLAP = 0.04

LAYOUT_SCORE_MIN_PREVIOUS_OVERLAP = 0.04

SAVE_LINE_SCORING_DEBUG = True

STATE_MODEL_PAD_X_PT = 8.0

STATE_MODEL_PAD_TOP_PT = 4.0

STATE_MODEL_PAD_BOTTOM_PT = 5.0

STATE_MIN_MODEL_LINE_OVERLAP = 0.06

STATE_MAX_ACTIVE_BLOCKS = 4

STATE_ADOPT_MAX_GAP_RATIO = 1.55

STATE_ADOPT_MIN_HORIZONTAL_OVERLAP = 0.30

STATE_ADOPT_MAX_X0_SHIFT_PT = 34.0

STATE_ADOPT_MIN_FONT_SIZE_SIMILARITY = 0.72

STATE_ACTIVE_BLOCK_MAX_GAP_RATIO = 1.65

STATE_ACTIVE_BLOCK_MAX_X0_SHIFT_PT = 44.0

STATE_ACTIVE_BLOCK_MIN_OVERLAP = 0.12

STATE_COMPLETE_SAME_BLOCK_MAX_GAP_RATIO = 1.10

STATE_COMPLETE_SAME_BLOCK_MAX_X0_SHIFT_PT = 22.0

STATE_COMPLETE_SAME_BLOCK_MIN_FONT_SIMILARITY = 0.82

STATE_MIN_LINE_SCORE = -0.30

STATE_INCOMPLETE_MIN_LINE_SCORE = -1.20

ENABLE_CAPTION_ROW_FRAGMENT_MERGE = True

CAPTION_ROW_MERGE_ABOVE_MODEL_PT = 32.0

CAPTION_ROW_MERGE_BELOW_MODEL_PT = 95.0

CAPTION_ROW_MERGE_Y_TOLERANCE_RATIO = 0.48

CAPTION_ROW_MERGE_MIN_VERTICAL_OVERLAP = 0.58

CAPTION_ROW_MERGE_MAX_GAP_PT = 145.0

CAPTION_ROW_MERGE_MAX_GAP_PAGE_RATIO = 0.22

CAPTION_ROW_MERGE_TWO_COLUMN_GAP_RATIO = 0.070

CAPTION_ROW_MERGE_WIDE_FRAGMENT_RATIO = 0.24

PRESERVE_HARD_HYPHEN_AT_LINE_BREAK = True

CAPTION_COLUMN_USE_FIGURE_GUARD = True

CAPTION_COLUMN_FIGURE_PAD_PT = 16.0

CAPTION_COLUMN_MODEL_PAD_PT = 10.0

CAPTION_COLUMN_MIN_LINE_INSIDE_RATIO = 0.68

CAPTION_COLUMN_MAX_CENTER_OVERRUN_PT = 10.0

CAPTION_ROW_MERGE_CROSS_BLOCK_MAX_GAP_PT = 30.0

CAPTION_ROW_MERGE_MIN_FONT_SIZE_SIMILARITY = 0.76

CAPTION_ROW_MERGE_DIFFERENT_FONT_MAX_GAP_PT = 12.0

FINAL_DUPLICATE_CAPTION_IOU = 0.35

FINAL_DUPLICATE_MAX_Y_DISTANCE_PT = 30.0

ENABLE_PREVIOUS_PAGE_FIGURE_HINT = True

CAPTION_TOP_RATIO_FOR_PREVIOUS_PAGE = 0.28

PREVIOUS_PAGE_FIGURE_MIN_AREA_RATIO = 0.025

PREVIOUS_PAGE_FIGURE_MIN_BOTTOM_RATIO = 0.42

MAX_PREVIOUS_PAGE_FIGURE_CANDIDATES = 5

ENABLE_FIGURE_CAPTION_MATCHING = True

MERGE_OVERLAPPING_FIGURE_BOXES = True

FIGURE_MERGE_IOU_THRESHOLD = 0.52

FIGURE_MERGE_CONTAINMENT_THRESHOLD = 0.82

MATCH_SAME_PAGE_MIN_SCORE = 0.43

MATCH_CROSS_PAGE_MIN_SCORE = 0.47

MATCH_GLOBAL_MIN_SCORE = 0.43

MATCH_CROSS_PAGE_CAPTION_TOP_RATIO = 0.34

MATCH_CROSS_PAGE_FIGURE_MIN_BOTTOM_RATIO = 0.35

MATCH_CROSS_PAGE_FIGURE_MIN_AREA_RATIO = 0.020

MATCH_STRONG_CROSS_PAGE_CAPTION_TOP_RATIO = 0.18

MATCH_STRONG_CROSS_PAGE_FIGURE_BOTTOM_RATIO = 0.62

MATCH_STRONG_CROSS_PAGE_MIN_BOUNDARY_STRENGTH = 0.46

MATCH_CROSS_PAGE_BOUNDARY_BONUS = 0.16

MATCH_TOP_CAPTION_CURRENT_PAGE_PENALTY = 0.13

MATCH_STRONG_CROSS_PAGE_PREASSIGN = True

MATCH_LOCAL_SAME_PAGE_PROTECT_MIN_SCORE = 0.56

MATCH_LOCAL_SAME_PAGE_PROTECT_MAX_GAP_RATIO = 0.12

MATCH_LOCAL_SAME_PAGE_PROTECT_MIN_X_OVERLAP = 0.20

MATCH_LOCAL_SAME_PAGE_PROTECT_MIN_PARENT_STRENGTH = 0.55

MATCH_CROSS_PAGE_REQUIRED_ADVANTAGE = 0.08

MATCH_CROSS_PAGE_BLOCK_PENALTY = 0.22

MATCH_LOCAL_SAME_PAGE_PROTECT_BONUS = 0.06

MATCH_CROSS_PAGE_REQUIRE_PAGE_COUNT_IMBALANCE = True

MATCH_CROSS_PAGE_USE_SURPLUS_RESERVATION = True

MATCH_RESERVED_CROSS_PAGE_PREASSIGN = True

MATCH_BALANCED_PAGE_GLOBAL_ASSIGNMENT = True

MATCH_BALANCED_PAGE_MIN_SCORE = 0.28

MATCH_BALANCED_PAGE_GLOBAL_BONUS = 0.10

EXCLUDE_SCHEME_FIGURES = True

SCHEME_FIGURE_MAX_GAP_RATIO = 0.24

SCHEME_FIGURE_MIN_ASSOCIATION_SCORE = 0.36

SCHEME_FIGURE_BELOW_CAPTION_BONUS = 0.12

MATCH_PARENT_IOU_THRESHOLD = 0.35

MATCH_PARENT_CONTAINMENT_THRESHOLD = 0.68

MATCH_MAX_BLOCKER_PENALTY = 0.28

MATCH_MUTUAL_BEST_BONUS = 0.035

MATCH_SAME_PAGE_BONUS = 0.020

SAVE_ALL_LAYOUT_DEBUG_PAGES = False

_CAPTION_UNICODE_SPACES = re.compile(
    r"[\u00A0\u1680\u180E\u2000-\u200B\u202F\u205F\u2060\u3000\uFEFF]+"
)

_CAPTION_CONNECTOR_AFTER_HYPHEN = re.compile(
    r"^(?:and|or|to|of|with|versus|vs\.?|respectively)\b",
    re.IGNORECASE,
)

HYBRID_FIGURE_CAPTION_START = re.compile(
    r'^[\s\.\,\;\:\-\*\•\·]*(?:Figure|Fig\.?|Scheme|Supplementary\s+Figure|Supplemental\s+Figure)\s*(?:S\s*-?\s*)?\d+[A-Za-z]*(?:[\.:\|]|\s*[-–—]\s*|\s+(?=[A-Z])|\s*\n|\s*\()',
    re.IGNORECASE)

_SINGLE_PDF_MODEL_CACHE: dict[str, tuple[YOLOv10, dict[int, str], set[int]]] = {}


# Keep the original Figure crop padding used by the old pair-output helper.
FIGURE_CROP_PADDING_PT = 10.0


# =============================================================================
# Active core functions (historical shadowed definitions removed)
# =============================================================================

def normalize_class_name(name: Any) -> str:
    value = str(name or "").strip().lower()
    value = re.sub(r"[_\-]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value


def normalize_model_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def get_model_names(model: YOLOv10) -> dict[int, str]:
    names = getattr(model, "names", None)
    if not names:
        inner_model = getattr(model, "model", None)
        names = getattr(inner_model, "names", None)
    result = normalize_model_names(names)
    if not result:
        raise RuntimeError("无法读取模型类别名称 model.names。")
    return result


def resolve_model_path() -> Path:
    model_path_text = str(MODEL_PATH).strip()

    # 优先使用用户填写的本地模型。
    if model_path_text:
        local_path = Path(model_path_text).expanduser()
        if local_path.exists() and local_path.is_file():
            print(f"使用本地模型: {local_path}")
            return local_path

        if not AUTO_DOWNLOAD_MODEL:
            raise FileNotFoundError(
                "找不到 DocLayout-YOLO 模型：\n"
                f"{local_path}\n"
                "请将 MODEL_PATH 改成真实 .pt 路径，或将 AUTO_DOWNLOAD_MODEL 设置为 True。"
            )

        print(f"本地模型不存在，将自动下载: {local_path}")

    elif not AUTO_DOWNLOAD_MODEL:
        raise FileNotFoundError(
            "MODEL_PATH 为空，并且 AUTO_DOWNLOAD_MODEL=False。\n"
            "请填写真实模型路径，或开启自动下载。"
        )

    cached_model = MODEL_DOWNLOAD_DIR / HF_MODEL_FILENAME
    if cached_model.is_file():
        return cached_model

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "自动下载模型需要 huggingface-hub。请在当前环境运行：\n"
            "python -m pip install -U huggingface-hub"
        ) from exc

    MODEL_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    print("正在下载/读取 DocLayout-YOLO 官方模型缓存……")
    print(f"模型仓库: {HF_REPO_ID}")
    print(f"保存目录: {MODEL_DOWNLOAD_DIR}")

    try:
        downloaded = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_MODEL_FILENAME,
            local_dir=str(MODEL_DOWNLOAD_DIR),
        )
    except Exception as exc:
        expected_path = MODEL_DOWNLOAD_DIR / HF_MODEL_FILENAME
        raise RuntimeError(
            "DocLayout-YOLO 模型自动下载失败。\n"
            "请检查网络，或者手动下载模型后，将 MODEL_PATH 指向该 .pt 文件。\n"
            f"建议保存位置: {expected_path}\n"
            f"原始错误: {exc}"
        ) from exc

    downloaded_path = Path(downloaded)
    if not downloaded_path.exists():
        raise FileNotFoundError(f"下载完成后仍找不到模型文件: {downloaded_path}")

    print(f"模型已就绪: {downloaded_path}")
    return downloaded_path


def resolve_caption_class_ids(names: dict[int, str]) -> set[int]:
    if TARGET_CAPTION_CLASS_IDS is not None:
        requested = {int(value) for value in TARGET_CAPTION_CLASS_IDS}
        missing = requested.difference(names)
        if missing:
            raise ValueError(
                f"TARGET_CAPTION_CLASS_IDS 中存在无效编号 {sorted(missing)}；模型类别为 {names}"
            )
        return requested

    selected: set[int] = set()
    for class_id, class_name in names.items():
        normalized = normalize_class_name(class_name)
        raw_lower = str(class_name).strip().lower()
        if normalized in CAPTION_CLASS_EXACT_NAMES:
            selected.add(class_id)
            continue
        if any(keyword in raw_lower for keyword in CAPTION_CLASS_KEYWORDS):
            selected.add(class_id)

    if not selected:
        formatted = "\n".join(f"  {idx}: {name}" for idx, name in names.items())
        raise RuntimeError(
            "没有自动找到 Caption 类别。当前模型类别：\n"
            f"{formatted}\n"
            "请根据实际类别设置 TARGET_CAPTION_CLASS_IDS。"
        )
    return selected


def is_caption_class_name(name: str) -> bool:
    normalized = normalize_class_name(name)
    raw_lower = str(name).strip().lower()
    return (
        normalized in CAPTION_CLASS_EXACT_NAMES
        or any(keyword in raw_lower for keyword in CAPTION_CLASS_KEYWORDS)
    )


def is_explicit_table_caption_name(name: str) -> bool:
    lower_name = str(name).strip().lower()
    normalized = normalize_class_name(name)
    return any(
        keyword in lower_name or normalize_class_name(keyword) in normalized
        for keyword in TABLE_CAPTION_NAME_KEYWORDS
    )


def is_figure_class_name(name: str) -> bool:
    normalized = normalize_class_name(name)
    if is_caption_class_name(name) or "title" in normalized:
        return False
    if "table" in normalized:
        return False
    return any(keyword in normalized for keyword in FIGURE_CLASS_KEYWORDS)


def is_table_class_name(name: str) -> bool:
    normalized = normalize_class_name(name)
    if is_caption_class_name(name) or "title" in normalized:
        return False
    return any(keyword in normalized for keyword in TABLE_CLASS_KEYWORDS)


def safe_imwrite(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


def render_page_bgr(page: fitz.Page, dpi: int) -> tuple[np.ndarray, float, float]:
    zoom = float(dpi) / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        bgr = cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
    else:
        bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    sx = pix.width / float(page.rect.width)
    sy = pix.height / float(page.rect.height)
    return bgr, sx, sy


def clamp_box(box: Iterable[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    x1 = max(0, min(x1, max(0, width - 1)))
    y1 = max(0, min(y1, max(0, height - 1)))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return [x1, y1, x2, y2]


def pixel_box_to_native(box: list[int], sx: float, sy: float) -> list[float]:
    return [
        round(box[0] / sx, 2),
        round(box[1] / sy, 2),
        round(box[2] / sx, 2),
        round(box[3] / sy, 2),
    ]


def box_width(box: Iterable[float]) -> float:
    values = list(box)
    return max(0.0, float(values[2] - values[0]))


def box_height(box: Iterable[float]) -> float:
    values = list(box)
    return max(0.0, float(values[3] - values[1]))


def box_area(box: Iterable[float]) -> float:
    return box_width(box) * box_height(box)


def box_center(box: Iterable[float]) -> tuple[float, float]:
    values = list(box)
    return (values[0] + values[2]) / 2.0, (values[1] + values[3]) / 2.0


def intersection_area(a: Iterable[float], b: Iterable[float]) -> float:
    av = list(a)
    bv = list(b)
    x1 = max(av[0], bv[0])
    y1 = max(av[1], bv[1])
    x2 = min(av[2], bv[2])
    y2 = min(av[3], bv[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: Iterable[float], b: Iterable[float]) -> float:
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def horizontal_overlap_ratio(a: Iterable[float], b: Iterable[float]) -> float:
    av = list(a)
    bv = list(b)
    overlap = max(0.0, min(av[2], bv[2]) - max(av[0], bv[0]))
    denominator = max(1.0, min(box_width(av), box_width(bv)))
    return overlap / denominator


def vertical_gap(a: Iterable[float], b: Iterable[float]) -> float:
    av = list(a)
    bv = list(b)
    if av[3] < bv[1]:
        return bv[1] - av[3]
    if bv[3] < av[1]:
        return av[1] - bv[3]
    return 0.0


def horizontal_gap(a: Iterable[float], b: Iterable[float]) -> float:
    av = list(a)
    bv = list(b)
    if av[2] < bv[0]:
        return bv[0] - av[2]
    if bv[2] < av[0]:
        return av[0] - bv[2]
    return 0.0


def union_boxes(boxes: list[list[int]]) -> list[int]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def predict_page_layout(
    model: YOLOv10,
    page_image: np.ndarray,
    model_names: dict[int, str],
) -> tuple[list[dict[str, Any]], Any]:
    results = model.predict(
        source=page_image,
        imgsz=MODEL_IMGSZ,
        conf=MODEL_CONF_THRESHOLD,
        iou=MODEL_IOU_THRESHOLD,
        device=DEVICE,
        verbose=False,
    )
    result = results[0]
    boxes_object = getattr(result, "boxes", None)
    if boxes_object is None:
        return [], result

    height, width = page_image.shape[:2]
    detections: list[dict[str, Any]] = []

    for raw_index, box in enumerate(boxes_object, start=1):
        class_id = int(box.cls[0].detach().cpu().item())
        confidence = float(box.conf[0].detach().cpu().item())
        coords = box.xyxy[0].detach().cpu().tolist()
        bbox = clamp_box(coords, width, height)
        detections.append({
            "raw_index": raw_index,
            "class_id": class_id,
            "class_name": model_names.get(class_id, str(class_id)),
            "confidence": round(confidence, 6),
            "pixel_bbox": bbox,
        })

    return detections, result


def same_visual_parent(
    parent_a: Optional[dict[str, Any]],
    parent_b: Optional[dict[str, Any]],
) -> bool:
    if not parent_a or not parent_b:
        return True
    if parent_a.get("parent_type") != parent_b.get("parent_type"):
        return False
    box_a = parent_a.get("parent_pixel_bbox")
    box_b = parent_b.get("parent_pixel_bbox")
    if not box_a or not box_b:
        return True
    return iou(box_a, box_b) >= 0.60 or horizontal_overlap_ratio(box_a, box_b) >= 0.65


def remove_near_duplicate_caption_boxes(
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not REMOVE_NEAR_DUPLICATE_CAPTIONS:
        return detections

    ordered = sorted(
        detections,
        key=lambda item: (-float(item["confidence"]), box_area(item["pixel_bbox"])),
    )
    kept: list[dict[str, Any]] = []
    for detection in ordered:
        duplicate = False
        for old in kept:
            if iou(detection["pixel_bbox"], old["pixel_bbox"]) >= DUPLICATE_IOU_THRESHOLD:
                duplicate = True
                break
        if not duplicate:
            kept.append(detection)

    return sorted(kept, key=lambda item: (item["pixel_bbox"][1], item["pixel_bbox"][0]))


def caption_boxes_should_merge(
    first: dict[str, Any],
    second: dict[str, Any],
    page_width: int,
) -> bool:
    box_a = first["pixel_bbox"]
    box_b = second["pixel_bbox"]

    parent_a = first.get("tentative_parent")
    parent_b = second.get("tentative_parent")
    if not same_visual_parent(parent_a, parent_b):
        return False

    # 不合并明显位于同一行左右两栏的两个 Caption。
    y_overlap = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    if y_overlap > min(box_height(box_a), box_height(box_b)) * 0.30:
        if horizontal_gap(box_a, box_b) > 0:
            return False

    gap_y = vertical_gap(box_a, box_b)
    reference_height = max(1.0, min(box_height(box_a), box_height(box_b)))
    if gap_y > reference_height * MERGE_MAX_VERTICAL_GAP_RATIO:
        return False

    overlap_x = horizontal_overlap_ratio(box_a, box_b)
    center_diff = abs(box_center(box_a)[0] - box_center(box_b)[0])
    center_close = center_diff <= page_width * MERGE_MAX_CENTER_X_DIFF_RATIO

    class_a = normalize_class_name(first["class_name"])
    class_b = normalize_class_name(second["class_name"])
    same_family = (
        class_a == class_b
        or ("caption" in class_a and "caption" in class_b)
        or ("title" in class_a and "title" in class_b)
    )

    return bool(
        same_family
        and (overlap_x >= MERGE_MIN_HORIZONTAL_OVERLAP or center_close)
    )


def merge_adjacent_caption_boxes(
    detections: list[dict[str, Any]],
    page_width: int,
) -> list[dict[str, Any]]:
    if not MERGE_ADJACENT_CAPTION_BOXES or len(detections) < 2:
        return detections

    items = [dict(item) for item in detections]
    changed = True

    while changed:
        changed = False
        items.sort(key=lambda item: (item["pixel_bbox"][1], item["pixel_bbox"][0]))
        used = [False] * len(items)
        merged_items: list[dict[str, Any]] = []

        for i, item in enumerate(items):
            if used[i]:
                continue

            group = [item]
            used[i] = True
            group_bbox = list(item["pixel_bbox"])

            expanded = True
            while expanded:
                expanded = False
                probe = dict(item)
                probe["pixel_bbox"] = group_bbox
                for j, candidate in enumerate(items):
                    if used[j]:
                        continue
                    if caption_boxes_should_merge(probe, candidate, page_width):
                        group.append(candidate)
                        used[j] = True
                        group_bbox = union_boxes([
                            group_bbox,
                            candidate["pixel_bbox"],
                        ])
                        expanded = True
                        changed = True

            if len(group) == 1:
                merged_items.append(group[0])
                continue

            best = max(group, key=lambda value: float(value["confidence"]))
            merged_items.append({
                "raw_index": best["raw_index"],
                "source_raw_indices": sorted(
                    int(source.get("raw_index", 0)) for source in group
                ),
                "class_id": best["class_id"],
                "class_name": best["class_name"],
                "confidence": round(max(float(source["confidence"]) for source in group), 6),
                "mean_confidence": round(
                    sum(float(source["confidence"]) for source in group) / len(group),
                    6,
                ),
                "pixel_bbox": group_bbox,
                "merged_fragment_count": len(group),
            })

        items = merged_items

    return sorted(items, key=lambda item: (item["pixel_bbox"][1], item["pixel_bbox"][0]))


def filter_caption_size(
    detections: list[dict[str, Any]],
    page_width: int,
    page_height: int,
) -> list[dict[str, Any]]:
    page_area = max(1.0, float(page_width * page_height))
    filtered: list[dict[str, Any]] = []
    for item in detections:
        bbox = item["pixel_bbox"]
        area_ratio = box_area(bbox) / page_area
        if box_width(bbox) < MIN_CAPTION_WIDTH:
            continue
        if box_height(bbox) < MIN_CAPTION_HEIGHT:
            continue
        if area_ratio < MIN_CAPTION_AREA_RATIO or area_ratio > MAX_CAPTION_AREA_RATIO:
            continue
        item = dict(item)
        item["page_area_ratio"] = round(area_ratio, 8)
        filtered.append(item)
    return filtered


def visual_parent_score(caption_box: list[int], visual_box: list[int], page_shape: tuple[int, int]) -> float:
    page_height, page_width = page_shape
    h_overlap = horizontal_overlap_ratio(caption_box, visual_box)
    gap_y = vertical_gap(caption_box, visual_box)
    gap_x = horizontal_gap(caption_box, visual_box)
    center_distance = math.hypot(
        box_center(caption_box)[0] - box_center(visual_box)[0],
        box_center(caption_box)[1] - box_center(visual_box)[1],
    )
    page_diagonal = max(1.0, math.hypot(page_width, page_height))

    distance_score = max(0.0, 1.0 - center_distance / page_diagonal)
    vertical_score = max(0.0, 1.0 - gap_y / max(1.0, page_height * 0.35))
    horizontal_gap_score = max(0.0, 1.0 - gap_x / max(1.0, page_width * 0.30))

    return (
        0.42 * h_overlap
        + 0.28 * vertical_score
        + 0.18 * distance_score
        + 0.12 * horizontal_gap_score
    )


def find_nearest_visual_parent(
    caption: dict[str, Any],
    figure_detections: list[dict[str, Any]],
    table_detections: list[dict[str, Any]],
    page_shape: tuple[int, int],
) -> Optional[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for item in figure_detections:
        score = visual_parent_score(caption["pixel_bbox"], item["pixel_bbox"], page_shape)
        candidates.append({
            "parent_type": "figure",
            "score": score,
            "detection": item,
        })
    for item in table_detections:
        score = visual_parent_score(caption["pixel_bbox"], item["pixel_bbox"], page_shape)
        candidates.append({
            "parent_type": "table",
            "score": score,
            "detection": item,
        })

    if not candidates:
        return None

    best = max(candidates, key=lambda value: value["score"])
    detection = best["detection"]
    return {
        "parent_type": best["parent_type"],
        "parent_score": round(float(best["score"]), 6),
        "parent_class_id": detection["class_id"],
        "parent_class_name": detection["class_name"],
        "parent_confidence": detection["confidence"],
        "parent_pixel_bbox": detection["pixel_bbox"],
        "parent_native_bbox": detection.get("native_bbox"),
        "parent_page": int(detection.get("page", -1)),
    }


def should_keep_as_figure_caption(
    caption: dict[str, Any],
    parent: Optional[dict[str, Any]],
    caption_text: str = "",
) -> bool:
    if EXCLUDE_SCHEME_CAPTIONS and looks_like_scheme_caption(caption_text):
        return False

    if looks_like_table_caption(caption_text):
        return False

    if looks_like_figure_caption(caption_text):
        return True

    if not ONLY_FIGURE_CAPTIONS:
        return True

    if is_explicit_table_caption_name(caption["class_name"]):
        return False

    normalized = normalize_class_name(caption["class_name"])
    explicitly_figure = any(
        word in normalized for word in ("figure", "image", "picture", "chart")
    )
    if explicitly_figure:
        return True

    if parent and parent["parent_type"] == "table" and parent["parent_score"] >= 0.30:
        return False

    if parent and parent["parent_type"] == "figure" and parent["parent_score"] >= 0.12:
        return True

    return True


def clean_joined_line(text: str) -> str:
    value = re.sub(r"\s+", " ", text).strip()
    value = re.sub(r"\s+([,.;:!?%\)\]\}])", r"\1", value)
    value = re.sub(r"([\(\[\{])\s+", r"\1", value)
    return value


def normalize_caption_whitespace(text: str) -> str:
    """将 PDF 排版空格和英文换行统一为可用于 JSON/CSV 的干净文本。"""
    value = str(text or "")
    value = value.replace("\u00ad", "")  # soft hyphen
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    value = _CAPTION_UNICODE_SPACES.sub(" ", value)
    value = re.sub(r"\s+", " ", value).strip()

    # 标点与括号附近不应保留排版空格。
    value = re.sub(r"\s+([,.;:!?%\)\]\}])", r"\1", value)
    value = re.sub(r"([\(\[\{])\s+", r"\1", value)
    value = re.sub(r"\s+([°℃])", r"\1", value)
    return value


def join_caption_lines(line_texts: list[str]) -> str:
    """
    将 Caption 的视觉行拼成单行文本。

    - 普通换行统一补一个空格；
    - 行尾是 / 或左括号时不补空格；
    - 行尾是硬连字符时默认保留连字符并直接接下一行，
      但 hetero- / and 这类并列前缀保留一个空格。
    """
    cleaned = [normalize_caption_whitespace(item) for item in line_texts]
    cleaned = [item for item in cleaned if item]
    if not cleaned:
        return ""

    result = cleaned[0]
    for next_line in cleaned[1:]:
        if not result:
            result = next_line
            continue

        if result.endswith(("/", "(", "[", "{")):
            result += next_line
        elif result.endswith(("-", "–", "—")):
            if _CAPTION_CONNECTOR_AFTER_HYPHEN.match(next_line):
                result += " " + next_line
            elif PRESERVE_HARD_HYPHEN_AT_LINE_BREAK:
                result += next_line
            else:
                result = result[:-1] + next_line
        else:
            result += " " + next_line

    return normalize_caption_whitespace(result)


def looks_like_scheme_caption(text: str) -> bool:
    return bool(SCHEME_CAPTION_START_PATTERN.match(str(text or "").strip()))


def looks_like_table_caption(text: str) -> bool:
    return bool(TABLE_CAPTION_START_PATTERN.match(str(text or "").strip()))


def looks_like_figure_caption(text: str) -> bool:
    return bool(FIGURE_CAPTION_START_PATTERN.match(str(text or "").strip()))


def native_union_boxes(boxes: list[list[float]]) -> list[float]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def extract_figure_id(caption_text: str) -> Optional[str]:
    match = FIGURE_ID_PATTERN.search(str(caption_text or ""))
    if not match:
        return None
    raw = re.sub(r"\s+", " ", match.group(0)).strip()
    return raw


def _balanced_caption_brackets(text: str) -> bool:
    value = str(text or "")
    return (
        value.count("(") <= value.count(")")
        and value.count("[") <= value.count("]")
        and value.count("{") <= value.count("}")
    )


def regex_caption_line_complete(text: str) -> bool:
    value = str(text or "").strip()
    if not value or not _balanced_caption_brackets(value):
        return False
    # A terminal mark may be followed by closing brackets/quotes, e.g. "... (proton).]".
    return bool(re.search(r"[.!?。！？][\]\)\}\"'”’]*\s*$", value))


def looks_like_body_paragraph_start(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    return bool(re.match(
        r'^(?:The|This|These|Those|We|Our|In\s+(?:this|the|our)|To\s+(?:investigate|study|understand|evaluate|examine)|'
        r'As\s+(?:shown|described|discussed)|After|Before|During|Upon|Because|Although|However|Therefore|Moreover|'
        r'Furthermore|Meanwhile|Consequently|Interestingly|Notably|Subsequently|Accordingly|From\s+Figure|For\s+comparison)\b',
        value,
        re.IGNORECASE,
    ))


def _horizontal_overlap_native(a: list[float], b: list[float]) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    denominator = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return overlap / denominator


def _vertical_distance_to_box(line_box: list[float], target_box: list[float]) -> float:
    if line_box[3] < target_box[1]:
        return target_box[1] - line_box[3]
    if line_box[1] > target_box[3]:
        return line_box[1] - target_box[3]
    return 0.0


def _native_intersection_ratio_of_line(line_box: list[float], target_box: list[float]) -> float:
    return intersection_area(line_box, target_box) / max(1.0, box_area(line_box))


def _normalize_font_family(font_name: str) -> str:
    value = str(font_name or "").strip().lower()
    value = re.sub(
        r'(bold|semibold|demibold|demi|black|heavy|medium|regular|roman|italic|oblique|light|condensed|expanded)',
        '',
        value,
    )
    value = re.sub(r'[^a-z0-9]+', '', value)
    return value or str(font_name or "").strip().lower()


def _span_is_bold(span: dict[str, Any]) -> bool:
    font = str(span.get("font", "")).lower()
    return any(token in font for token in ("bold", "semibold", "demi", "black", "heavy"))


def _span_is_italic(span: dict[str, Any]) -> bool:
    font = str(span.get("font", "")).lower()
    return any(token in font for token in ("italic", "oblique"))


def get_page_line_records(page: fitz.Page) -> list[dict[str, Any]]:
    """
    从 PDF 原生 span 重建视觉文本行，并保留字体、字号、粗体比例等版式特征。

    block_no 只作为弱特征，不再用作 Caption 的硬边界。
    """
    page_dict = page.get_text("dict")
    page_width = max(1.0, float(page.rect.width))
    page_height = max(1.0, float(page.rect.height))
    records: list[dict[str, Any]] = []

    for block_no, block in enumerate(page_dict.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line_no, line in enumerate(block.get("lines", [])):
            spans = []
            for span in line.get("spans", []):
                value = str(span.get("text", ""))
                if not value.strip():
                    continue
                bbox = [float(v) for v in span.get("bbox", (0, 0, 0, 0))]
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue
                spans.append({
                    "text": value,
                    "bbox": bbox,
                    "font": str(span.get("font", "")),
                    "size": float(span.get("size", 0.0) or 0.0),
                    "flags": int(span.get("flags", 0) or 0),
                    "bold": _span_is_bold(span),
                    "italic": _span_is_italic(span),
                })

            if not spans:
                continue

            spans.sort(key=lambda item: item["bbox"][0])
            line_text = clean_joined_line("".join(span["text"] for span in spans))
            if not line_text:
                continue

            bbox = [
                min(span["bbox"][0] for span in spans),
                min(span["bbox"][1] for span in spans),
                max(span["bbox"][2] for span in spans),
                max(span["bbox"][3] for span in spans),
            ]
            char_weights = [max(1, len(span["text"].strip())) for span in spans]
            total_chars = max(1, sum(char_weights))
            font_size = sum(span["size"] * weight for span, weight in zip(spans, char_weights)) / total_chars
            bold_ratio = sum(weight for span, weight in zip(spans, char_weights) if span["bold"]) / total_chars
            italic_ratio = sum(weight for span, weight in zip(spans, char_weights) if span["italic"]) / total_chars

            family_weights: dict[str, int] = defaultdict(int)
            raw_font_weights: dict[str, int] = defaultdict(int)
            for span, weight in zip(spans, char_weights):
                family_weights[_normalize_font_family(span["font"])] += weight
                raw_font_weights[span["font"]] += weight
            dominant_family = max(family_weights, key=family_weights.get) if family_weights else ""
            dominant_font = max(raw_font_weights, key=raw_font_weights.get) if raw_font_weights else ""

            records.append({
                "text": line_text,
                "bbox": bbox,
                "spans": spans,
                "words": re.findall(r"\S+", line_text),
                "word_count": len(re.findall(r"\S+", line_text)),
                "block_no": int(block_no),
                "line_no": int(line_no),
                "font_size": round(float(font_size), 4),
                "font_family": dominant_family,
                "dominant_font": dominant_font,
                "bold_ratio": round(float(bold_ratio), 4),
                "italic_ratio": round(float(italic_ratio), 4),
                "line_height": max(1.0, bbox[3] - bbox[1]),
                "width_ratio": (bbox[2] - bbox[0]) / page_width,
                "x0_ratio": bbox[0] / page_width,
                "x1_ratio": bbox[2] / page_width,
                "y0_ratio": bbox[1] / page_height,
                "y1_ratio": bbox[3] / page_height,
            })

    records.sort(key=lambda item: (
        round(float(item["bbox"][1]), 2),
        float(item["bbox"][0]),
        int(item["block_no"]),
        int(item["line_no"]),
    ))
    for index, item in enumerate(records):
        item["index"] = index
    return records


def _vertical_overlap_ratio_native(a: list[float], b: list[float]) -> float:
    overlap = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / max(1.0, min(box_height(a), box_height(b)))


def _line_center_y(line: dict[str, Any]) -> float:
    return (float(line["bbox"][1]) + float(line["bbox"][3])) / 2.0


def _line_char_weight(line: dict[str, Any]) -> int:
    return max(1, len(normalize_caption_whitespace(line.get("text", ""))))


def _merge_line_record_group(
    group: list[dict[str, Any]],
    page_width: float,
    page_height: float,
) -> dict[str, Any]:
    ordered = sorted(group, key=lambda item: float(item["bbox"][0]))
    texts = [normalize_caption_whitespace(item.get("text", "")) for item in ordered]
    merged_text = normalize_caption_whitespace(" ".join(item for item in texts if item))
    boxes = [item["bbox"] for item in ordered]
    bbox = native_union_boxes(boxes)

    weights = [_line_char_weight(item) for item in ordered]
    total_weight = max(1, sum(weights))
    font_size = sum(float(item.get("font_size", 0.0)) * w for item, w in zip(ordered, weights)) / total_weight
    bold_ratio = sum(float(item.get("bold_ratio", 0.0)) * w for item, w in zip(ordered, weights)) / total_weight
    italic_ratio = sum(float(item.get("italic_ratio", 0.0)) * w for item, w in zip(ordered, weights)) / total_weight

    family_weights: dict[str, int] = defaultdict(int)
    font_weights: dict[str, int] = defaultdict(int)
    all_spans: list[dict[str, Any]] = []
    source_blocks: set[int] = set()
    source_lines: list[tuple[int, int]] = []
    for item, weight in zip(ordered, weights):
        family_weights[str(item.get("font_family", ""))] += weight
        font_weights[str(item.get("dominant_font", ""))] += weight
        all_spans.extend(item.get("spans", []))
        source_blocks.add(int(item.get("block_no", -1)))
        source_lines.append((int(item.get("block_no", -1)), int(item.get("line_no", -1))))

    dominant_family = max(family_weights, key=family_weights.get) if family_weights else ""
    dominant_font = max(font_weights, key=font_weights.get) if font_weights else ""
    dominant_block = max(
        ordered,
        key=lambda item: _line_char_weight(item),
    ).get("block_no", -1)

    return {
        "text": merged_text,
        "bbox": bbox,
        "spans": all_spans,
        "words": re.findall(r"\S+", merged_text),
        "word_count": len(re.findall(r"\S+", merged_text)),
        "block_no": int(dominant_block),
        "line_no": min(int(item.get("line_no", -1)) for item in ordered),
        "font_size": round(float(font_size), 4),
        "font_family": dominant_family,
        "dominant_font": dominant_font,
        "bold_ratio": round(float(bold_ratio), 4),
        "italic_ratio": round(float(italic_ratio), 4),
        "line_height": max(1.0, bbox[3] - bbox[1]),
        "width_ratio": (bbox[2] - bbox[0]) / max(1.0, page_width),
        "x0_ratio": bbox[0] / max(1.0, page_width),
        "x1_ratio": bbox[2] / max(1.0, page_width),
        "y0_ratio": bbox[1] / max(1.0, page_height),
        "y1_ratio": bbox[3] / max(1.0, page_height),
        "merged_row_fragment_count": len(ordered),
        "source_block_nos": sorted(source_blocks),
        "source_block_lines": source_lines,
    }


def _caption_column_guard(
    model_native_bbox: list[float],
    page: fitz.Page,
    figure_native_bbox: Optional[list[float]] = None,
    anchor_hint: Optional[dict[str, Any]] = None,
) -> list[float]:
    """构建 Caption 所属栏位的横向保护区。"""
    page_left = float(page.rect.x0)
    page_right = float(page.rect.x1)

    model_left = float(model_native_bbox[0]) - CAPTION_COLUMN_MODEL_PAD_PT
    model_right = float(model_native_bbox[2]) + CAPTION_COLUMN_MODEL_PAD_PT

    guard_left = model_left
    guard_right = model_right

    if anchor_hint is not None:
        anchor_box = anchor_hint.get("bbox", model_native_bbox)
        guard_left = min(guard_left, float(anchor_box[0]) - CAPTION_COLUMN_MODEL_PAD_PT)
        # 不直接用 anchor 的 x2 截断，因为首行可能比后续行短。

    if CAPTION_COLUMN_USE_FIGURE_GUARD and figure_native_bbox:
        figure_left = float(figure_native_bbox[0]) - CAPTION_COLUMN_FIGURE_PAD_PT
        figure_right = float(figure_native_bbox[2]) + CAPTION_COLUMN_FIGURE_PAD_PT
        guard_left = max(page_left, min(guard_left, figure_left))
        # Figure 的右边界是阻止跨入相邻正文栏的强边界。
        guard_right = min(guard_right, figure_right)

    guard_left = max(page_left, guard_left)
    guard_right = min(page_right, guard_right)
    if guard_right <= guard_left:
        guard_left = max(page_left, float(model_native_bbox[0]) - CAPTION_COLUMN_MODEL_PAD_PT)
        guard_right = min(page_right, float(model_native_bbox[2]) + CAPTION_COLUMN_MODEL_PAD_PT)

    return [guard_left, float(page.rect.y0), guard_right, float(page.rect.y1)]


def _horizontal_inside_ratio(box: list[float], guard: list[float]) -> float:
    overlap = max(0.0, min(float(box[2]), float(guard[2])) - max(float(box[0]), float(guard[0])))
    return overlap / max(1.0, box_width(box))


def _line_within_caption_column(line: dict[str, Any], guard: list[float]) -> bool:
    box = line["bbox"]
    inside_ratio = _horizontal_inside_ratio(box, guard)
    center_x = box_center(box)[0]
    center_ok = (
        float(guard[0]) - CAPTION_COLUMN_MAX_CENTER_OVERRUN_PT
        <= center_x
        <= float(guard[2]) + CAPTION_COLUMN_MAX_CENTER_OVERRUN_PT
    )
    return bool(inside_ratio >= CAPTION_COLUMN_MIN_LINE_INSIDE_RATIO and center_ok)


def _font_size_similarity_for_merge(left: dict[str, Any], right: dict[str, Any]) -> float:
    left_size = max(0.1, float(left.get("font_size", 0.0) or 0.0))
    right_size = max(0.1, float(right.get("font_size", 0.0) or 0.0))
    return min(left_size, right_size) / max(left_size, right_size)


def _should_merge_caption_row_fragments(
    left: dict[str, Any],
    right: dict[str, Any],
    model_native_bbox: list[float],
    page_width: float,
    column_guard: list[float],
) -> bool:
    left_box = left["bbox"]
    right_box = right["bbox"]

    if not _line_within_caption_column(left, column_guard):
        return False
    if not _line_within_caption_column(right, column_guard):
        return False

    if _vertical_overlap_ratio_native(left_box, right_box) < CAPTION_ROW_MERGE_MIN_VERTICAL_OVERLAP:
        return False

    height_ref = max(1.0, min(box_height(left_box), box_height(right_box)))
    center_diff = abs(_line_center_y(left) - _line_center_y(right))
    if center_diff > height_ref * CAPTION_ROW_MERGE_Y_TOLERANCE_RATIO:
        return False

    gap = max(0.0, float(right_box[0]) - float(left_box[2]))
    max_gap = min(
        CAPTION_ROW_MERGE_MAX_GAP_PT,
        max(36.0, page_width * CAPTION_ROW_MERGE_MAX_GAP_PAGE_RATIO),
    )
    if gap > max_gap:
        return False

    # 不同 PDF block 在同一高度时，很可能是左右栏文字；仅允许较小间距。
    different_block = int(left.get("block_no", -1)) != int(right.get("block_no", -1))
    if different_block and gap > CAPTION_ROW_MERGE_CROSS_BLOCK_MAX_GAP_PT:
        return False

    font_similarity = _font_size_similarity_for_merge(left, right)
    if font_similarity < CAPTION_ROW_MERGE_MIN_FONT_SIZE_SIMILARITY:
        return False

    left_family = str(left.get("font_family", ""))
    right_family = str(right.get("font_family", ""))
    if left_family and right_family and left_family != right_family:
        if gap > CAPTION_ROW_MERGE_DIFFERENT_FONT_MAX_GAP_PT:
            return False

    union_box = native_union_boxes([left_box, right_box])
    if _horizontal_inside_ratio(union_box, column_guard) < CAPTION_COLUMN_MIN_LINE_INSIDE_RATIO:
        return False

    # 保留原有的双栏保护。
    left_width_ratio = box_width(left_box) / max(1.0, page_width)
    right_width_ratio = box_width(right_box) / max(1.0, page_width)
    if (
        gap > page_width * CAPTION_ROW_MERGE_TWO_COLUMN_GAP_RATIO
        and left_width_ratio >= CAPTION_ROW_MERGE_WIDE_FRAGMENT_RATIO
        and right_width_ratio >= CAPTION_ROW_MERGE_WIDE_FRAGMENT_RATIO
    ):
        return False

    return True


def merge_caption_row_fragments(
    page_lines: list[dict[str, Any]],
    model_native_bbox: list[float],
    page: fitz.Page,
    figure_native_bbox: Optional[list[float]] = None,
    anchor_hint: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """仅在 Caption 所属栏位内合并同一视觉行碎片。"""
    if not ENABLE_CAPTION_ROW_FRAGMENT_MERGE or len(page_lines) < 2:
        return page_lines

    page_width = max(1.0, float(page.rect.width))
    page_height = max(1.0, float(page.rect.height))
    column_guard = _caption_column_guard(
        model_native_bbox=model_native_bbox,
        page=page,
        figure_native_bbox=figure_native_bbox,
        anchor_hint=anchor_hint,
    )

    y_min = float(model_native_bbox[1]) - CAPTION_ROW_MERGE_ABOVE_MODEL_PT
    y_max = float(model_native_bbox[3]) + CAPTION_ROW_MERGE_BELOW_MODEL_PT

    near = [
        item for item in page_lines
        if item["bbox"][3] >= y_min and item["bbox"][1] <= y_max
    ]
    far = [item for item in page_lines if item not in near]
    near.sort(key=lambda item: (_line_center_y(item), float(item["bbox"][0])))

    row_groups: list[list[dict[str, Any]]] = []
    for item in near:
        placed = False
        for row in row_groups:
            reference = row[0]
            height_ref = max(1.0, min(box_height(reference["bbox"]), box_height(item["bbox"])))
            if (
                abs(_line_center_y(reference) - _line_center_y(item))
                <= height_ref * CAPTION_ROW_MERGE_Y_TOLERANCE_RATIO
                and _vertical_overlap_ratio_native(reference["bbox"], item["bbox"])
                >= CAPTION_ROW_MERGE_MIN_VERTICAL_OVERLAP
            ):
                row.append(item)
                placed = True
                break
        if not placed:
            row_groups.append([item])

    merged_near: list[dict[str, Any]] = []
    for row in row_groups:
        row = sorted(row, key=lambda item: float(item["bbox"][0]))
        current_group = [row[0]]
        current_record = row[0]
        for item in row[1:]:
            if _should_merge_caption_row_fragments(
                current_record,
                item,
                model_native_bbox,
                page_width,
                column_guard,
            ):
                current_group.append(item)
                current_record = _merge_line_record_group(current_group, page_width, page_height)
            else:
                merged_near.append(
                    _merge_line_record_group(current_group, page_width, page_height)
                    if len(current_group) > 1 else current_group[0]
                )
                current_group = [item]
                current_record = item
        merged_near.append(
            _merge_line_record_group(current_group, page_width, page_height)
            if len(current_group) > 1 else current_group[0]
        )

    result = far + merged_near
    result.sort(key=lambda item: (
        round(float(item["bbox"][1]), 2),
        float(item["bbox"][0]),
        int(item.get("block_no", -1)),
        int(item.get("line_no", -1)),
    ))
    for index, item in enumerate(result):
        item["index"] = index
    return result


def find_regex_caption_anchor(
    page_lines: list[dict[str, Any]],
    model_native_bbox: list[float],
) -> Optional[dict[str, Any]]:
    """在模型候选框附近，用少量正则锁定 Figure/Fig 起始行。"""
    search_box = [
        model_native_bbox[0] - REGEX_ANCHOR_SEARCH_PAD_X_PT,
        model_native_bbox[1] - REGEX_ANCHOR_SEARCH_PAD_Y_PT,
        model_native_bbox[2] + REGEX_ANCHOR_SEARCH_PAD_X_PT,
        model_native_bbox[3] + REGEX_ANCHOR_SEARCH_PAD_Y_PT,
    ]
    model_center = box_center(model_native_bbox)
    candidates: list[tuple[float, dict[str, Any]]] = []

    for line in page_lines:
        text_value = line["text"]
        if not looks_like_figure_caption(text_value):
            continue
        if looks_like_table_caption(text_value) or looks_like_scheme_caption(text_value):
            continue

        line_box = line["bbox"]
        distance_y = _vertical_distance_to_box(line_box, search_box)
        if distance_y > REGEX_ANCHOR_MAX_DISTANCE_PT:
            continue

        overlap_model = _horizontal_overlap_native(line_box, model_native_bbox)
        overlap_search = _native_intersection_ratio_of_line(line_box, search_box)
        center = box_center(line_box)
        center_x_distance = abs(center[0] - model_center[0])
        if (
            overlap_model < REGEX_ANCHOR_MIN_HORIZONTAL_OVERLAP
            and overlap_search <= 0
            and not (search_box[0] <= center[0] <= search_box[2])
        ):
            continue

        score = 7.0
        score += 3.0 * min(1.0, overlap_model)
        score += 2.0 * min(1.0, overlap_search)
        score += max(0.0, 2.0 - distance_y / 24.0)
        score += max(0.0, 1.0 - center_x_distance / 180.0)
        score += 0.4 if line.get("bold_ratio", 0.0) > 0.15 else 0.0
        candidates.append((score, line))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1]["bbox"][1], item[1]["bbox"][0]))
    return candidates[0][1]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _ratio_similarity(a: float, b: float) -> float:
    denominator = max(abs(float(a)), abs(float(b)), 1e-6)
    return _clamp01(1.0 - abs(float(a) - float(b)) / denominator)


def _font_size_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    return _ratio_similarity(float(a.get("font_size", 0.0)), float(b.get("font_size", 0.0)))


def _font_family_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    fa = str(a.get("font_family", ""))
    fb = str(b.get("font_family", ""))
    if not fa or not fb:
        return 0.5
    if fa == fb:
        return 1.0
    if fa in fb or fb in fa:
        return 0.7
    return 0.0


def _line_distance_to_model(line_box: list[float], model_box: list[float]) -> float:
    return _vertical_distance_to_box(line_box, model_box)


def _same_visual_row(a: dict[str, Any], b: dict[str, Any]) -> bool:
    height_ref = max(1.0, min(float(a["line_height"]), float(b["line_height"])))
    center_diff = abs(box_center(a["bbox"])[1] - box_center(b["bbox"])[1])
    return center_diff <= height_ref * LAYOUT_SCORE_TWO_COLUMN_ROW_Y_TOLERANCE


def _is_two_column_transition(
    anchor: dict[str, Any],
    candidate: dict[str, Any],
    page_lines: list[dict[str, Any]],
    page_width: float,
    model_native_bbox: Optional[list[float]] = None,
    figure_native_bbox: Optional[list[float]] = None,
) -> bool:
    """识别“宽 Figure/Caption 区域之后，同一视觉行出现左右两栏正文”的版式切换。"""
    reference_width_ratio = float(anchor.get("width_ratio", 0.0))
    if model_native_bbox:
        reference_width_ratio = max(
            reference_width_ratio,
            box_width(model_native_bbox) / max(1.0, page_width),
        )
    if figure_native_bbox:
        reference_width_ratio = max(
            reference_width_ratio,
            box_width(figure_native_bbox) / max(1.0, page_width),
        )
    if reference_width_ratio < LAYOUT_SCORE_FULL_WIDTH_THRESHOLD:
        return False
    if float(candidate.get("width_ratio", 1.0)) > LAYOUT_SCORE_COLUMN_WIDTH_THRESHOLD:
        return False

    for other in page_lines:
        if other["index"] == candidate["index"]:
            continue
        if float(other.get("width_ratio", 1.0)) > LAYOUT_SCORE_COLUMN_WIDTH_THRESHOLD:
            continue
        if not _same_visual_row(candidate, other):
            continue
        if horizontal_gap(candidate["bbox"], other["bbox"]) <= page_width * 0.025:
            continue
        combined_x0 = min(candidate["bbox"][0], other["bbox"][0])
        combined_x1 = max(candidate["bbox"][2], other["bbox"][2])
        if (combined_x1 - combined_x0) / max(1.0, page_width) >= 0.62:
            return True
    return False


def _is_hard_caption_boundary(text_value: str) -> bool:
    value = str(text_value or "").strip()
    if not value:
        return False
    if looks_like_table_caption(value) or looks_like_scheme_caption(value):
        return True
    if looks_like_figure_caption(value):
        return True
    if NON_CAPTION_SECTION_PATTERN.match(value):
        return True
    return False


def _candidate_lines_after_anchor(
    page_lines: list[dict[str, Any]],
    anchor: dict[str, Any],
    page_height: float,
) -> list[dict[str, Any]]:
    anchor_box = anchor["bbox"]
    max_y = min(float(page_height), anchor_box[3] + LAYOUT_SCORE_SEARCH_BELOW_PT)
    candidates = []
    for line in page_lines:
        if line["index"] == anchor["index"]:
            continue
        if line["bbox"][1] < anchor_box[1] - 1.0:
            continue
        if line["bbox"][1] > max_y:
            continue
        candidates.append(line)
    candidates.sort(key=lambda item: (
        round(float(item["bbox"][1]), 2),
        float(item["bbox"][0]),
    ))
    return candidates


def _pick_next_reading_line(
    remaining: list[dict[str, Any]],
    previous: dict[str, Any],
    anchor: dict[str, Any],
    page_width: float,
) -> Optional[dict[str, Any]]:
    """
    从下方候选中选择最可能的下一视觉行。

    不依赖 block_no；优先最小垂直间距，再考虑与上一行/起始行的横向关系。
    """
    possible: list[tuple[tuple[float, ...], dict[str, Any]]] = []
    previous_box = previous["bbox"]
    prev_height = max(1.0, float(previous.get("line_height", box_height(previous_box))))

    for line in remaining:
        line_box = line["bbox"]
        if line_box[1] < previous_box[1] - 0.5:
            continue
        gap = max(0.0, line_box[1] - previous_box[3])
        height_ref = max(1.0, min(prev_height, float(line.get("line_height", box_height(line_box)))))
        gap_ratio = gap / height_ref
        if gap_ratio > LAYOUT_SCORE_HARD_STOP_GAP_RATIO:
            continue

        overlap_prev = _horizontal_overlap_native(previous_box, line_box)
        overlap_anchor = _horizontal_overlap_native(anchor["bbox"], line_box)
        x0_shift = abs(line_box[0] - previous_box[0])
        anchor_x0_shift = abs(line_box[0] - anchor["bbox"][0])
        center_diff = abs(box_center(line_box)[0] - box_center(previous_box)[0])

        if (
            overlap_prev < LAYOUT_SCORE_MIN_PREVIOUS_OVERLAP
            and overlap_anchor < LAYOUT_SCORE_MIN_ANCHOR_OVERLAP
            and x0_shift > LAYOUT_SCORE_MAX_X0_SHIFT_PT
            and anchor_x0_shift > LAYOUT_SCORE_MAX_X0_SHIFT_PT
        ):
            continue

        key = (
            gap,
            0.0 if line["block_no"] == previous["block_no"] else 0.20,
            -max(overlap_prev, overlap_anchor),
            min(x0_shift, anchor_x0_shift),
            center_diff / max(1.0, page_width),
            line_box[1],
            line_box[0],
        )
        possible.append((key, line))

    if not possible:
        return None
    possible.sort(key=lambda item: item[0])
    return possible[0][1]


def _score_caption_line(
    line: dict[str, Any],
    previous: dict[str, Any],
    anchor: dict[str, Any],
    model_native_bbox: list[float],
    figure_native_bbox: Optional[list[float]],
    page_lines: list[dict[str, Any]],
    page_width: float,
) -> tuple[float, dict[str, Any]]:
    line_box = line["bbox"]
    prev_box = previous["bbox"]
    anchor_box = anchor["bbox"]

    gap = max(0.0, line_box[1] - prev_box[3])
    height_ref = max(1.0, min(float(previous["line_height"]), float(line["line_height"])))
    gap_ratio = gap / height_ref

    overlap_prev = _horizontal_overlap_native(prev_box, line_box)
    overlap_anchor = _horizontal_overlap_native(anchor_box, line_box)
    x0_similarity = _clamp01(1.0 - abs(line_box[0] - anchor_box[0]) / max(45.0, page_width * 0.20))
    width_similarity = _ratio_similarity(box_width(line_box), box_width(anchor_box))
    font_size_similarity = _font_size_similarity(line, anchor)
    font_family_similarity = _font_family_similarity(line, anchor)
    bold_similarity = _clamp01(1.0 - abs(float(line.get("bold_ratio", 0.0)) - float(anchor.get("bold_ratio", 0.0))))

    inside_model = _native_intersection_ratio_of_line(line_box, model_native_bbox)
    model_distance = _line_distance_to_model(line_box, model_native_bbox)
    if model_distance <= LAYOUT_SCORE_MODEL_NEAR_DISTANCE_PT:
        model_proximity = 1.0
    elif model_distance >= LAYOUT_SCORE_MODEL_FAR_DISTANCE_PT:
        model_proximity = 0.0
    else:
        model_proximity = 1.0 - (
            model_distance - LAYOUT_SCORE_MODEL_NEAR_DISTANCE_PT
        ) / max(1.0, LAYOUT_SCORE_MODEL_FAR_DISTANCE_PT - LAYOUT_SCORE_MODEL_NEAR_DISTANCE_PT)

    figure_overlap = 0.0
    if figure_native_bbox:
        figure_overlap = _horizontal_overlap_native(line_box, figure_native_bbox)

    if 0.0 <= gap_ratio <= 1.35:
        gap_score = 1.0
    elif gap_ratio <= 1.80:
        gap_score = 0.35
    elif gap_ratio <= LAYOUT_SCORE_MAX_NEXT_GAP_RATIO:
        gap_score = -0.60
    else:
        gap_score = -1.0

    two_column_transition = _is_two_column_transition(
        anchor, line, page_lines, page_width, model_native_bbox, figure_native_bbox
    )
    font_size_change = 1.0 - font_size_similarity
    x0_shift = abs(line_box[0] - anchor_box[0])
    paragraph_indent = (
        x0_shift >= LAYOUT_SCORE_PARAGRAPH_INDENT_PT
        and overlap_anchor < 0.75
        and line["block_no"] != previous["block_no"]
    )

    score = 0.0
    score += 1.65 * font_size_similarity
    score += 0.80 * font_family_similarity
    score += 0.35 * bold_similarity
    score += 1.35 * gap_score
    score += 1.20 * max(overlap_prev, overlap_anchor)
    score += 0.95 * x0_similarity
    score += 0.80 * width_similarity
    score += 1.35 * max(inside_model, model_proximity)
    score += 0.70 * figure_overlap
    score += 0.18 if line["block_no"] == previous["block_no"] else 0.0

    if two_column_transition:
        score -= 12.0
    if gap_ratio > LAYOUT_SCORE_MAX_NEXT_GAP_RATIO:
        score -= 3.5
    if font_size_change > LAYOUT_SCORE_FONT_SIZE_TOLERANCE_RATIO:
        score -= 2.4 * _clamp01(
            (font_size_change - LAYOUT_SCORE_FONT_SIZE_TOLERANCE_RATIO) / 0.35
        )
    if paragraph_indent:
        score -= 1.35
    if model_distance > LAYOUT_SCORE_MODEL_FAR_DISTANCE_PT:
        score -= 0.65

    # 文本只作为弱特征，不直接决定边界。
    if CONTINUATION_LINE_START_PATTERN.match(line["text"]):
        score += 0.22
    if regex_caption_line_complete(previous["text"]):
        score -= 0.08
    if looks_like_body_paragraph_start(line["text"]) and line["block_no"] != previous["block_no"]:
        score -= 0.65

    features = {
        "gap": round(gap, 4),
        "gap_ratio": round(gap_ratio, 4),
        "overlap_previous": round(overlap_prev, 4),
        "overlap_anchor": round(overlap_anchor, 4),
        "x0_similarity": round(x0_similarity, 4),
        "width_similarity": round(width_similarity, 4),
        "font_size_similarity": round(font_size_similarity, 4),
        "font_family_similarity": round(font_family_similarity, 4),
        "bold_similarity": round(bold_similarity, 4),
        "inside_model_ratio": round(inside_model, 4),
        "model_distance": round(model_distance, 4),
        "model_proximity": round(model_proximity, 4),
        "figure_overlap": round(figure_overlap, 4),
        "two_column_transition": bool(two_column_transition),
        "paragraph_indent": bool(paragraph_indent),
        "same_block_as_previous": bool(line["block_no"] == previous["block_no"]),
    }
    return float(score), features


def _caption_text_requires_continuation(text_value: str) -> bool:
    """判断当前 Caption 是否仍明显处于未完成状态。句号只表示一句结束，不等于 Caption 必然结束。"""
    value = re.sub(r"\s+", " ", str(text_value or "")).strip()
    if not value:
        return True

    # 未闭合括号、方括号或花括号。
    if value.count("(") > value.count(")"):
        return True
    if value.count("[") > value.count("]"):
        return True
    if value.count("{") > value.count("}"):
        return True

    # 明显未完成的标点或连接词。
    if re.search(r"[,;:：，；/\-–—]\s*$", value):
        return True
    if re.search(
        r"\b(?:the|a|an|and|or|of|in|to|for|with|by|as|at|on|from|between|into|through|which|that|where|while|whereas|showing|including|corresponding\s+to)\s*$",
        value,
        re.IGNORECASE,
    ):
        return True

    # 句末符号后允许闭合括号/方括号/引号。
    # 例如 "[Color labels: ... (proton).]" 必须判定为完整，而不是继续吞正文。
    return not bool(re.search(r"[.!?。！？][\]\)\}\"'”’]*\s*$", value))


def _expanded_model_guard(model_native_bbox: list[float], page: fitz.Page) -> list[float]:
    return [
        max(float(page.rect.x0), float(model_native_bbox[0]) - STATE_MODEL_PAD_X_PT),
        max(float(page.rect.y0), float(model_native_bbox[1]) - STATE_MODEL_PAD_TOP_PT),
        min(float(page.rect.x1), float(model_native_bbox[2]) + STATE_MODEL_PAD_X_PT),
        min(float(page.rect.y1), float(model_native_bbox[3]) + STATE_MODEL_PAD_BOTTOM_PT),
    ]


def _line_is_in_model_guard(line: dict[str, Any], model_guard: list[float]) -> bool:
    bbox = line["bbox"]
    overlap = _native_intersection_ratio_of_line(bbox, model_guard)
    cx, cy = box_center(bbox)
    center_inside = (
        model_guard[0] <= cx <= model_guard[2]
        and model_guard[1] <= cy <= model_guard[3]
    )
    return bool(overlap >= STATE_MIN_MODEL_LINE_OVERLAP or center_inside)



def _caption_specific_continuation_start(text: str) -> bool:
    """Strong lexical cues that a new sentence/line still belongs to a figure caption."""
    value = normalize_caption_whitespace(text)
    if not value:
        return False
    return bool(re.match(
        r"^(?:"
        r"\([A-Za-z0-9]+\)\s*|"
        r"(?:inset|note|notes|color\s+labels?|colour\s+labels?|color\s+code|colour\s+code|"
        r"scale\s+bar|legend)\b|"
        r"(?:black|red|blue|green|orange|purple|gray|grey)\s+(?:line|trace|curve|bars?|circles?|squares?)\b|"
        r"(?:where|which|whereas|while|showing|corresponding\s+to|respectively)\b"
        r")",
        value,
        re.IGNORECASE,
    ))


def _looks_like_body_transition_after_complete_caption(
    candidate: dict[str, Any],
    previous: dict[str, Any],
    anchor: dict[str, Any],
    features: dict[str, Any],
    current_text: str,
    in_model_guard: bool,
) -> bool:
    """
    Conservative body-text barrier used only after the current caption has formed
    a syntactically complete sentence.

    It does not stop legitimate multi-sentence captions merely because the next
    sentence starts with "The"/"This".  A stop requires body-like wording plus
    a layout discontinuity (new block, paragraph indent, weaker alignment, larger
    gap, font change, or leaving the visual-model guard).
    """
    if _caption_text_requires_continuation(current_text):
        return False

    candidate_text = normalize_caption_whitespace(candidate.get("text", ""))
    if not candidate_text:
        return True
    if _caption_specific_continuation_start(candidate_text):
        return False

    body_like = looks_like_body_paragraph_start(candidate_text)
    if not body_like:
        return False

    # High-confidence prose cues.  These are uncommon as a continuation of the
    # caption that is itself being described, but common in the article body.
    explicit_figure_reference = bool(re.search(
        r"\b(?:Figure|Fig\.?|Scheme)\s*(?:S\s*[-–—]?\s*)?\d+[A-Za-z]?\b",
        candidate_text,
        re.IGNORECASE,
    ))
    first_person_prose = bool(re.match(r"^(?:We|Our)\b", candidate_text, re.IGNORECASE))
    shown_in_figure_prose = bool(re.search(
        r"\b(?:shown|seen|illustrated|displayed|presented)\s+in\s+(?:Figure|Fig\.?|Scheme)\b",
        candidate_text,
        re.IGNORECASE,
    ))
    if first_person_prose or shown_in_figure_prose:
        return True
    if explicit_figure_reference and len(normalize_caption_whitespace(current_text)) >= 80:
        return True

    same_block = int(candidate.get("block_no", -1)) == int(previous.get("block_no", -2))
    gap_ratio = float(features.get("gap_ratio", 999.0))
    overlap = max(
        float(features.get("overlap_previous", 0.0)),
        float(features.get("overlap_anchor", 0.0)),
    )
    font_similarity = float(features.get("font_size_similarity", 0.0))
    paragraph_indent = bool(features.get("paragraph_indent", False))
    x0_shift = abs(float(candidate["bbox"][0]) - float(anchor["bbox"][0]))

    # A new PDF block after a complete caption is a strong paragraph boundary.
    if not same_block:
        return True

    # Even inside one PDF block, require strong caption-like layout continuity.
    weak_layout_continuity = (
        not in_model_guard
        or paragraph_indent
        or gap_ratio > 0.90
        or overlap < 0.45
        or font_similarity < 0.90
        or x0_shift > 18.0
    )
    return bool(weak_layout_continuity)


def _can_adopt_caption_block(
    candidate: dict[str, Any],
    previous: dict[str, Any],
    anchor: dict[str, Any],
    features: dict[str, Any],
    current_text: str,
) -> bool:
    """只有当前句子未完成时，才允许进入新的 PDF 文本块。"""
    if not _caption_text_requires_continuation(current_text):
        return False

    gap_ratio = float(features.get("gap_ratio", 999.0))
    overlap = max(
        float(features.get("overlap_previous", 0.0)),
        float(features.get("overlap_anchor", 0.0)),
    )
    x0_shift = abs(float(candidate["bbox"][0]) - float(anchor["bbox"][0]))
    font_similarity = float(features.get("font_size_similarity", 0.0))

    return bool(
        gap_ratio <= STATE_ADOPT_MAX_GAP_RATIO
        and overlap >= STATE_ADOPT_MIN_HORIZONTAL_OVERLAP
        and x0_shift <= STATE_ADOPT_MAX_X0_SHIFT_PT
        and font_similarity >= STATE_ADOPT_MIN_FONT_SIZE_SIMILARITY
        and not bool(features.get("two_column_transition", False))
    )


def _can_continue_inside_active_block(
    candidate: dict[str, Any],
    previous: dict[str, Any],
    anchor: dict[str, Any],
    features: dict[str, Any],
    current_text: str,
    in_model_guard: bool,
) -> bool:
    """控制同一个 Caption 文本块中的后续行，兼顾多句 Caption 与正文隔离。"""
    gap_ratio = float(features.get("gap_ratio", 999.0))
    overlap = max(
        float(features.get("overlap_previous", 0.0)),
        float(features.get("overlap_anchor", 0.0)),
    )
    x0_shift = abs(float(candidate["bbox"][0]) - float(anchor["bbox"][0]))
    font_similarity = float(features.get("font_size_similarity", 0.0))

    if bool(features.get("two_column_transition", False)):
        return False

    # V17: 即使视觉模型把框画得过大，只要当前 Caption 已完整，
    # 也不能因为正文仍落在模型框内就无条件吞入。
    if _looks_like_body_transition_after_complete_caption(
        candidate=candidate,
        previous=previous,
        anchor=anchor,
        features=features,
        current_text=current_text,
        in_model_guard=in_model_guard,
    ):
        return False

    # 模型框覆盖的文本行优先保留，但仍受上面的正文边界保护。
    if in_model_guard:
        return bool(
            gap_ratio <= STATE_ACTIVE_BLOCK_MAX_GAP_RATIO
            and x0_shift <= STATE_ACTIVE_BLOCK_MAX_X0_SHIFT_PT * 1.6
        )

    # 当前句子还没结束：允许稍宽松地完成该句。
    if _caption_text_requires_continuation(current_text):
        return bool(
            gap_ratio <= STATE_ACTIVE_BLOCK_MAX_GAP_RATIO
            and overlap >= STATE_ACTIVE_BLOCK_MIN_OVERLAP
            and x0_shift <= STATE_ACTIVE_BLOCK_MAX_X0_SHIFT_PT
            and font_similarity >= 0.65
        )

    # 当前 Caption 已形成完整句子，模型框外的同 block 行必须高度一致，
    # 否则视作新正文段落并停止。
    return bool(
        gap_ratio <= STATE_COMPLETE_SAME_BLOCK_MAX_GAP_RATIO
        and x0_shift <= STATE_COMPLETE_SAME_BLOCK_MAX_X0_SHIFT_PT
        and font_similarity >= STATE_COMPLETE_SAME_BLOCK_MIN_FONT_SIMILARITY
        and overlap >= max(0.20, STATE_ACTIVE_BLOCK_MIN_OVERLAP)
    )


def extract_caption_from_regex_anchor(
    page: fitz.Page,
    model_native_bbox: list[float],
    figure_native_bbox: Optional[list[float]] = None,
) -> Optional[dict[str, Any]]:
    """
    V17 Caption 恢复逻辑：
    1. DocLayout-YOLO 给出 Caption 候选框；
    2. Figure/Fig 正则锁定起始行；
    3. 模型框覆盖的文本优先保留；
    4. 框外只允许完成当前句子，或继续已经接纳的 Caption PDF block；
    5. Caption 已完整后，新 block 立即停止；同 block 的正文样式行也受额外边界保护。
    """
    raw_page_lines = get_page_line_records(page)
    pre_anchor = find_regex_caption_anchor(raw_page_lines, model_native_bbox)
    page_lines = merge_caption_row_fragments(
        raw_page_lines,
        model_native_bbox,
        page,
        figure_native_bbox=figure_native_bbox,
        anchor_hint=pre_anchor,
    )
    anchor = find_regex_caption_anchor(page_lines, model_native_bbox)
    if anchor is None:
        return None

    model_guard = _expanded_model_guard(model_native_bbox, page)
    column_guard = _caption_column_guard(
        model_native_bbox=model_native_bbox,
        page=page,
        figure_native_bbox=figure_native_bbox,
        anchor_hint=anchor,
    )
    selected: list[dict[str, Any]] = [anchor]
    selected_indices = {int(anchor["index"])}
    active_blocks = {int(anchor["block_no"])}
    adopted_blocks: list[int] = []
    current_text = str(anchor["text"]).strip()
    previous = anchor

    scoring_debug: list[dict[str, Any]] = [{
        "line_index": int(anchor["index"]),
        "text": anchor["text"],
        "bbox": anchor["bbox"],
        "score": 10.0,
        "selected": True,
        "reason": "regex_anchor",
        "features": {
            "font_size": anchor.get("font_size"),
            "font_family": anchor.get("font_family"),
            "width_ratio": anchor.get("width_ratio"),
            "block_no": anchor.get("block_no"),
            "inside_model_guard": _line_is_in_model_guard(anchor, model_guard),
        },
    }]

    remaining = _candidate_lines_after_anchor(
        page_lines,
        anchor,
        float(page.rect.height),
    )

    while len(selected) < LAYOUT_SCORE_MAX_LINES:
        available = [
            line for line in remaining
            if int(line["index"]) not in selected_indices
        ]
        candidate = _pick_next_reading_line(
            available,
            previous,
            anchor,
            float(page.rect.width),
        )
        if candidate is None:
            break

        candidate_text = str(candidate["text"]).strip()

        if not _line_within_caption_column(candidate, column_guard):
            scoring_debug.append({
                "line_index": int(candidate["index"]),
                "text": candidate_text,
                "bbox": candidate["bbox"],
                "score": -999.0,
                "selected": False,
                "reason": "outside_caption_column",
                "features": {
                    "caption_column_guard": column_guard,
                    "inside_ratio": round(_horizontal_inside_ratio(candidate["bbox"], column_guard), 4),
                },
            })
            break

        if _is_hard_caption_boundary(candidate_text):
            scoring_debug.append({
                "line_index": int(candidate["index"]),
                "text": candidate_text,
                "bbox": candidate["bbox"],
                "score": -999.0,
                "selected": False,
                "reason": "hard_boundary",
                "features": {},
            })
            break

        score, features = _score_caption_line(
            line=candidate,
            previous=previous,
            anchor=anchor,
            model_native_bbox=model_native_bbox,
            figure_native_bbox=figure_native_bbox,
            page_lines=page_lines,
            page_width=float(page.rect.width),
        )

        candidate_block = int(candidate["block_no"])
        in_model_guard = _line_is_in_model_guard(candidate, model_guard)
        same_active_block = candidate_block in active_blocks
        current_incomplete = _caption_text_requires_continuation(current_text)

        reason = ""
        accept = False

        if bool(features.get("two_column_transition", False)):
            reason = "two_column_transition"
        elif same_active_block:
            accept = _can_continue_inside_active_block(
                candidate=candidate,
                previous=previous,
                anchor=anchor,
                features=features,
                current_text=current_text,
                in_model_guard=in_model_guard,
            )
            reason = "active_block" if accept else "active_block_rejected"
        else:
            # Caption 已完整时，新的 PDF block 直接视作正文边界。
            if not current_incomplete:
                reason = "complete_caption_new_block"
            elif len(active_blocks) >= STATE_MAX_ACTIVE_BLOCKS:
                reason = "max_active_blocks"
            elif _can_adopt_caption_block(
                candidate=candidate,
                previous=previous,
                anchor=anchor,
                features=features,
                current_text=current_text,
            ):
                active_blocks.add(candidate_block)
                adopted_blocks.append(candidate_block)
                accept = True
                reason = "adopted_continuation_block"
            else:
                reason = "new_block_rejected"

        min_score = (
            STATE_INCOMPLETE_MIN_LINE_SCORE
            if current_incomplete
            else STATE_MIN_LINE_SCORE
        )
        if accept and score < min_score and not in_model_guard:
            accept = False
            reason = "score_below_state_threshold"

        debug_features = dict(features)
        debug_features.update({
            "candidate_block_no": candidate_block,
            "active_blocks": sorted(active_blocks),
            "inside_model_guard": bool(in_model_guard),
            "current_text_incomplete_before_line": bool(current_incomplete),
        })

        scoring_debug.append({
            "line_index": int(candidate["index"]),
            "text": candidate_text,
            "bbox": candidate["bbox"],
            "score": round(float(score), 4),
            "selected": bool(accept),
            "reason": reason,
            "features": debug_features,
        })

        if not accept:
            break

        selected.append(candidate)
        selected_indices.add(int(candidate["index"]))
        current_text = join_caption_lines([current_text, candidate_text])
        previous = candidate

    raw_line_texts = [str(line["text"]) for line in selected]
    line_texts = [normalize_caption_whitespace(item) for item in raw_line_texts]
    caption_text_raw = JOIN_LINES_WITH.join(raw_line_texts).strip()
    caption_text = join_caption_lines(line_texts)
    final_bbox = native_union_boxes([line["bbox"] for line in selected])
    word_count = sum(
        int(line.get("word_count", len(line.get("words", []))))
        for line in selected
    )

    if not looks_like_figure_caption(caption_text):
        return None
    if looks_like_table_caption(caption_text) or looks_like_scheme_caption(caption_text):
        return None

    return {
        "caption_text": caption_text,
        "caption_text_raw": caption_text_raw,
        "caption_lines": line_texts,
        "caption_lines_raw": raw_line_texts,
        "native_bbox": final_bbox,
        "word_count": word_count,
        "anchor_index": int(anchor["index"]),
        "anchor_block_no": int(anchor["block_no"]),
        "anchor_line_no": int(anchor["line_no"]),
        "selected_line_indices": sorted(selected_indices),
        "layout_score_gain": round(
            float(sum(row.get("score", 0.0) for row in scoring_debug if row.get("selected"))),
            4,
        ),
        "active_caption_blocks": sorted(active_blocks),
        "adopted_caption_blocks": sorted(set(adopted_blocks)),
        "model_guard_bbox": model_guard,
        "caption_column_guard": column_guard,
        "line_scoring": scoring_debug if SAVE_LINE_SCORING_DEBUG else [],
        "text_source": "doclayout_candidate_plus_block_state_machine_v17_body_guard",
    }


def _normalize_caption_identity(text: str) -> str:
    return re.sub(r'\s+', ' ', str(text or '')).strip().lower()


def merge_final_caption_results(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将多个模型候选框恢复出的同一条 Caption 合并成一个结果。"""
    ordered = sorted(
        items,
        key=lambda item: (
            int(item["page"]),
            float(item["native_bbox"][1]),
            float(item["native_bbox"][0]),
            -float(item.get("confidence", 0.0)),
        ),
    )
    merged: list[dict[str, Any]] = []

    for item in ordered:
        found = None
        for old in merged:
            if int(old["page"]) != int(item["page"]):
                continue
            same_anchor = (
                old.get("anchor_block_no") == item.get("anchor_block_no")
                and old.get("anchor_line_no") == item.get("anchor_line_no")
            )
            same_id = (
                old.get("figure_id")
                and item.get("figure_id")
                and str(old["figure_id"]).lower() == str(item["figure_id"]).lower()
            )
            close_y = abs(float(old["native_bbox"][1]) - float(item["native_bbox"][1])) <= FINAL_DUPLICATE_MAX_Y_DISTANCE_PT
            overlapping = iou(old["native_bbox"], item["native_bbox"]) >= FINAL_DUPLICATE_CAPTION_IOU
            same_text = _normalize_caption_identity(old.get("caption_text")) == _normalize_caption_identity(item.get("caption_text"))
            if same_anchor or same_text or (same_id and close_y) or overlapping:
                found = old
                break

        if found is None:
            merged.append(dict(item))
            continue

        found["confidence"] = max(float(found.get("confidence", 0.0)), float(item.get("confidence", 0.0)))
        source_ids = set(found.get("source_raw_indices", []))
        source_ids.update(item.get("source_raw_indices", []))
        found["source_raw_indices"] = sorted(int(value) for value in source_ids if value is not None)
        found["merged_fragment_count"] = max(
            int(found.get("merged_fragment_count", 1)),
            len(found["source_raw_indices"]),
        )
        found_model_boxes = found.setdefault("source_model_native_bboxes", [])
        for box in item.get("source_model_native_bboxes", []):
            if box not in found_model_boxes:
                found_model_boxes.append(box)

        # 文字恢复结果优先选择更长的一条，但最终框仍只取文字行范围，不吞正文。
        if len(str(item.get("caption_text", ""))) > len(str(found.get("caption_text", ""))):
            for key in (
                "caption_text", "caption_lines", "native_bbox", "native_center_coordinate",
                "native_word_count", "anchor_index", "anchor_block_no", "anchor_line_no",
                "selected_line_indices", "layout_score_gain", "line_scoring",
                "text_source", "figure_id", "page_position_ratio",
            ):
                if key in item:
                    found[key] = item[key]

    merged.sort(key=lambda item: (int(item["page"]), float(item["native_bbox"][1]), float(item["native_bbox"][0])))
    for page_number in sorted({int(item["page"]) for item in merged}):
        page_items = [item for item in merged if int(item["page"]) == page_number]
        for index, item in enumerate(page_items, start=1):
            item["caption_index_on_page"] = index
    return merged


def figure_has_local_caption(figure: dict[str, Any], captions: list[dict[str, Any]], page_number: int) -> bool:
    for item in captions:
        if int(item.get("page", -1)) != int(page_number):
            continue
        parent = item.get("nearest_visual_parent") or {}
        parent_box = parent.get("parent_native_bbox")
        if parent_box and iou(parent_box, figure.get("native_bbox", [])) >= 0.55:
            return True
        if horizontal_overlap_ratio(item.get("native_bbox", []), figure.get("native_bbox", [])) >= 0.35:
            if vertical_gap(item.get("native_bbox", []), figure.get("native_bbox", [])) <= 120:
                return True
    return False


def build_fallback_caption_from_figure(
    page: fitz.Page,
    page_number: int,
    figure_detection: dict[str, Any],
    existing_caption_results: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    if not ENABLE_FIGURE_GUIDED_TEXT_FALLBACK:
        return None

    figure_box = figure_detection["native_bbox"]
    search_bbox = [
        max(float(page.rect.x0), figure_box[0] - 30.0),
        max(float(page.rect.y0), figure_box[1] - FALLBACK_SEARCH_ABOVE_PT),
        min(float(page.rect.x1), figure_box[2] + 30.0),
        min(float(page.rect.y1), figure_box[3] + FALLBACK_SEARCH_BELOW_PT),
    ]

    extracted = extract_caption_from_regex_anchor(
        page=page,
        model_native_bbox=search_bbox,
        figure_native_bbox=figure_box,
    )
    if extracted is None:
        return None

    caption_bbox = extracted["native_bbox"]
    overlap_x = _horizontal_overlap_native(caption_bbox, figure_box)
    gap = vertical_gap(caption_bbox, figure_box)
    if overlap_x < FALLBACK_MIN_HORIZONTAL_OVERLAP or gap > max(FALLBACK_SEARCH_BELOW_PT, FALLBACK_SEARCH_ABOVE_PT):
        return None

    for item in existing_caption_results:
        if int(item.get("page", -1)) != int(page_number):
            continue
        if iou(item.get("native_bbox", []), caption_bbox) >= 0.25:
            return None
        if (
            item.get("anchor_block_no") == extracted.get("anchor_block_no")
            and item.get("anchor_line_no") == extracted.get("anchor_line_no")
        ):
            return None

    caption_text = normalize_caption_whitespace(extracted["caption_text"])
    figure_id = extract_figure_id(caption_text)
    return {
        "page": page_number,
        "caption_index_on_page": -1,
        "figure_id": figure_id,
        "class_id": -1,
        "class_name": "figure_guided_regex_fallback",
        "confidence": 0.0,
        "mean_confidence": None,
        "merged_fragment_count": 1,
        "source_raw_indices": [],
        "source_model_native_bboxes": [search_bbox],
        "caption_text": caption_text,
        "caption_lines": extracted["caption_lines"],
        "text_source": "figure_guided_regex_fallback",
        "native_word_count": extracted["word_count"],
        "pixel_bbox": figure_detection.get("pixel_bbox", []),
        "native_bbox": caption_bbox,
        "native_center_coordinate": [
            round((caption_bbox[0] + caption_bbox[2]) / 2.0, 2),
            round((caption_bbox[1] + caption_bbox[3]) / 2.0, 2),
        ],
        "page_size": [round(float(page.rect.width), 2), round(float(page.rect.height), 2)],
        "page_position_ratio": {
            "top": round(caption_bbox[1] / max(1.0, float(page.rect.height)), 6),
            "bottom": round(caption_bbox[3] / max(1.0, float(page.rect.height)), 6),
        },
        "nearest_visual_parent": {
            "parent_type": "figure",
            "parent_score": 1.0,
            "parent_class_id": figure_detection["class_id"],
            "parent_class_name": figure_detection["class_name"],
            "parent_confidence": figure_detection["confidence"],
            "parent_pixel_bbox": figure_detection["pixel_bbox"],
            "parent_native_bbox": figure_detection["native_bbox"],
            "parent_page": page_number,
        },
        "anchor_index": extracted["anchor_index"],
        "anchor_block_no": extracted["anchor_block_no"],
        "anchor_line_no": extracted["anchor_line_no"],
        "selected_line_indices": extracted.get("selected_line_indices", []),
        "layout_score_gain": extracted.get("layout_score_gain"),
        "line_scoring": extracted.get("line_scoring", []),
        "possible_previous_page_figure": False,
        "previous_page_figure_candidates": [],
        "figure_candidate_pages": [page_number],
    }


def _scheme_caption_line_records(page: fitz.Page) -> list[dict[str, Any]]:
    """提取本页以 Scheme/Schemes 开头的原生 PDF 文本行。"""
    records: list[dict[str, Any]] = []
    for line in get_page_line_records(page):
        text_value = normalize_caption_whitespace(line.get("text", ""))
        if not looks_like_scheme_caption(text_value):
            continue
        item = dict(line)
        item["text"] = text_value
        records.append(item)
    return records


def _scheme_visual_association_score(
    scheme_caption_bbox: list[float],
    figure_bbox: list[float],
    page_width: float,
    page_height: float,
) -> Optional[dict[str, Any]]:
    """计算 Scheme Caption 与同页视觉框的关联分数。"""
    cap = list(scheme_caption_bbox)
    fig = list(figure_bbox)
    gap = vertical_gap(cap, fig)
    if gap > page_height * SCHEME_FIGURE_MAX_GAP_RATIO:
        return None

    overlap_x = horizontal_overlap_ratio(cap, fig)
    center_similarity = max(
        0.0,
        1.0 - abs(box_center(cap)[0] - box_center(fig)[0]) / max(1.0, page_width * 0.52),
    )
    gap_score = math.exp(-gap / max(1.0, page_height * 0.075))

    if fig[1] >= cap[3]:
        relative_position = "scheme_below_caption"
        direction_score = 1.0
        direction_bonus = SCHEME_FIGURE_BELOW_CAPTION_BONUS
    elif cap[1] >= fig[3]:
        relative_position = "scheme_above_caption"
        direction_score = 0.58
        direction_bonus = 0.0
    else:
        relative_position = "vertical_overlap"
        direction_score = 0.18
        direction_bonus = 0.0

    score = (
        0.42 * gap_score
        + 0.30 * overlap_x
        + 0.18 * center_similarity
        + 0.10 * direction_score
        + direction_bonus
    )
    if overlap_x < 0.08 and center_similarity < 0.55:
        score -= 0.16

    return {
        "score": max(0.0, min(1.0, score)),
        "vertical_gap": round(gap, 3),
        "horizontal_overlap": round(overlap_x, 6),
        "center_x_similarity": round(center_similarity, 6),
        "gap_score": round(gap_score, 6),
        "relative_position": relative_position,
    }


def mark_and_filter_scheme_figures(
    page: fitz.Page,
    figure_detections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    使用 Scheme Caption 将对应视觉框标记为 Scheme，并从普通 Figure 中剔除。

    返回：普通 Figure、被排除的 Scheme Figure、Scheme Caption 调试记录。
    """
    scheme_lines = _scheme_caption_line_records(page)
    if not EXCLUDE_SCHEME_FIGURES or not scheme_lines or not figure_detections:
        return list(figure_detections), [], scheme_lines

    available = list(range(len(figure_detections)))
    excluded_indices: set[int] = set()
    associations: list[dict[str, Any]] = []
    page_width = float(page.rect.width)
    page_height = float(page.rect.height)

    # 按页面阅读顺序逐条 Scheme Caption 分配一个最佳视觉区域。
    for scheme_line in sorted(scheme_lines, key=lambda item: (item["bbox"][1], item["bbox"][0])):
        best_index: Optional[int] = None
        best_features: Optional[dict[str, Any]] = None
        for index in available:
            if index in excluded_indices:
                continue
            figure = figure_detections[index]
            features = _scheme_visual_association_score(
                scheme_caption_bbox=scheme_line["bbox"],
                figure_bbox=figure["native_bbox"],
                page_width=page_width,
                page_height=page_height,
            )
            if features is None:
                continue
            if best_features is None or float(features["score"]) > float(best_features["score"]):
                best_index = index
                best_features = features

        if best_index is None or best_features is None:
            continue
        if float(best_features["score"]) < SCHEME_FIGURE_MIN_ASSOCIATION_SCORE:
            continue

        excluded_indices.add(best_index)
        figure = figure_detections[best_index]
        figure["is_scheme_figure"] = True
        figure["scheme_caption_text"] = scheme_line["text"]
        figure["scheme_caption_bbox"] = list(scheme_line["bbox"])
        figure["scheme_association_score"] = round(float(best_features["score"]), 6)
        figure["scheme_association_features"] = best_features
        associations.append({
            "scheme_caption_text": scheme_line["text"],
            "scheme_caption_bbox": list(scheme_line["bbox"]),
            "figure_native_bbox": list(figure["native_bbox"]),
            "figure_pixel_bbox": list(figure["pixel_bbox"]),
            "association_score": round(float(best_features["score"]), 6),
            "association_features": best_features,
        })

    normal_figures = [
        item for index, item in enumerate(figure_detections)
        if index not in excluded_indices
    ]
    scheme_figures = [
        item for index, item in enumerate(figure_detections)
        if index in excluded_indices
    ]
    return normal_figures, scheme_figures, associations


def previous_page_figure_candidates(
    page_number: int,
    caption_native_bbox: list[float],
    page_size: list[float],
    page_records: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    if not ENABLE_PREVIOUS_PAGE_FIGURE_HINT or page_number <= 1:
        return []

    current_height = max(1.0, float(page_size[1]))
    if caption_native_bbox[1] / current_height > CAPTION_TOP_RATIO_FOR_PREVIOUS_PAGE:
        return []

    previous = page_records.get(page_number - 1)
    if not previous:
        return []

    previous_width, previous_height = previous["native_page_size"]
    previous_area = max(1.0, previous_width * previous_height)
    candidates: list[dict[str, Any]] = []

    for figure in previous["figure_detections"]:
        native_box = figure["native_bbox"]
        area_ratio = box_area(native_box) / previous_area
        bottom_ratio = native_box[3] / max(1.0, previous_height)
        if (
            area_ratio < PREVIOUS_PAGE_FIGURE_MIN_AREA_RATIO
            and bottom_ratio < PREVIOUS_PAGE_FIGURE_MIN_BOTTOM_RATIO
        ):
            continue

        score = 0.68 * min(1.0, area_ratio / 0.20) + 0.32 * bottom_ratio
        candidates.append({
            "page": page_number - 1,
            "class_id": figure["class_id"],
            "class_name": figure["class_name"],
            "confidence": figure["confidence"],
            "native_bbox": native_box,
            "page_area_ratio": round(area_ratio, 6),
            "bottom_ratio": round(bottom_ratio, 6),
            "candidate_score": round(score, 6),
        })

    candidates.sort(key=lambda item: item["candidate_score"], reverse=True)
    return candidates[:MAX_PREVIOUS_PAGE_FIGURE_CANDIDATES]


def _containment_ratio(a: list[float], b: list[float]) -> float:
    """返回较小框被较大框覆盖的比例。"""
    inter = intersection_area(a, b)
    denominator = max(1.0, min(box_area(a), box_area(b)))
    return inter / denominator


def _normalized_horizontal_overlap(
    first_box: list[float],
    first_page_size: list[float],
    second_box: list[float],
    second_page_size: list[float],
) -> float:
    first_width = max(1.0, float(first_page_size[0]))
    second_width = max(1.0, float(second_page_size[0]))
    a = [first_box[0] / first_width, first_box[2] / first_width]
    b = [second_box[0] / second_width, second_box[2] / second_width]
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    denominator = max(1e-6, min(a[1] - a[0], b[1] - b[0]))
    return overlap / denominator


def _normalized_center_x_similarity(
    first_box: list[float],
    first_page_size: list[float],
    second_box: list[float],
    second_page_size: list[float],
) -> float:
    first_width = max(1.0, float(first_page_size[0]))
    second_width = max(1.0, float(second_page_size[0]))
    first_center = ((first_box[0] + first_box[2]) / 2.0) / first_width
    second_center = ((second_box[0] + second_box[2]) / 2.0) / second_width
    return max(0.0, 1.0 - abs(first_center - second_center) / 0.55)


def merge_overlapping_figure_results(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    合并同页中属于同一张 Figure 的重叠/包含框。

    只合并明显重叠或包含的框，不合并仅仅相邻的独立图片。
    """
    if not MERGE_OVERLAPPING_FIGURE_BOXES or len(items) < 2:
        result = [dict(item) for item in items]
    else:
        result: list[dict[str, Any]] = []
        for page_number in sorted({int(item["page"]) for item in items}):
            page_items = [dict(item) for item in items if int(item["page"]) == page_number]
            page_items.sort(
                key=lambda item: (
                    -box_area(item["native_bbox"]),
                    -float(item.get("confidence", 0.0)),
                )
            )
            groups: list[list[dict[str, Any]]] = []

            for item in page_items:
                target_group = None
                for group in groups:
                    group_box = native_union_boxes([value["native_bbox"] for value in group])
                    if (
                        iou(group_box, item["native_bbox"]) >= FIGURE_MERGE_IOU_THRESHOLD
                        or _containment_ratio(group_box, item["native_bbox"])
                        >= FIGURE_MERGE_CONTAINMENT_THRESHOLD
                    ):
                        target_group = group
                        break
                if target_group is None:
                    groups.append([item])
                else:
                    target_group.append(item)

            for group in groups:
                best = max(group, key=lambda item: float(item.get("confidence", 0.0)))
                merged = dict(best)
                merged["native_bbox"] = native_union_boxes(
                    [list(item["native_bbox"]) for item in group]
                )
                merged["pixel_bbox"] = union_boxes(
                    [list(item["pixel_bbox"]) for item in group]
                )
                merged["confidence"] = max(
                    float(item.get("confidence", 0.0)) for item in group
                )
                merged["merged_figure_fragment_count"] = len(group)
                merged["source_figure_indices"] = sorted(
                    int(item.get("figure_index_on_page", 0)) for item in group
                )
                native_box = merged["native_bbox"]
                merged["native_center_coordinate"] = [
                    round((native_box[0] + native_box[2]) / 2.0, 2),
                    round((native_box[1] + native_box[3]) / 2.0, 2),
                ]
                result.append(merged)

    result.sort(
        key=lambda item: (
            int(item["page"]),
            float(item["native_bbox"][1]),
            float(item["native_bbox"][0]),
        )
    )
    for page_number in sorted({int(item["page"]) for item in result}):
        page_items = [item for item in result if int(item["page"]) == page_number]
        for index, item in enumerate(page_items, start=1):
            item["figure_index_on_page"] = index
            item["figure_uid"] = f"F_p{page_number:04d}_{index:03d}"
    return result


def _caption_parent_match_strength(
    caption: dict[str, Any],
    figure: dict[str, Any],
) -> float:
    parent = caption.get("nearest_visual_parent") or {}
    if parent.get("parent_type") != "figure":
        return 0.0
    if int(parent.get("parent_page", caption["page"])) != int(figure["page"]):
        return 0.0
    parent_box = parent.get("parent_native_bbox")
    if not parent_box:
        return 0.0
    parent_iou = iou(parent_box, figure["native_bbox"])
    containment = _containment_ratio(parent_box, figure["native_bbox"])
    if parent_iou >= MATCH_PARENT_IOU_THRESHOLD:
        return min(1.0, 0.55 + parent_iou)
    if containment >= MATCH_PARENT_CONTAINMENT_THRESHOLD:
        return min(1.0, 0.45 + containment * 0.55)
    return max(0.0, 0.35 * parent_iou + 0.25 * containment)


def _intervening_figure_penalty(
    caption: dict[str, Any],
    figure: dict[str, Any],
    figures_on_page: list[dict[str, Any]],
) -> tuple[float, int]:
    caption_box = caption["native_bbox"]
    figure_box = figure["native_bbox"]
    top = min(caption_box[1], figure_box[1])
    bottom = max(caption_box[3], figure_box[3])
    blockers = 0

    for other in figures_on_page:
        if other.get("figure_uid") == figure.get("figure_uid"):
            continue
        other_box = other["native_bbox"]
        other_center_y = (other_box[1] + other_box[3]) / 2.0
        if not (top < other_center_y < bottom):
            continue
        if horizontal_overlap_ratio(other_box, caption_box) >= 0.18:
            blockers += 1

    penalty = min(MATCH_MAX_BLOCKER_PENALTY, blockers * 0.12)
    return penalty, blockers


def _same_page_pair_features(
    caption: dict[str, Any],
    figure: dict[str, Any],
    figures_on_page: list[dict[str, Any]],
) -> dict[str, Any]:
    caption_box = caption["native_bbox"]
    figure_box = figure["native_bbox"]
    page_width = max(1.0, float(caption["page_size"][0]))
    page_height = max(1.0, float(caption["page_size"][1]))

    overlap_x = horizontal_overlap_ratio(caption_box, figure_box)
    center_x_similarity = max(
        0.0,
        1.0
        - abs(box_center(caption_box)[0] - box_center(figure_box)[0])
        / max(1.0, page_width * 0.55),
    )
    gap = vertical_gap(caption_box, figure_box)
    gap_score = math.exp(-gap / max(1.0, page_height * 0.085))

    if caption_box[1] >= figure_box[3]:
        relative_position = "caption_below"
        direction_score = 1.0
    elif figure_box[1] >= caption_box[3]:
        relative_position = "caption_above"
        direction_score = 0.82
    else:
        relative_position = "vertical_overlap"
        direction_score = 0.18

    parent_strength = _caption_parent_match_strength(caption, figure)
    blocker_penalty, blocker_count = _intervening_figure_penalty(
        caption=caption,
        figure=figure,
        figures_on_page=figures_on_page,
    )
    page_area = max(1.0, page_width * page_height)
    area_score = min(1.0, box_area(figure_box) / (page_area * 0.16))
    confidence_score = (
        float(caption.get("confidence", 0.0))
        + float(figure.get("confidence", 0.0))
    ) / 2.0

    raw_score = (
        0.24 * overlap_x
        + 0.28 * gap_score
        + 0.12 * center_x_similarity
        + 0.22 * parent_strength
        + 0.07 * direction_score
        + 0.04 * confidence_score
        + 0.03 * area_score
        - blocker_penalty
    )

    if gap / page_height > 0.23 and parent_strength < 0.45:
        raw_score -= 0.14
    if overlap_x < 0.08 and parent_strength < 0.55:
        raw_score -= 0.12

    return {
        "match_type": "same_page",
        "raw_score": max(0.0, min(1.0, raw_score)),
        "horizontal_overlap": round(overlap_x, 6),
        "center_x_similarity": round(center_x_similarity, 6),
        "vertical_gap": round(gap, 3),
        "vertical_gap_ratio": round(gap / page_height, 6),
        "gap_score": round(gap_score, 6),
        "relative_position": relative_position,
        "direction_score": round(direction_score, 6),
        "parent_match_strength": round(parent_strength, 6),
        "blocker_count": blocker_count,
        "blocker_penalty": round(blocker_penalty, 6),
        "figure_area_score": round(area_score, 6),
        "confidence_score": round(confidence_score, 6),
    }


def _cross_page_pair_features(
    caption: dict[str, Any],
    figure: dict[str, Any],
) -> Optional[dict[str, Any]]:
    if int(caption["page"]) != int(figure["page"]) + 1:
        return None

    caption_height = max(1.0, float(caption["page_size"][1]))
    figure_height = max(1.0, float(figure["page_size"][1]))
    caption_top_ratio = float(caption["native_bbox"][1]) / caption_height
    figure_bottom_ratio = float(figure["native_bbox"][3]) / figure_height
    figure_area_ratio = box_area(figure["native_bbox"]) / max(
        1.0,
        float(figure["page_size"][0]) * figure_height,
    )

    if caption_top_ratio > MATCH_CROSS_PAGE_CAPTION_TOP_RATIO:
        return None
    if (
        figure_bottom_ratio < MATCH_CROSS_PAGE_FIGURE_MIN_BOTTOM_RATIO
        and figure_area_ratio < MATCH_CROSS_PAGE_FIGURE_MIN_AREA_RATIO
    ):
        return None

    overlap_x = _normalized_horizontal_overlap(
        caption["native_bbox"],
        caption["page_size"],
        figure["native_bbox"],
        figure["page_size"],
    )
    center_x_similarity = _normalized_center_x_similarity(
        caption["native_bbox"],
        caption["page_size"],
        figure["native_bbox"],
        figure["page_size"],
    )
    caption_top_score = max(
        0.0,
        1.0 - caption_top_ratio / MATCH_CROSS_PAGE_CAPTION_TOP_RATIO,
    )
    figure_bottom_score = max(
        0.0,
        min(1.0, (figure_bottom_ratio - 0.25) / 0.75),
    )
    area_score = min(1.0, figure_area_ratio / 0.16)
    confidence_score = (
        float(caption.get("confidence", 0.0))
        + float(figure.get("confidence", 0.0))
    ) / 2.0

    boundary_strength = math.sqrt(max(0.0, caption_top_score * figure_bottom_score))
    strong_boundary = (
        caption_top_ratio <= MATCH_STRONG_CROSS_PAGE_CAPTION_TOP_RATIO
        and figure_bottom_ratio >= MATCH_STRONG_CROSS_PAGE_FIGURE_BOTTOM_RATIO
    )

    raw_score = (
        0.31 * overlap_x
        + 0.22 * caption_top_score
        + 0.18 * figure_bottom_score
        + 0.10 * area_score
        + 0.08 * center_x_similarity
        + 0.06 * confidence_score
        + 0.05 * boundary_strength
    )
    if strong_boundary:
        raw_score += MATCH_CROSS_PAGE_BOUNDARY_BONUS
    if overlap_x < 0.08:
        raw_score -= 0.15

    return {
        "match_type": "previous_page",
        "raw_score": max(0.0, min(1.0, raw_score)),
        "horizontal_overlap": round(overlap_x, 6),
        "center_x_similarity": round(center_x_similarity, 6),
        "caption_top_ratio": round(caption_top_ratio, 6),
        "caption_top_score": round(caption_top_score, 6),
        "figure_bottom_ratio": round(figure_bottom_ratio, 6),
        "figure_bottom_score": round(figure_bottom_score, 6),
        "figure_area_ratio": round(figure_area_ratio, 6),
        "figure_area_score": round(area_score, 6),
        "confidence_score": round(confidence_score, 6),
        "boundary_strength": round(boundary_strength, 6),
        "strong_page_boundary": bool(strong_boundary),
    }


def _is_protected_same_page_candidate(
    candidate: dict[str, Any],
) -> bool:
    """
    Return True when a same-page Figure-Caption pair has strong local evidence.

    This specifically protects layouts in which the Caption is above its Figure,
    which is common in Supporting Information. Without this guard, a top-of-page
    Caption could be stolen by a large Figure on the preceding page simply
    because the old cross-page boundary heuristic was strong.
    """

    features = candidate.get(
        "features",
        {},
    )

    if features.get(
        "match_type"
    ) != "same_page":
        return False

    score = float(
        candidate.get(
            "score",
            features.get(
                "raw_score",
                0.0,
            ),
        )
        or 0.0
    )

    gap_ratio = float(
        features.get(
            "vertical_gap_ratio",
            1.0,
        )
        or 1.0
    )

    overlap_x = float(
        features.get(
            "horizontal_overlap",
            0.0,
        )
        or 0.0
    )

    parent_strength = float(
        features.get(
            "parent_match_strength",
            0.0,
        )
        or 0.0
    )

    relative_position = str(
        features.get(
            "relative_position",
            "",
        )
        or ""
    )

    if relative_position not in {
        "caption_above",
        "caption_below",
    }:
        return False

    if score < MATCH_LOCAL_SAME_PAGE_PROTECT_MIN_SCORE:
        return False

    if gap_ratio > MATCH_LOCAL_SAME_PAGE_PROTECT_MAX_GAP_RATIO:
        return False

    if (
        overlap_x
        < MATCH_LOCAL_SAME_PAGE_PROTECT_MIN_X_OVERLAP
        and parent_strength
        < MATCH_LOCAL_SAME_PAGE_PROTECT_MIN_PARENT_STRENGTH
    ):
        return False

    return True


def _normalize_figure_identity(value: Any) -> Optional[str]:
    """Normalize Figure/Fig identifiers for safe caption-completion checks."""
    raw = normalize_caption_whitespace(str(value or ""))
    if not raw:
        return None
    match = FIGURE_ID_PATTERN.search(raw)
    if not match:
        return None
    token = normalize_caption_whitespace(match.group(0)).lower()
    token = re.sub(r"^figs?\.?\s*", "figure ", token)
    token = re.sub(r"^figures?\s*", "figure ", token)
    token = re.sub(r"\s+", " ", token).strip()
    return token


def _completion_search_bbox(
    page: fitz.Page,
    caption_bbox: list[float],
    figure_bbox: Optional[list[float]],
) -> list[float]:
    """Expand the existing caption bbox only enough to finish an incomplete caption."""
    x0, y0, x1, y1 = [float(v) for v in caption_bbox]
    left = x0 - 18.0
    right = x1 + 18.0
    if figure_bbox:
        left = min(left, float(figure_bbox[0]) - 12.0)
        right = max(right, float(figure_bbox[2]) + 12.0)
    return [
        max(float(page.rect.x0), left),
        max(float(page.rect.y0), y0 - 8.0),
        min(float(page.rect.x1), right),
        min(float(page.rect.y1), y1 + 120.0),
    ]


def _safe_completion_candidate(
    current_text: str,
    candidate_text: str,
    current_figure_id: Optional[str],
) -> bool:
    """Accept only genuine completion of an already-incomplete caption."""
    current = normalize_caption_whitespace(current_text)
    candidate = normalize_caption_whitespace(candidate_text)
    if not candidate or candidate == current:
        return False
    if not _caption_text_requires_continuation(current):
        return False

    current_id = _normalize_figure_identity(current_figure_id or current)
    candidate_id = _normalize_figure_identity(candidate)
    if current_id and candidate_id and current_id != candidate_id:
        return False

    # The recovered text must preserve the beginning of the already accepted caption.
    current_key = re.sub(r"\s+", " ", current).casefold()
    candidate_key = re.sub(r"\s+", " ", candidate).casefold()
    prefix_len = min(len(current_key), 80)
    if prefix_len >= 20 and current_key[:prefix_len] not in candidate_key[: max(prefix_len + 40, 140)]:
        return False

    # Prevent catastrophic growth: completion may extend a caption, not turn it into a page paragraph.
    max_allowed = max(len(current) + 900, int(len(current) * 3.0))
    if len(candidate) > max_allowed:
        return False

    return True


def _complete_incomplete_pair_captions(
    pdf_path: Path,
    pair_results: list[dict[str, Any]],
    caption_results: list[dict[str, Any]],
) -> None:
    """
    V17 safe fallback.

    The main DocLayout-guided caption state machine is authoritative.  This
    fallback runs ONLY when that result is syntactically incomplete.  It does
    not use a second block-concatenation parser and therefore cannot overwrite a
    complete caption merely because another extraction is longer.
    """
    if not pair_results:
        return

    caption_by_uid = {
        str(item.get("caption_uid")): item
        for item in caption_results
        if item.get("caption_uid")
    }

    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return

    try:
        for pair in pair_results:
            current_text = normalize_caption_whitespace(pair.get("caption_text", ""))
            if not current_text or not _caption_text_requires_continuation(current_text):
                continue

            caption_page = int(pair.get("caption_page", 0) or 0)
            if not 1 <= caption_page <= doc.page_count:
                continue
            page = doc[caption_page - 1]

            caption_bbox = pair.get("caption_native_bbox")
            if not isinstance(caption_bbox, (list, tuple)) or len(caption_bbox) != 4:
                continue

            figure_bbox = None
            if int(pair.get("figure_page", -1)) == caption_page:
                raw_figure_bbox = pair.get("figure_native_bbox")
                if isinstance(raw_figure_bbox, (list, tuple)) and len(raw_figure_bbox) == 4:
                    figure_bbox = [float(v) for v in raw_figure_bbox]

            search_bbox = _completion_search_bbox(
                page=page,
                caption_bbox=[float(v) for v in caption_bbox],
                figure_bbox=figure_bbox,
            )
            extracted = extract_caption_from_regex_anchor(
                page=page,
                model_native_bbox=search_bbox,
                figure_native_bbox=figure_bbox,
            )
            if extracted is None:
                continue

            candidate_text = normalize_caption_whitespace(extracted.get("caption_text", ""))
            if not _safe_completion_candidate(
                current_text=current_text,
                candidate_text=candidate_text,
                current_figure_id=pair.get("figure_id"),
            ):
                continue

            complete_bbox = [float(v) for v in extracted["native_bbox"]]
            pair["caption_text_before_completion"] = current_text
            pair["caption_text"] = candidate_text
            pair["caption_native_bbox_before_completion"] = list(pair.get("caption_native_bbox", []))
            pair["caption_native_bbox"] = complete_bbox
            pair["caption_completion_method"] = "v17_incomplete_only_visual_guided_recovery"

            caption_item = caption_by_uid.get(str(pair.get("caption_uid")))
            if caption_item is not None:
                caption_item["caption_text_before_completion"] = normalize_caption_whitespace(
                    caption_item.get("caption_text", "")
                )
                caption_item["caption_text"] = candidate_text
                caption_item["caption_lines"] = extracted.get("caption_lines", [candidate_text])
                caption_item["native_bbox_before_completion"] = list(caption_item.get("native_bbox", []))
                caption_item["native_bbox"] = complete_bbox
                caption_item["native_center_coordinate"] = [
                    round((complete_bbox[0] + complete_bbox[2]) / 2.0, 2),
                    round((complete_bbox[1] + complete_bbox[3]) / 2.0, 2),
                ]
                caption_item["text_source"] = "v17_incomplete_only_visual_guided_recovery"
    finally:
        doc.close()


def _page_figure_caption_counts(
    figure_results: list[dict[str, Any]],
    caption_results: list[dict[str, Any]],
) -> dict[int, dict[str, int]]:
    """
    Count Figure and Caption candidates per page after detection/refinement.

    The counts are used only to decide whether cross-page matching is even
    eligible. They do not themselves perform matching.
    """
    counts: dict[int, dict[str, int]] = defaultdict(
        lambda: {
            "figures": 0,
            "captions": 0,
        }
    )

    for figure in figure_results:
        page = int(
            figure.get(
                "page",
                -1,
            )
        )
        if page >= 1:
            counts[page]["figures"] += 1

    for caption in caption_results:
        page = int(
            caption.get(
                "page",
                -1,
            )
        )
        if page >= 1:
            counts[page]["captions"] += 1

    return {
        page: {
            "figures": int(values["figures"]),
            "captions": int(values["captions"]),
        }
        for page, values in counts.items()
    }


def _cross_page_count_gate(
    *,
    caption_page: int,
    figure_page: int,
    page_counts: dict[int, dict[str, int]],
) -> tuple[bool, dict[str, Any]]:
    """
    Decide whether Figure(page N) -> Caption(page N+1) is structurally eligible.

    Required V13 pattern:
        previous page N:
            figures > captions
        current page N+1:
            captions > figures

    This deliberately prevents cross-page stealing when both pages are already
    balanced locally.

    A Figure-only page is NOT sufficient by itself; the next page must also have
    a Caption surplus.
    """

    if int(caption_page) != int(figure_page) + 1:
        return False, {
            "allowed": False,
            "reason": "not_adjacent_pages",
        }

    previous = page_counts.get(
        int(figure_page),
        {
            "figures": 0,
            "captions": 0,
        },
    )
    current = page_counts.get(
        int(caption_page),
        {
            "figures": 0,
            "captions": 0,
        },
    )

    previous_figure_surplus = (
        int(previous["figures"])
        > int(previous["captions"])
    )

    current_caption_surplus = (
        int(current["captions"])
        > int(current["figures"])
    )

    allowed = (
        previous_figure_surplus
        and current_caption_surplus
    )

    if allowed:
        reason = (
            "previous_page_figure_surplus_and_current_page_caption_surplus"
        )
    elif int(previous["figures"]) == int(previous["captions"]):
        reason = "previous_page_locally_balanced"
    elif int(current["figures"]) == int(current["captions"]):
        reason = "current_page_locally_balanced"
    elif not previous_figure_surplus:
        reason = "previous_page_has_no_figure_surplus"
    elif not current_caption_surplus:
        reason = "current_page_has_no_caption_surplus"
    else:
        reason = "page_count_gate_failed"

    return allowed, {
        "allowed": bool(allowed),
        "reason": reason,
        "previous_page": int(figure_page),
        "previous_page_figure_count": int(previous["figures"]),
        "previous_page_caption_count": int(previous["captions"]),
        "previous_page_figure_surplus": bool(previous_figure_surplus),
        "current_page": int(caption_page),
        "current_page_figure_count": int(current["figures"]),
        "current_page_caption_count": int(current["captions"]),
        "current_page_caption_surplus": bool(current_caption_surplus),
    }


def _hungarian_maximize_square(
    score_matrix: list[list[float]],
) -> list[int]:
    """
    Exact maximum-weight assignment for a square score matrix.

    Returns:
        assignment[row] = column

    Pure-Python Hungarian algorithm; no SciPy dependency is required.
    """

    n = len(score_matrix)

    if n == 0:
        return []

    if any(len(row) != n for row in score_matrix):
        raise ValueError(
            "Hungarian input must be a square matrix."
        )

    max_score = max(
        max(row)
        for row in score_matrix
    )

    cost = [
        [
            float(max_score)
            - float(value)
            for value in row
        ]
        for row in score_matrix
    ]

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0

            for j in range(1, n + 1):
                if used[j]:
                    continue

                current = (
                    cost[i0 - 1][j - 1]
                    - u[i0]
                    - v[j]
                )

                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0

                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1

            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

            if j0 == 0:
                break

    assignment = [-1] * n

    for j in range(1, n + 1):
        row = p[j] - 1
        if row >= 0:
            assignment[row] = j - 1

    return assignment


def _balanced_page_numbers(
    page_counts: dict[int, dict[str, int]],
) -> set[int]:
    """
    Return pages with n(Figure) == n(Caption) > 0.
    """

    balanced: set[int] = set()

    for page, counts in page_counts.items():
        figure_count = int(
            counts.get("figures", 0)
        )
        caption_count = int(
            counts.get("captions", 0)
        )

        if (
            figure_count > 0
            and figure_count == caption_count
        ):
            balanced.add(int(page))

    return balanced


def _solve_balanced_page_global_assignments(
    *,
    candidates: list[dict[str, Any]],
    figure_results: list[dict[str, Any]],
    caption_results: list[dict[str, Any]],
    balanced_pages: set[int],
) -> dict[str, Any]:
    """
    Solve each balanced page as one complete same-page assignment problem.

    Objective:
        maximize the SUM of adjusted same-page pair scores.

    This fixes both:
      1) stacked Figures where Caption 1 is slightly closer to Figure 2;
      2) side-by-side/two-column Figures whose heights differ enough that simple
         top-to-bottom rank pairing becomes wrong.
    """

    figures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    captions_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for figure in figure_results:
        page = int(figure["page"])
        if page in balanced_pages:
            figures_by_page[page].append(figure)

    for caption in caption_results:
        page = int(caption["page"])
        if page in balanced_pages:
            captions_by_page[page].append(caption)

    candidate_lookup: dict[
        tuple[str, str],
        dict[str, Any],
    ] = {}

    for candidate in candidates:
        if candidate["features"].get("match_type") != "same_page":
            continue

        page = int(candidate["caption"]["page"])

        if page not in balanced_pages:
            continue

        key = (
            str(candidate["caption"]["caption_uid"]),
            str(candidate["figure"]["figure_uid"]),
        )
        candidate_lookup[key] = candidate

    selected_candidate_ids: set[int] = set()
    page_records: list[dict[str, Any]] = []

    for page in sorted(balanced_pages):
        figures = list(
            figures_by_page.get(page, [])
        )
        captions = list(
            captions_by_page.get(page, [])
        )

        n = len(figures)

        if n == 0 or len(captions) != n:
            continue

        # Deterministic but NOT semantic ordering; the Hungarian optimizer is
        # free to assign any Caption row to any Figure column.
        figures.sort(
            key=lambda item: str(item["figure_uid"])
        )
        captions.sort(
            key=lambda item: str(item["caption_uid"])
        )

        score_matrix: list[list[float]] = []

        for caption in captions:
            row: list[float] = []

            for figure in figures:
                candidate = candidate_lookup.get(
                    (
                        str(caption["caption_uid"]),
                        str(figure["figure_uid"]),
                    )
                )

                if candidate is None:
                    row.append(0.0)
                else:
                    row.append(
                        float(
                            candidate.get(
                                "adjusted_score",
                                candidate["score"],
                            )
                        )
                    )

            score_matrix.append(row)

        assignment = _hungarian_maximize_square(
            score_matrix
        )

        page_record = {
            "page": int(page),
            "figure_count": int(n),
            "caption_count": int(n),
            "selected_pairs": [],
            "objective_total_score": 0.0,
        }

        for caption_index, figure_index in enumerate(assignment):
            if figure_index < 0:
                continue

            caption = captions[caption_index]
            figure = figures[figure_index]

            candidate = candidate_lookup.get(
                (
                    str(caption["caption_uid"]),
                    str(figure["figure_uid"]),
                )
            )

            if candidate is None:
                continue

            raw_score = float(candidate["score"])
            adjusted_score = float(
                candidate.get(
                    "adjusted_score",
                    raw_score,
                )
            )

            passes_minimum = (
                raw_score
                >= MATCH_BALANCED_PAGE_MIN_SCORE
            )

            candidate["features"][
                "balanced_page_global_assignment"
            ] = {
                "page": int(page),
                "caption_index": int(caption_index),
                "figure_index": int(figure_index),
                "raw_score": round(raw_score, 6),
                "adjusted_score": round(adjusted_score, 6),
                "passes_minimum": bool(passes_minimum),
            }

            candidate["features"][
                "balanced_page_global_selected"
            ] = bool(passes_minimum)

            page_record["objective_total_score"] += adjusted_score

            page_record["selected_pairs"].append(
                {
                    "caption_uid": str(
                        caption["caption_uid"]
                    ),
                    "figure_uid": str(
                        figure["figure_uid"]
                    ),
                    "raw_score": round(raw_score, 6),
                    "adjusted_score": round(
                        adjusted_score,
                        6,
                    ),
                    "passes_minimum": bool(
                        passes_minimum
                    ),
                }
            )

            if passes_minimum:
                selected_candidate_ids.add(
                    id(candidate)
                )

        page_record["objective_total_score"] = round(
            float(
                page_record[
                    "objective_total_score"
                ]
            ),
            6,
        )

        page_records.append(page_record)

    return {
        "selected_candidate_ids": (
            selected_candidate_ids
        ),
        "pages": page_records,
    }


def _build_cross_page_surplus_reservations(
    *,
    figure_results: list[dict[str, Any]],
    caption_results: list[dict[str, Any]],
    page_counts: dict[int, dict[str, int]],
) -> dict[str, Any]:
    """
    Build deterministic cross-page reservations from page-count imbalance.

    For adjacent pages N and N+1:

        surplus_figures =
            max(0, Figure(N) - Caption(N))

        surplus_captions =
            max(0, Caption(N+1) - Figure(N+1))

        cross_quota =
            min(surplus_figures, surplus_captions)

    The cross-page objects are selected using document reading order:

        previous page:
            take the bottom-most `cross_quota` Figure(s)

        current page:
            take the top-most `cross_quota` Caption(s)

    After selection, both lists are ordered from top to bottom and paired by
    rank. This is important for cases in which several Figure/Caption objects
    continue across the same page boundary.

    The reservation is structural only. The designated pair must still pass
    `_cross_page_pair_features()` and MATCH_CROSS_PAGE_MIN_SCORE.
    """

    figures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    captions_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for figure in figure_results:
        figures_by_page[
            int(
                figure["page"]
            )
        ].append(
            figure
        )

    for caption in caption_results:
        captions_by_page[
            int(
                caption["page"]
            )
        ].append(
            caption
        )

    pages = sorted(
        set(page_counts)
        | set(figures_by_page)
        | set(captions_by_page)
    )

    pair_by_caption_uid: dict[str, dict[str, Any]] = {}
    pair_by_figure_uid: dict[str, dict[str, Any]] = {}
    boundaries: list[dict[str, Any]] = []

    for current_page in pages:
        previous_page = int(
            current_page
        ) - 1

        if previous_page < 1:
            continue

        previous_counts = page_counts.get(
            previous_page,
            {
                "figures": 0,
                "captions": 0,
            },
        )

        current_counts = page_counts.get(
            current_page,
            {
                "figures": 0,
                "captions": 0,
            },
        )

        figure_surplus = max(
            0,
            int(
                previous_counts[
                    "figures"
                ]
            )
            - int(
                previous_counts[
                    "captions"
                ]
            ),
        )

        caption_surplus = max(
            0,
            int(
                current_counts[
                    "captions"
                ]
            )
            - int(
                current_counts[
                    "figures"
                ]
            ),
        )

        quota = min(
            figure_surplus,
            caption_surplus,
        )

        boundary_record = {
            "previous_page": previous_page,
            "current_page": int(current_page),
            "previous_page_figure_count": int(
                previous_counts["figures"]
            ),
            "previous_page_caption_count": int(
                previous_counts["captions"]
            ),
            "current_page_figure_count": int(
                current_counts["figures"]
            ),
            "current_page_caption_count": int(
                current_counts["captions"]
            ),
            "figure_surplus": int(
                figure_surplus
            ),
            "caption_surplus": int(
                caption_surplus
            ),
            "cross_quota": int(
                quota
            ),
            "reserved_pairs": [],
        }

        if quota <= 0:
            boundaries.append(
                boundary_record
            )
            continue

        previous_figures = sorted(
            figures_by_page.get(
                previous_page,
                [],
            ),
            key=lambda item: (
                float(
                    item["native_bbox"][1]
                ),
                float(
                    item["native_bbox"][0]
                ),
            ),
        )

        current_captions = sorted(
            captions_by_page.get(
                current_page,
                [],
            ),
            key=lambda item: (
                float(
                    item["native_bbox"][1]
                ),
                float(
                    item["native_bbox"][0]
                ),
            ),
        )

        # Select the bottom-most surplus Figures.
        reserved_figures = previous_figures[
            -quota:
        ]

        # Keep their normal top-to-bottom order for rank pairing.
        reserved_figures = sorted(
            reserved_figures,
            key=lambda item: (
                float(
                    item["native_bbox"][1]
                ),
                float(
                    item["native_bbox"][0]
                ),
            ),
        )

        # Select the top-most surplus Captions.
        reserved_captions = current_captions[
            :quota
        ]

        for rank, (
            figure,
            caption,
        ) in enumerate(
            zip(
                reserved_figures,
                reserved_captions,
            ),
            start=1,
        ):
            figure_uid = str(
                figure[
                    "figure_uid"
                ]
            )

            caption_uid = str(
                caption[
                    "caption_uid"
                ]
            )

            reservation = {
                "reservation_rank": int(
                    rank
                ),
                "previous_page": int(
                    previous_page
                ),
                "current_page": int(
                    current_page
                ),
                "figure_uid": figure_uid,
                "caption_uid": caption_uid,
                "figure_bbox": list(
                    figure[
                        "native_bbox"
                    ]
                ),
                "caption_bbox": list(
                    caption[
                        "native_bbox"
                    ]
                ),
                "figure_surplus": int(
                    figure_surplus
                ),
                "caption_surplus": int(
                    caption_surplus
                ),
                "cross_quota": int(
                    quota
                ),
            }

            pair_by_caption_uid[
                caption_uid
            ] = reservation

            pair_by_figure_uid[
                figure_uid
            ] = reservation

            boundary_record[
                "reserved_pairs"
            ].append(
                reservation
            )

        boundaries.append(
            boundary_record
        )

    return {
        "pair_by_caption_uid": (
            pair_by_caption_uid
        ),
        "pair_by_figure_uid": (
            pair_by_figure_uid
        ),
        "boundaries": boundaries,
    }


def _candidate_is_reserved_cross_page_pair(
    candidate: dict[str, Any],
    reservations: dict[str, Any],
) -> bool:
    if candidate.get(
        "features",
        {},
    ).get(
        "match_type"
    ) != "previous_page":
        return False

    caption_uid = str(
        candidate[
            "caption"
        ][
            "caption_uid"
        ]
    )

    figure_uid = str(
        candidate[
            "figure"
        ][
            "figure_uid"
        ]
    )

    reservation = (
        reservations.get(
            "pair_by_caption_uid",
            {},
        ).get(
            caption_uid
        )
    )

    if not reservation:
        return False

    return str(
        reservation.get(
            "figure_uid"
        )
    ) == figure_uid


def match_figures_to_captions(
    caption_results: list[dict[str, Any]],
    figure_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """执行 Figure–Caption 全局一对一匹配，并把结果回写到两侧记录。"""
    for index, caption in enumerate(
        sorted(
            caption_results,
            key=lambda item: (
                int(item["page"]),
                float(item["native_bbox"][1]),
                float(item["native_bbox"][0]),
            ),
        ),
        start=1,
    ):
        caption.setdefault("caption_uid", f"C_{index:05d}")
        caption["match_status"] = "unmatched"
        caption["pair_id"] = None
        caption["matched_figure_uid"] = None
        caption["match_score"] = None
        caption["match_type"] = None
        caption["match_features"] = None

    for figure in figure_results:
        figure["match_status"] = "unmatched"
        figure["pair_id"] = None
        figure["matched_caption_uid"] = None
        figure["match_score"] = None
        figure["match_type"] = None

    if not ENABLE_FIGURE_CAPTION_MATCHING:
        return []

    figures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for figure in figure_results:
        figures_by_page[int(figure["page"])].append(figure)

    # V13: page-level Figure/Caption counts decide whether cross-page matching
    # is structurally possible before geometry scoring is even attempted.
    page_counts = _page_figure_caption_counts(
        figure_results=figure_results,
        caption_results=caption_results,
    )

    # V16: pages with equal Figure/Caption counts are solved as one constrained
    # same-page global assignment. Cross-page remains disabled on balanced pages
    # by the existing V13/V14 count gate.
    balanced_pages = (
        _balanced_page_numbers(
            page_counts
        )
        if MATCH_BALANCED_PAGE_GLOBAL_ASSIGNMENT
        else set()
    )

    # V14: identify the exact surplus Figure(s)/Caption(s) around each page
    # boundary before candidate generation.
    cross_page_reservations = (
        _build_cross_page_surplus_reservations(
            figure_results=figure_results,
            caption_results=caption_results,
            page_counts=page_counts,
        )
        if MATCH_CROSS_PAGE_USE_SURPLUS_RESERVATION
        else {
            "pair_by_caption_uid": {},
            "pair_by_figure_uid": {},
            "boundaries": [],
        }
    )

    candidates: list[dict[str, Any]] = []
    for caption in caption_results:
        caption_page = int(
            caption["page"]
        )

        is_balanced_page = (
            caption_page
            in balanced_pages
        )

        for figure in figures_by_page.get(
            caption_page,
            [],
        ):
            features = _same_page_pair_features(
                caption=caption,
                figure=figure,
                figures_on_page=figures_by_page[
                    caption_page
                ],
            )

            features[
                "balanced_page_global_candidate"
            ] = bool(
                is_balanced_page
            )

            # Balanced page:
            # every Figure x Caption combination must enter the score matrix.
            #
            # Unbalanced page:
            # preserve the original same-page candidate threshold.
            if (
                is_balanced_page
                or features[
                    "raw_score"
                ]
                >= MATCH_SAME_PAGE_MIN_SCORE
            ):
                candidates.append(
                    {
                        "caption": caption,
                        "figure": figure,
                        "features": features,
                        "score": float(
                            features[
                                "raw_score"
                            ]
                        ),
                    }
                )

        previous_page = caption_page - 1

        if previous_page >= 1:
            allow_cross_page, count_gate = _cross_page_count_gate(
                caption_page=caption_page,
                figure_page=previous_page,
                page_counts=page_counts,
            )

            if (
                not MATCH_CROSS_PAGE_REQUIRE_PAGE_COUNT_IMBALANCE
                or allow_cross_page
            ):
                caption_uid = str(
                    caption[
                        "caption_uid"
                    ]
                )

                reservation = (
                    cross_page_reservations.get(
                        "pair_by_caption_uid",
                        {},
                    ).get(
                        caption_uid
                    )
                )

                # V14:
                # in count-gated mode, do NOT let every top Caption compete with
                # every previous-page Figure. Only the surplus object reserved by
                # reading order is eligible.
                if (
                    MATCH_CROSS_PAGE_USE_SURPLUS_RESERVATION
                    and reservation is None
                ):
                    continue

                reserved_figure_uid = (
                    str(
                        reservation[
                            "figure_uid"
                        ]
                    )
                    if reservation
                    else None
                )

                for figure in figures_by_page.get(
                    previous_page,
                    [],
                ):
                    if (
                        reserved_figure_uid is not None
                        and str(
                            figure[
                                "figure_uid"
                            ]
                        )
                        != reserved_figure_uid
                    ):
                        continue

                    features = _cross_page_pair_features(
                        caption=caption,
                        figure=figure,
                    )

                    if features is None:
                        continue

                    features[
                        "page_count_gate"
                    ] = count_gate

                    if reservation:
                        features[
                            "surplus_reservation"
                        ] = dict(
                            reservation
                        )

                        features[
                            "is_reserved_cross_page_pair"
                        ] = True
                    else:
                        features[
                            "is_reserved_cross_page_pair"
                        ] = False

                    if (
                        features["raw_score"]
                        >= MATCH_CROSS_PAGE_MIN_SCORE
                    ):
                        candidates.append(
                            {
                                "caption": caption,
                                "figure": figure,
                                "features": features,
                                "score": float(
                                    features[
                                        "raw_score"
                                    ]
                                ),
                            }
                        )

    if not candidates:
        return []

    # Reserved objects are protected from misleading same-page preassignment
    # only if their designated cross-page candidate actually survived geometry
    # and the cross-page score threshold.
    viable_reserved_cross_by_caption: dict[str, dict[str, Any]] = {}
    viable_reserved_cross_by_figure: dict[str, dict[str, Any]] = {}

    for candidate in candidates:
        if not _candidate_is_reserved_cross_page_pair(
            candidate,
            cross_page_reservations,
        ):
            continue

        caption_uid = str(
            candidate[
                "caption"
            ][
                "caption_uid"
            ]
        )

        figure_uid = str(
            candidate[
                "figure"
            ][
                "figure_uid"
            ]
        )

        viable_reserved_cross_by_caption[
            caption_uid
        ] = candidate

        viable_reserved_cross_by_figure[
            figure_uid
        ] = candidate

        candidate[
            "features"
        ][
            "reserved_cross_page_viable"
        ] = True

    best_for_caption: dict[str, float] = {}
    best_for_figure: dict[str, float] = {}
    for candidate in candidates:
        caption_uid = candidate["caption"]["caption_uid"]
        figure_uid = candidate["figure"]["figure_uid"]
        best_for_caption[caption_uid] = max(
            best_for_caption.get(caption_uid, -1.0), candidate["score"]
        )
        best_for_figure[figure_uid] = max(
            best_for_figure.get(figure_uid, -1.0), candidate["score"]
        )

    # V12: first determine the best SAME-PAGE candidate for each Caption.
    #
    # Cross-page matching is now treated as a fallback. A strong local same-page
    # pair (especially Caption immediately above its Figure) is protected from
    # being stolen by the previous-page boundary heuristic.
    best_same_page_for_caption: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if candidate["features"]["match_type"] != "same_page":
            continue
        caption_uid = candidate["caption"]["caption_uid"]
        old_candidate = best_same_page_for_caption.get(caption_uid)
        if (
            old_candidate is None
            or float(candidate["score"]) > float(old_candidate["score"])
        ):
            best_same_page_for_caption[caption_uid] = candidate

    protected_same_page_for_caption: dict[str, dict[str, Any]] = {
        caption_uid: candidate
        for caption_uid, candidate in best_same_page_for_caption.items()
        if (
            _is_protected_same_page_candidate(
                candidate
            )
            and caption_uid
            not in viable_reserved_cross_by_caption
        )
    }

    # Each top Caption may still have a previous-page candidate, but that
    # candidate is no longer automatically preferred over a protected same-page
    # match.
    best_previous_page_for_caption: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if candidate["features"]["match_type"] != "previous_page":
            continue
        caption_uid = candidate["caption"]["caption_uid"]
        old_candidate = best_previous_page_for_caption.get(caption_uid)
        if (
            old_candidate is None
            or float(candidate["score"]) > float(old_candidate["score"])
        ):
            best_previous_page_for_caption[caption_uid] = candidate

    for candidate in candidates:
        caption_uid = candidate["caption"]["caption_uid"]
        figure_uid = candidate["figure"]["figure_uid"]
        adjusted = float(candidate["score"])
        match_type = candidate["features"]["match_type"]

        protected_same_page = protected_same_page_for_caption.get(
            caption_uid
        )

        if match_type == "same_page":
            adjusted += MATCH_SAME_PAGE_BONUS

            reserved_cross_candidate = (
                viable_reserved_cross_by_caption.get(
                    caption_uid
                )
            )

            if reserved_cross_candidate is not None:
                # This Caption is the top surplus Caption of a genuine
                # complementary page-count imbalance, and its designated
                # previous-page Figure passed cross-page geometry.
                #
                # Do not let a nearby current-page Figure steal it.
                adjusted -= MATCH_CROSS_PAGE_BLOCK_PENALTY

                candidate[
                    "features"
                ][
                    "suppressed_by_viable_cross_page_reservation"
                ] = True
            else:
                candidate[
                    "features"
                ][
                    "suppressed_by_viable_cross_page_reservation"
                ] = False

            is_protected_local = (
                protected_same_page is candidate
            )

            candidate["features"][
                "protected_local_same_page"
            ] = bool(
                is_protected_local
            )

            if is_protected_local:
                # Explicitly reward a strong local same-page relationship.
                adjusted += MATCH_LOCAL_SAME_PAGE_PROTECT_BONUS

                # Most importantly: DO NOT apply the old top-caption penalty.
                candidate["features"][
                    "top_caption_cross_page_competitor"
                ] = False
            else:
                previous_candidate = (
                    best_previous_page_for_caption.get(
                        caption_uid
                    )
                )

                if previous_candidate is not None:
                    previous_features = (
                        previous_candidate[
                            "features"
                        ]
                    )

                    caption_top_ratio = float(
                        candidate[
                            "caption"
                        ][
                            "native_bbox"
                        ][
                            1
                        ]
                    ) / max(
                        1.0,
                        float(
                            candidate[
                                "caption"
                            ][
                                "page_size"
                            ][
                                1
                            ]
                        ),
                    )

                    # Keep the old penalty only for WEAK/ambiguous same-page
                    # candidates. A protected local pair is never penalized.
                    if (
                        caption_top_ratio
                        <= MATCH_CROSS_PAGE_CAPTION_TOP_RATIO
                        and candidate[
                            "features"
                        ].get(
                            "relative_position"
                        )
                        == "caption_above"
                        and (
                            bool(
                                previous_features.get(
                                    "strong_page_boundary"
                                )
                            )
                            or float(
                                previous_features.get(
                                    "boundary_strength",
                                    0.0,
                                )
                            )
                            >= MATCH_STRONG_CROSS_PAGE_MIN_BOUNDARY_STRENGTH
                        )
                    ):
                        adjusted -= (
                            MATCH_TOP_CAPTION_CURRENT_PAGE_PENALTY
                        )

                        candidate[
                            "features"
                        ][
                            "top_caption_cross_page_competitor"
                        ] = True
                    else:
                        candidate[
                            "features"
                        ][
                            "top_caption_cross_page_competitor"
                        ] = False

        elif match_type == "previous_page":
            candidate[
                "features"
            ][
                "blocked_by_local_same_page"
            ] = False

            is_reserved_cross_pair = (
                _candidate_is_reserved_cross_page_pair(
                    candidate,
                    cross_page_reservations,
                )
            )

            candidate[
                "features"
            ][
                "is_reserved_cross_page_pair"
            ] = bool(
                is_reserved_cross_pair
            )

            if (
                protected_same_page is not None
                and not is_reserved_cross_pair
            ):
                same_score = float(
                    protected_same_page[
                        "score"
                    ]
                )

                cross_advantage = (
                    float(
                        candidate[
                            "score"
                        ]
                    )
                    - same_score
                )

                candidate[
                    "features"
                ][
                    "same_page_competitor_score"
                ] = round(
                    same_score,
                    6,
                )

                candidate[
                    "features"
                ][
                    "cross_page_advantage_over_same_page"
                ] = round(
                    cross_advantage,
                    6,
                )

                if (
                    cross_advantage
                    < MATCH_CROSS_PAGE_REQUIRED_ADVANTAGE
                ):
                    # Strong local same-page evidence wins unless the cross-page
                    # candidate is genuinely and substantially stronger.
                    adjusted -= (
                        MATCH_CROSS_PAGE_BLOCK_PENALTY
                    )

                    candidate[
                        "features"
                    ][
                        "blocked_by_local_same_page"
                    ] = True

            if (
                bool(
                    candidate[
                        "features"
                    ].get(
                        "strong_page_boundary"
                    )
                )
                and not bool(
                    candidate[
                        "features"
                    ].get(
                        "blocked_by_local_same_page"
                    )
                )
            ):
                adjusted += (
                    MATCH_CROSS_PAGE_BOUNDARY_BONUS
                    * 0.45
                )

        if (
            abs(
                float(candidate["score"])
                - best_for_caption[
                    caption_uid
                ]
            )
            < 1e-9
            and abs(
                float(candidate["score"])
                - best_for_figure[
                    figure_uid
                ]
            )
            < 1e-9
        ):
            adjusted += MATCH_MUTUAL_BEST_BONUS

            candidate[
                "features"
            ][
                "mutual_best"
            ] = True
        else:
            candidate[
                "features"
            ][
                "mutual_best"
            ] = False

        candidate[
            "adjusted_score"
        ] = max(
            0.0,
            min(
                1.0,
                adjusted,
            ),
        )

    # V16:
    # solve every balanced page using the complete same-page score matrix.
    balanced_global_assignment = (
        _solve_balanced_page_global_assignments(
            candidates=candidates,
            figure_results=figure_results,
            caption_results=caption_results,
            balanced_pages=balanced_pages,
        )
        if MATCH_BALANCED_PAGE_GLOBAL_ASSIGNMENT
        else {
            "selected_candidate_ids": set(),
            "pages": [],
        }
    )

    balanced_selected_ids = set(
        balanced_global_assignment.get(
            "selected_candidate_ids",
            set(),
        )
    )

    # This small bonus is applied only AFTER the optimum pairing is chosen.
    # Therefore it cannot change the assignment itself.
    for candidate in candidates:
        if id(
            candidate
        ) in balanced_selected_ids:
            candidate[
                "adjusted_score"
            ] = min(
                1.0,
                float(
                    candidate[
                        "adjusted_score"
                    ]
                )
                + MATCH_BALANCED_PAGE_GLOBAL_BONUS,
            )

            candidate[
                "features"
            ][
                "balanced_page_global_selected"
            ] = True

    candidates.sort(
        key=lambda item: (
            -float(item["adjusted_score"]),
            -float(item["score"]),
            int(item["caption"]["page"]),
            float(item["caption"]["native_bbox"][1]),
        )
    )

    used_captions: set[str] = set()
    used_figures: set[str] = set()
    chosen: list[dict[str, Any]] = []

    # V16 FIRST PRIORITY:
    # globally optimal SAME-PAGE assignment on balanced pages.
    #
    # Only the pairs selected by the page-level Hungarian optimization are
    # allowed. All alternative same-page combinations on that balanced page are
    # blocked from later greedy matching.
    balanced_global_candidates = [
        candidate
        for candidate in candidates
        if id(
            candidate
        ) in balanced_selected_ids
    ]

    balanced_global_candidates.sort(
        key=lambda item: (
            int(
                item[
                    "caption"
                ][
                    "page"
                ]
            ),
            float(
                item[
                    "caption"
                ][
                    "native_bbox"
                ][
                    1
                ]
            ),
            float(
                item[
                    "caption"
                ][
                    "native_bbox"
                ][
                    0
                ]
            ),
        )
    )

    for candidate in balanced_global_candidates:
        caption_uid = candidate[
            "caption"
        ][
            "caption_uid"
        ]

        figure_uid = candidate[
            "figure"
        ][
            "figure_uid"
        ]

        if (
            caption_uid in used_captions
            or figure_uid in used_figures
        ):
            continue

        candidate[
            "features"
        ][
            "preassignment_priority"
        ] = "balanced_same_page_global_first"

        chosen.append(
            candidate
        )

        used_captions.add(
            caption_uid
        )

        used_figures.add(
            figure_uid
        )

    # V16 SECOND PRIORITY:
    # V14 reserved genuine cross-page continuation.
    #
    # Example:
    #
    #   Page N:   3 Figures, 2 Captions
    #   Page N+1: 1 Figure,  2 Captions
    #
    # The bottom-most surplus Figure on N is reserved for the top-most surplus
    # Caption on N+1. If that designated pair passes the geometric cross-page
    # rules, it is assigned before any local same-page competitor.
    if MATCH_RESERVED_CROSS_PAGE_PREASSIGN:
        reserved_cross_candidates = [
            candidate
            for candidate in candidates
            if _candidate_is_reserved_cross_page_pair(
                candidate,
                cross_page_reservations,
            )
            and float(
                candidate["score"]
            )
            >= MATCH_CROSS_PAGE_MIN_SCORE
        ]

        reserved_cross_candidates.sort(
            key=lambda item: (
                int(
                    item[
                        "features"
                    ].get(
                        "surplus_reservation",
                        {},
                    ).get(
                        "reservation_rank",
                        999999,
                    )
                ),
                -float(
                    item.get(
                        "adjusted_score",
                        item["score"],
                    )
                ),
                -float(
                    item["score"]
                ),
            )
        )

        for candidate in reserved_cross_candidates:
            caption_uid = candidate[
                "caption"
            ][
                "caption_uid"
            ]

            figure_uid = candidate[
                "figure"
            ][
                "figure_uid"
            ]

            if (
                caption_uid in used_captions
                or figure_uid in used_figures
            ):
                continue

            candidate[
                "features"
            ][
                "preassignment_priority"
            ] = "reserved_cross_page_first"

            chosen.append(
                candidate
            )

            used_captions.add(
                caption_uid
            )

            used_figures.add(
                figure_uid
            )

    # V14 SECOND PRIORITY:
    # lock strong local SAME-PAGE pairs for all remaining objects.
    protected_same_page_candidates = [
        candidate
        for candidate in candidates
        if candidate[
            "features"
        ][
            "match_type"
        ]
        == "same_page"
        and bool(
            candidate[
                "features"
            ].get(
                "protected_local_same_page",
                False,
            )
        )
        and not (
            bool(
                candidate[
                    "features"
                ].get(
                    "balanced_page_global_candidate",
                    False,
                )
            )
            and id(
                candidate
            ) not in balanced_selected_ids
        )
        and not bool(
            candidate[
                "features"
            ].get(
                "suppressed_by_viable_cross_page_reservation",
                False,
            )
        )
        and float(
            candidate.get(
                "adjusted_score",
                candidate["score"],
            )
        )
        >= MATCH_GLOBAL_MIN_SCORE
    ]

    protected_same_page_candidates.sort(
        key=lambda item: (
            -float(
                item.get(
                    "adjusted_score",
                    item["score"],
                )
            ),
            -float(
                item["score"]
            ),
            float(
                item[
                    "features"
                ].get(
                    "vertical_gap_ratio",
                    1.0,
                )
            ),
        )
    )

    for candidate in protected_same_page_candidates:
        caption_uid = candidate[
            "caption"
        ][
            "caption_uid"
        ]

        figure_uid = candidate[
            "figure"
        ][
            "figure_uid"
        ]

        if (
            caption_uid in used_captions
            or figure_uid in used_figures
        ):
            continue

        candidate[
            "features"
        ][
            "preassignment_priority"
        ] = "strong_same_page_second"

        chosen.append(
            candidate
        )

        used_captions.add(
            caption_uid
        )

        used_figures.add(
            figure_uid
        )

    # V14 THIRD PRIORITY:
    # remaining strong page-boundary cross-page pairs.
    if MATCH_STRONG_CROSS_PAGE_PREASSIGN:
        strong_cross_candidates = [
            candidate for candidate in candidates
            if candidate["features"]["match_type"] == "previous_page"
            and not bool(
                candidate["features"].get(
                    "blocked_by_local_same_page",
                    False,
                )
            )
            and (
                bool(candidate["features"].get("strong_page_boundary"))
                or float(candidate["features"].get("boundary_strength", 0.0))
                >= MATCH_STRONG_CROSS_PAGE_MIN_BOUNDARY_STRENGTH
            )
            and float(candidate["score"]) >= MATCH_CROSS_PAGE_MIN_SCORE
        ]
        strong_cross_candidates.sort(
            key=lambda item: (
                -float(item["features"].get("boundary_strength", 0.0)),
                -float(item["adjusted_score"]),
                -float(item["score"]),
            )
        )
        for candidate in strong_cross_candidates:
            caption_uid = candidate["caption"]["caption_uid"]
            figure_uid = candidate["figure"]["figure_uid"]
            if caption_uid in used_captions or figure_uid in used_figures:
                continue
            chosen.append(candidate)
            used_captions.add(caption_uid)
            used_figures.add(figure_uid)

    for candidate in candidates:
        caption = candidate["caption"]
        figure = candidate["figure"]
        caption_uid = caption["caption_uid"]
        figure_uid = figure["figure_uid"]

        if caption_uid in used_captions or figure_uid in used_figures:
            continue

        # Balanced pages are closed by the V16 global same-page assignment.
        # Non-selected local alternatives are never allowed to re-enter here.
        if (
            candidate[
                "features"
            ].get(
                "match_type"
            )
            == "same_page"
            and bool(
                candidate[
                    "features"
                ].get(
                    "balanced_page_global_candidate",
                    False,
                )
            )
            and id(
                candidate
            ) not in balanced_selected_ids
        ):
            continue

        if float(candidate["score"]) < MATCH_GLOBAL_MIN_SCORE:
            continue

        chosen.append(candidate)
        used_captions.add(caption_uid)
        used_figures.add(figure_uid)

    chosen.sort(
        key=lambda item: (
            int(item["caption"]["page"]),
            float(item["caption"]["native_bbox"][1]),
            float(item["caption"]["native_bbox"][0]),
        )
    )

    pair_results: list[dict[str, Any]] = []
    for pair_index, candidate in enumerate(chosen, start=1):
        caption = candidate["caption"]
        figure = candidate["figure"]
        pair_id = f"PAIR_{pair_index:04d}"
        match_type = candidate["features"]["match_type"]
        match_score = round(float(candidate["score"]), 6)

        caption.update({
            "match_status": "matched",
            "pair_id": pair_id,
            "matched_figure_uid": figure["figure_uid"],
            "matched_figure_page": int(figure["page"]),
            "matched_figure_bbox": list(figure["native_bbox"]),
            "match_score": match_score,
            "match_type": match_type,
            "match_features": candidate["features"],
        })
        figure.update({
            "match_status": "matched",
            "pair_id": pair_id,
            "matched_caption_uid": caption["caption_uid"],
            "matched_caption_page": int(caption["page"]),
            "matched_caption_bbox": list(caption["native_bbox"]),
            "match_score": match_score,
            "match_type": match_type,
        })

        pair_results.append({
            "pair_id": pair_id,
            "match_type": match_type,
            "match_score": match_score,
            "adjusted_match_score": round(float(candidate["adjusted_score"]), 6),
            "figure_uid": figure["figure_uid"],
            "figure_page": int(figure["page"]),
            "figure_index_on_page": int(figure["figure_index_on_page"]),
            "figure_class_name": figure["class_name"],
            "figure_confidence": float(figure.get("confidence", 0.0)),
            "figure_native_bbox": list(figure["native_bbox"]),
            "caption_uid": caption["caption_uid"],
            "caption_page": int(caption["page"]),
            "caption_index_on_page": int(caption["caption_index_on_page"]),
            "figure_id": caption.get("figure_id"),
            "caption_confidence": float(caption.get("confidence", 0.0)),
            "caption_native_bbox": list(caption["native_bbox"]),
            "caption_text": caption.get("caption_text", ""),
            "features": candidate["features"],
        })

    return pair_results


def process_pdf_layout(
    pdf_path: Path,
    model: YOLOv10,
    model_names: dict[int, str],
    caption_class_ids: set[int],
    document_output_folder: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, Any]]]:
    if CLEAR_OLD_DOCUMENT_OUTPUT and document_output_folder.exists():
        shutil.rmtree(document_output_folder)
    document_output_folder.mkdir(parents=True, exist_ok=True)

    layout_debug_folder = document_output_folder / "layout_debug_pages"
    page_records: dict[int, dict[str, Any]] = {}
    caption_results: list[dict[str, Any]] = []

    with fitz.open(str(pdf_path)) as doc:
        for page_index in range(doc.page_count):
            page_number = page_index + 1
            page = doc[page_index]
            page_image, sx, sy = render_page_bgr(page, RENDER_DPI)
            image_height, image_width = page_image.shape[:2]

            detections, raw_result = predict_page_layout(
                model=model,
                page_image=page_image,
                model_names=model_names,
            )

            if SAVE_ALL_LAYOUT_DEBUG_PAGES:
                try:
                    plotted = raw_result.plot(
                        labels=True,
                        conf=True,
                        line_width=2,
                    )
                    safe_imwrite(
                        layout_debug_folder / f"page_{page_number:04d}.png",
                        plotted,
                    )
                except Exception as exc:
                    print(f"  ⚠️ 第 {page_number} 页模型调试图保存失败：{exc}")

            for detection in detections:
                detection["native_bbox"] = pixel_box_to_native(
                    detection["pixel_bbox"], sx, sy
                )
                detection["page"] = page_number

            raw_figure_detections = [
                detection for detection in detections
                if is_figure_class_name(detection["class_name"])
            ]
            figure_detections, scheme_figure_detections, scheme_associations = (
                mark_and_filter_scheme_figures(
                    page=page,
                    figure_detections=raw_figure_detections,
                )
            )
            table_detections = [
                detection for detection in detections
                if is_table_class_name(detection["class_name"])
            ]

            caption_detections = [
                detection for detection in detections
                if detection["class_id"] in caption_class_ids
            ]
            for detection in caption_detections:
                detection["tentative_parent"] = find_nearest_visual_parent(
                    caption=detection,
                    figure_detections=figure_detections,
                    table_detections=table_detections,
                    page_shape=(image_height, image_width),
                )
            caption_detections = remove_near_duplicate_caption_boxes(caption_detections)
            caption_detections = merge_adjacent_caption_boxes(
                caption_detections,
                page_width=image_width,
            )
            caption_detections = filter_caption_size(
                caption_detections,
                page_width=image_width,
                page_height=image_height,
            )

            # 合并后重新生成 native bbox。
            for detection in caption_detections:
                detection["native_bbox"] = pixel_box_to_native(
                    detection["pixel_bbox"], sx, sy
                )
                detection["tentative_parent"] = find_nearest_visual_parent(
                    caption=detection,
                    figure_detections=figure_detections,
                    table_detections=table_detections,
                    page_shape=(image_height, image_width),
                )

            page_records[page_number] = {
                "page": page_number,
                "native_page_size": [
                    round(float(page.rect.width), 2),
                    round(float(page.rect.height), 2),
                ],
                "pixel_page_size": [image_width, image_height],
                "scale_x": sx,
                "scale_y": sy,
                "all_detections": detections,
                "raw_figure_detections": raw_figure_detections,
                "figure_detections": figure_detections,
                "scheme_figure_detections": scheme_figure_detections,
                "scheme_associations": scheme_associations,
                "table_detections": table_detections,
            }

            page_caption_results: list[dict[str, Any]] = []

            for detection in caption_detections:
                parent = find_nearest_visual_parent(
                    caption=detection,
                    figure_detections=figure_detections,
                    table_detections=table_detections,
                    page_shape=(image_height, image_width),
                )

                # 模型框只作为位置提示；Figure/Fig 正则负责锁定真实 Caption 起始行。
                parent_figure_bbox = None
                if parent and parent.get("parent_type") == "figure":
                    parent_figure_bbox = parent.get("parent_native_bbox")

                extracted = extract_caption_from_regex_anchor(
                    page=page,
                    model_native_bbox=detection["native_bbox"],
                    figure_native_bbox=parent_figure_bbox,
                )
                if extracted is None:
                    continue

                caption_text = normalize_caption_whitespace(extracted["caption_text"])
                if not should_keep_as_figure_caption(
                    caption=detection,
                    parent=parent,
                    caption_text=caption_text,
                ):
                    continue

                native_bbox = extracted["native_bbox"]
                figure_id = extract_figure_id(caption_text)
                result_item: dict[str, Any] = {
                    "page": page_number,
                    "caption_index_on_page": -1,
                    "figure_id": figure_id,
                    "class_id": detection["class_id"],
                    "class_name": detection["class_name"],
                    "confidence": detection["confidence"],
                    "mean_confidence": detection.get("mean_confidence"),
                    "merged_fragment_count": detection.get("merged_fragment_count", 1),
                    "source_raw_indices": detection.get(
                        "source_raw_indices",
                        [detection.get("raw_index")],
                    ),
                    "source_model_native_bboxes": [list(detection["native_bbox"])],
                    "caption_text": caption_text,
                    "caption_lines": extracted["caption_lines"],
                    "text_source": extracted["text_source"],
                    "native_word_count": extracted["word_count"],
                    "pixel_bbox": detection["pixel_bbox"],
                    "native_bbox": native_bbox,
                    "native_center_coordinate": [
                        round((native_bbox[0] + native_bbox[2]) / 2.0, 2),
                        round((native_bbox[1] + native_bbox[3]) / 2.0, 2),
                    ],
                    "page_size": page_records[page_number]["native_page_size"],
                    "page_position_ratio": {
                        "top": round(native_bbox[1] / max(1.0, float(page.rect.height)), 6),
                        "bottom": round(native_bbox[3] / max(1.0, float(page.rect.height)), 6),
                    },
                    "nearest_visual_parent": parent,
                    "anchor_index": extracted["anchor_index"],
                    "anchor_block_no": extracted["anchor_block_no"],
                    "anchor_line_no": extracted["anchor_line_no"],
                    "selected_line_indices": extracted.get("selected_line_indices", []),
                    "layout_score_gain": extracted.get("layout_score_gain"),
                    "active_caption_blocks": extracted.get("active_caption_blocks", []),
                    "adopted_caption_blocks": extracted.get("adopted_caption_blocks", []),
                    "model_guard_bbox": extracted.get("model_guard_bbox"),
                    "line_scoring": extracted.get("line_scoring", []),
                    "possible_previous_page_figure": False,
                    "previous_page_figure_candidates": [],
                    "figure_candidate_pages": [page_number],
                }
                page_caption_results.append(result_item)

            # 模型漏检 Caption 时，以 Figure 框为锚，在其上下有限区域内寻找 Figure/Fig 起始行。
            if ENABLE_FIGURE_GUIDED_TEXT_FALLBACK:
                for figure in figure_detections:
                    if figure_has_local_caption(figure, page_caption_results, page_number):
                        continue
                    fallback_item = build_fallback_caption_from_figure(
                        page=page,
                        page_number=page_number,
                        figure_detection=figure,
                        existing_caption_results=page_caption_results,
                    )
                    if fallback_item is not None:
                        page_caption_results.append(fallback_item)

            # 多个 DocLayout 候选框如果指向同一条 Figure/Fig 起始行，在这里统一合并。
            page_caption_results = merge_final_caption_results(page_caption_results)
            caption_results.extend(page_caption_results)

    # 所有页面检测完成后，再判断“上一页 Figure + 下一页顶部 Caption”。
    for item in caption_results:
        candidates = previous_page_figure_candidates(
            page_number=int(item["page"]),
            caption_native_bbox=item["native_bbox"],
            page_size=item["page_size"],
            page_records=page_records,
        )
        if candidates:
            item["possible_previous_page_figure"] = True
            item["previous_page_figure_candidates"] = candidates
            item["figure_candidate_pages"] = [int(item["page"]) - 1, int(item["page"])]

    caption_results.sort(
        key=lambda item: (
            int(item["page"]),
            float(item["native_bbox"][1]),
            float(item["native_bbox"][0]),
        )
    )

    figure_results: list[dict[str, Any]] = []
    for page_number in sorted(page_records):
        detections_on_page = page_records[page_number].get("figure_detections", [])
        detections_on_page = sorted(
            detections_on_page,
            key=lambda item: (float(item["native_bbox"][1]), float(item["native_bbox"][0]))
        )
        for figure_index, detection in enumerate(detections_on_page, start=1):
            native_bbox = detection["native_bbox"]
            figure_results.append({
                "page": int(page_number),
                "figure_index_on_page": int(figure_index),
                "class_id": int(detection["class_id"]),
                "class_name": str(detection["class_name"]),
                "confidence": float(detection["confidence"]),
                "pixel_bbox": list(detection["pixel_bbox"]),
                "native_bbox": list(native_bbox),
                "native_center_coordinate": [
                    round((native_bbox[0] + native_bbox[2]) / 2.0, 2),
                    round((native_bbox[1] + native_bbox[3]) / 2.0, 2),
                ],
                "page_size": page_records[page_number]["native_page_size"],
                "page_position_ratio": {
                    "top": round(native_bbox[1] / max(1.0, float(page_records[page_number]["native_page_size"][1])), 6),
                    "bottom": round(native_bbox[3] / max(1.0, float(page_records[page_number]["native_page_size"][1])), 6),
                },
            })

    figure_results = merge_overlapping_figure_results(figure_results)
    pair_results = match_figures_to_captions(
        caption_results=caption_results,
        figure_results=figure_results,
    )

    # 混合策略：
    # DocLayout-YOLO 保证 Caption 候选位置和 Figure–Caption 配对覆盖率；
    # 正则完整提取器仅对已匹配 Caption 做文本与裁剪框补全。
    _complete_incomplete_pair_captions(
        pdf_path=pdf_path,
        pair_results=pair_results,
        caption_results=caption_results,
    )

    return caption_results, figure_results, pair_results, page_records


def _load_model_for_single_pdf(
    model_path: Optional[str | Path] = None,
    auto_download_model: Optional[bool] = None,
) -> tuple[YOLOv10, dict[int, str], set[int], Path]:
    """
    加载并缓存 DocLayout-YOLO 模型。

    model_path=None 时使用文件顶部的 MODEL_PATH；
    auto_download_model=None 时使用文件顶部的 AUTO_DOWNLOAD_MODEL。
    同一路径重复调用时不会重复加载模型。
    """
    global MODEL_PATH, AUTO_DOWNLOAD_MODEL

    old_model_path = MODEL_PATH
    old_auto_download = AUTO_DOWNLOAD_MODEL
    try:
        if model_path is not None:
            MODEL_PATH = str(model_path)
        if auto_download_model is not None:
            AUTO_DOWNLOAD_MODEL = bool(auto_download_model)

        resolved_path = resolve_model_path().resolve()
        cache_key = f"{resolved_path}|{DEVICE}"
        cached = _SINGLE_PDF_MODEL_CACHE.get(cache_key)
        if cached is not None:
            model, model_names, caption_class_ids = cached
            return model, model_names, caption_class_ids, resolved_path

        print(f"正在加载 DocLayout-YOLO 模型：{resolved_path}")
        model = YOLOv10(str(resolved_path))
        model_names = get_model_names(model)
        caption_class_ids = resolve_caption_class_ids(model_names)
        _SINGLE_PDF_MODEL_CACHE[cache_key] = (
            model,
            model_names,
            caption_class_ids,
        )
        return model, model_names, caption_class_ids, resolved_path
    finally:
        MODEL_PATH = old_model_path
        AUTO_DOWNLOAD_MODEL = old_auto_download



# =============================================================================
# Minimal public API
# =============================================================================
def _safe_output_folder(pdf_path: Path, output_folder: Optional[str | Path]) -> Path:
    """Resolve output folder and protect the input PDF from accidental deletion."""
    if output_folder is None:
        result = pdf_path.parent / f"{pdf_path.stem}_figure_caption"
    else:
        result = Path(output_folder).expanduser()
    result = result.resolve()

    if result == pdf_path:
        raise ValueError("输出路径不能等于输入 PDF。")

    # If result is the PDF's parent or an ancestor, clearing it could delete the PDF.
    try:
        pdf_path.relative_to(result)
    except ValueError:
        pass
    else:
        raise ValueError(
            "输出目录不能是输入 PDF 所在目录或其上级目录，否则清空输出时可能删除输入 PDF。"
        )
    return result


def _clip_to_page(rect: fitz.Rect, page_rect: fitz.Rect) -> Optional[fitz.Rect]:
    x0 = max(float(page_rect.x0), min(float(rect.x0), float(page_rect.x1)))
    y0 = max(float(page_rect.y0), min(float(rect.y0), float(page_rect.y1)))
    x1 = max(float(page_rect.x0), min(float(rect.x1), float(page_rect.x1)))
    y1 = max(float(page_rect.y0), min(float(rect.y1), float(page_rect.y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return fitz.Rect(x0, y0, x1, y1)


def _save_figure_png(
    page: fitz.Page,
    bbox: list[float],
    output_path: Path,
    dpi: int,
    padding_pt: float,
) -> None:
    rect = fitz.Rect(bbox)
    rect = fitz.Rect(
        rect.x0 - padding_pt,
        rect.y0 - padding_pt,
        rect.x1 + padding_pt,
        rect.y1 + padding_pt,
    )
    rect = _clip_to_page(rect, page.rect)
    if rect is None:
        raise ValueError(f"Figure 裁剪框无效：{bbox}")

    zoom = float(dpi) / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect, alpha=False)
    output_path.write_bytes(pix.tobytes("png"))


def extract_figure_caption_pairs(
    pdf_path: str | Path,
    output_folder: Optional[str | Path] = None,
    *,
    model_path: Optional[str | Path] = None,
    auto_download_model: Optional[bool] = None,
    clear_output: bool = True,
    require_caption: bool = True,
    crop_padding_pt: float = FIGURE_CROP_PADDING_PT,
) -> list[dict[str, Any]]:
    """
    Extract matched Figure–Caption pairs from ONE PDF.

    Output structure
    ----------------
    output_folder/
        figure_0001/
            figure.png
            caption.txt
        figure_0002/
            figure.png
            caption.txt
        ...

    No JSON, CSV, caption image, annotated PDF, or debug image is written.

    Parameters
    ----------
    pdf_path:
        Input PDF.
    output_folder:
        Destination folder. If None, uses
        <pdf_dir>/<pdf_stem>_figure_caption.
    model_path:
        Local DocLayout-YOLO .pt path. If None, uses MODEL_PATH above.
    auto_download_model:
        Whether to download the official model if missing.
    clear_output:
        Remove the previous output folder before writing new results.
    require_caption:
        Skip matched pairs whose recovered caption is empty.
    crop_padding_pt:
        Padding around the detected Figure box in PDF points.

    Returns
    -------
    list[dict]
        In-memory summary of saved pairs. No summary file is written.
    """
    input_pdf = Path(pdf_path).expanduser().resolve()
    if not input_pdf.exists() or not input_pdf.is_file():
        raise FileNotFoundError(f"找不到输入 PDF：{input_pdf}")
    if input_pdf.suffix.lower() != ".pdf":
        raise ValueError(f"输入文件不是 PDF：{input_pdf}")

    result_folder = _safe_output_folder(input_pdf, output_folder)
    if clear_output and result_folder.exists():
        shutil.rmtree(result_folder)
    result_folder.mkdir(parents=True, exist_ok=True)

    model, model_names, caption_class_ids, _ = _load_model_for_single_pdf(
        model_path=model_path,
        auto_download_model=auto_download_model,
    )

    # Core detection/recovery/matching logic is unchanged.
    _, _, raw_pairs, _ = process_pdf_layout(
        pdf_path=input_pdf,
        model=model,
        model_names=model_names,
        caption_class_ids=caption_class_ids,
        document_output_folder=result_folder,
    )

    if raw_pairs is None:
        raise RuntimeError("核心匹配函数返回 None。")
    if not isinstance(raw_pairs, list):
        raise TypeError(f"核心匹配结果应为 list，实际为 {type(raw_pairs).__name__}")

    saved: list[dict[str, Any]] = []
    with fitz.open(str(input_pdf)) as doc:
        for raw_pair in raw_pairs:
            caption = normalize_caption_whitespace(raw_pair.get("caption_text", ""))
            if require_caption and not caption:
                continue

            figure_page = int(raw_pair["figure_page"])
            if not 1 <= figure_page <= doc.page_count:
                continue

            bbox = [float(v) for v in raw_pair["figure_native_bbox"]]
            page = doc[figure_page - 1]
            clipped_bbox = _clip_to_page(fitz.Rect(bbox), page.rect)
            if clipped_bbox is None:
                continue

            pair_index = len(saved) + 1
            pair_folder = result_folder / f"figure_{pair_index:04d}"
            pair_folder.mkdir(parents=True, exist_ok=False)

            _save_figure_png(
                page=page,
                bbox=bbox,
                output_path=pair_folder / "figure.png",
                dpi=RENDER_DPI,
                padding_pt=float(crop_padding_pt),
            )
            (pair_folder / "caption.txt").write_text(caption, encoding="utf-8")

            saved.append({
                "index": pair_index,
                "folder": str(pair_folder),
                "figure_page": figure_page,
                "caption_page": int(raw_pair.get("caption_page", figure_page)),
                "figure_id": raw_pair.get("figure_id"),
                "match_type": raw_pair.get("match_type"),
                "match_score": raw_pair.get("match_score"),
                "figure_bbox_pdf": [
                    round(float(clipped_bbox.x0), 3),
                    round(float(clipped_bbox.y0), 3),
                    round(float(clipped_bbox.x1), 3),
                    round(float(clipped_bbox.y1), 3),
                ],
                "caption": caption,
            })

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SpecExtra: extract matched Figure + Caption pairs from one PDF."
    )
    parser.add_argument("pdf", help="输入 PDF 路径")
    parser.add_argument("-o", "--output", default=None, help="输出文件夹")
    parser.add_argument("-m", "--model", default=None, help="DocLayout-YOLO .pt 模型路径")
    parser.add_argument(
        "--no-auto-download",
        action="store_true",
        help="模型不存在时不自动从 Hugging Face 下载",
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="不主动删除已有输出目录（目录中已有同名子文件夹时仍可能报错）",
    )
    args = parser.parse_args()

    results = extract_figure_caption_pairs(
        pdf_path=args.pdf,
        output_folder=args.output,
        model_path=args.model,
        auto_download_model=not args.no_auto_download,
        clear_output=not args.keep_output,
    )
    print(f"完成：输出 {len(results)} 个 Figure–Caption 对。")


if __name__ == "__main__":
    main()
