# -*- coding: utf-8 -*-
"""
SpecExtra Stage 3: OpenAI-compatible multimodal spectrum-type classification
===============================================================

Input: Stage-2 output root.
Each immediate child Figure folder contains:
    figure.png
    caption.txt
    results.json
    sub_001.png ...      # only for composite figures

Logic:
    single     -> GPT receives figure.png + caption.txt
    composite  -> GPT receives each sub_XXX.png + the same caption.txt
    uncertain  -> type is set to NON_SPECTRUM (type is never empty)

Output:
    No new JSON file is created.
    The existing results.json is updated by adding ONE dictionary:

    "type": {
        "figure.png": "PXRD"
    }

or, for a composite Figure:

    "type": {
        "sub_001.png": "PXRD",
        "sub_002.png": "PL"
    }

Allowed type labels:
    MS, UV_VIS, TRANSIENT_ABSORPTION, NMR, PL, XPS, CD,
    PXRD, IR, LIFETIME_DECAY, EPR, AES, RAMAN, NON_SPECTRUM
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from release_config import PROJECT_ROOT
from typing import Any

from openai import OpenAI


# ==============================================================================
# 1. USER SETTINGS
# ============================================================================== 

INPUT_ROOT = Path(
    os.getenv("SPECEXTRA_STAGE_INPUT", str(PROJECT_ROOT / "outputs"))
)

RESULTS_JSON_NAME = "results.json"
FIGURE_IMAGE_NAME = "figure.png"
CAPTION_TEXT_NAME = "caption.txt"

# Provider-neutral OpenAI-compatible API. main.py normally passes these explicitly.
DEFAULT_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

DEFAULT_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
DEFAULT_MODEL_NAME = os.getenv("SPECEXTRA_CLASSIFICATION_MODEL", os.getenv("LLM_MODEL", "qwen3.8-flash")).strip()

MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", os.getenv("METACHAT_MAX_RETRIES", "3")))
RETRY_SECONDS = float(os.getenv("LLM_RETRY_SECONDS", os.getenv("METACHAT_RETRY_SECONDS", "3")))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", os.getenv("METACHAT_TIMEOUT_SECONDS", "90")))
MAX_TOKENS = 32
TEMPERATURE = 0.0

# Only these canonical labels are allowed into results.json.
ALLOWED_TYPES: tuple[str, ...] = (
    "MS",
    "UV_VIS",
    "TRANSIENT_ABSORPTION",
    "NMR",
    "PL",
    "XPS",
    "CD",
    "PXRD",
    "IR",
    "LIFETIME_DECAY",
    "EPR",
    "AES",
    "RAMAN",
    "NON_SPECTRUM",
)


# ==============================================================================
# 2. PROMPT
# ============================================================================== 

SYSTEM_PROMPT = """You are a scientific-figure classifier for the SpecExtra project.
Your only task is to classify the CURRENT input image into exactly one canonical type.

Allowed labels:
MS
UV_VIS
TRANSIENT_ABSORPTION
NMR
PL
XPS
CD
PXRD
IR
LIFETIME_DECAY
EPR
AES
RAMAN
NON_SPECTRUM

Definitions and common visual/text evidence:
- MS: mass spectrum; commonly m/z on the x-axis with abundance/intensity peaks.
- UV_VIS: UV-visible/NIR absorption spectrum; absorbance/extinction/optical density versus wavelength or photon energy.
- TRANSIENT_ABSORPTION: transient absorption spectrum/kinetics associated with pump-probe measurements; often delta-absorbance/delta-OD versus wavelength and/or delay time.
- NMR: nuclear magnetic resonance spectrum; commonly chemical shift in ppm.
- PL: photoluminescence/fluorescence emission or excitation spectrum; commonly intensity versus wavelength/energy.
- XPS: X-ray photoelectron spectrum; commonly counts/intensity versus binding energy.
- CD: circular dichroism spectrum; commonly ellipticity, CD, or delta absorbance versus wavelength.
- PXRD: powder X-ray diffraction pattern; commonly intensity versus 2theta/degree with diffraction peaks.
- IR: infrared/FTIR spectrum; commonly transmittance/absorbance versus wavenumber.
- LIFETIME_DECAY: time-resolved emission/photoluminescence lifetime decay; commonly intensity/counts versus time with decay curves.
- EPR: electron paramagnetic resonance spectrum; commonly signal/derivative intensity versus magnetic field or g value.
- AES: AES spectrum. Use this class only when the image/caption explicitly supports AES (commonly Auger electron spectroscopy in materials characterization).
- RAMAN: Raman spectrum; commonly intensity versus Raman shift.
- NON_SPECTRUM: the current image is not one of the spectrum/decay types above, e.g. molecular/cluster structure, microscopy, photograph, schematic, table, band structure, DOS/PDOS, TGA/DSC, electrochemistry, ordinary kinetics plot unrelated to lifetime decay, bar chart, scatter plot, etc.

Important rules:
1. The CURRENT image is the PRIMARY evidence.
2. The Caption is AUXILIARY evidence only.
3. A parent Caption may describe several panels. Classify only the current image; do not assign the type of another panel merely because it appears in the Caption.
4. For a composite Figure, use panel letters, axis labels, units, curve/peak morphology and the Caption together to identify the CURRENT subfigure.
5. If the image is scientific but does not match any of the 13 supported types, output NON_SPECTRUM.
6. Do not invent a new class name.
7. Output exactly ONE label from the allowed list and nothing else.
"""


def build_user_prompt(caption: str, image_name: str) -> str:
    caption = str(caption or "").strip()
    return (
        f"Current image filename: {image_name}\n\n"
        "Caption from the parent Figure:\n"
        f"{caption if caption else '[No caption text available]'}\n\n"
        "Classify the CURRENT image only. Output exactly one allowed label."
    )


# ==============================================================================
# 3. BASIC UTILITIES
# ============================================================================== 

def validate_folder(path: str | Path, description: str) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到{description}：{path}")
    if not path.is_dir():
        raise NotADirectoryError(f"{description}不是文件夹：{path}")
    return path


def write_json(path: Path, data: Any) -> None:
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


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 results.json：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"results.json 顶层必须是字典：{path}")
    return data


def natural_key(text: str) -> list[Any]:
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", str(text))
    ]


def collect_figure_folders(input_root: Path) -> list[Path]:
    folders = [
        folder
        for folder in input_root.iterdir()
        if (
            folder.is_dir()
            and (folder / FIGURE_IMAGE_NAME).is_file()
            and (folder / RESULTS_JSON_NAME).is_file()
        )
    ]
    return sorted(folders, key=lambda item: natural_key(item.name))


def image_to_data_url(image_path: Path) -> str:
    if not image_path.is_file():
        raise FileNotFoundError(f"图片不存在：{image_path}")

    mime_type, _ = mimetypes.guess_type(str(image_path))
    if mime_type not in {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/tiff",
    }:
        # All Stage-2 files are PNG, but keep a safe fallback.
        mime_type = "image/png"

    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


# ==============================================================================
# 4. GPT OUTPUT PARSING
# ============================================================================== 

def normalize_label_text(value: str) -> str:
    value = str(value or "").strip()
    value = value.replace("```", " ")
    value = value.upper()
    value = value.replace("−", "-").replace("–", "-").replace("—", "-")
    value = re.sub(r"[^A-Z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


LABEL_ALIASES: dict[str, str] = {
    "MS": "MS",
    "MASS_SPECTRUM": "MS",
    "MASS_SPECTROMETRY": "MS",

    "UV_VIS": "UV_VIS",
    "UVVIS": "UV_VIS",
    "UV_VISIBLE": "UV_VIS",
    "UV_VISIBLE_SPECTRUM": "UV_VIS",
    "UV_VIS_SPECTRUM": "UV_VIS",

    "TRANSIENT_ABSORPTION": "TRANSIENT_ABSORPTION",
    "TRANSIENT_ABSORPTION_SPECTRUM": "TRANSIENT_ABSORPTION",
    "TA": "TRANSIENT_ABSORPTION",

    "NMR": "NMR",
    "NMR_SPECTRUM": "NMR",

    "PL": "PL",
    "PHOTOLUMINESCENCE": "PL",
    "FLUORESCENCE": "PL",
    "EMISSION_SPECTRUM": "PL",

    "XPS": "XPS",
    "X_RAY_PHOTOELECTRON_SPECTROSCOPY": "XPS",

    "CD": "CD",
    "CIRCULAR_DICHROISM": "CD",

    "PXRD": "PXRD",
    "POWDER_XRD": "PXRD",
    "POWDER_X_RAY_DIFFRACTION": "PXRD",
    "XRD": "PXRD",

    "IR": "IR",
    "FTIR": "IR",
    "FT_IR": "IR",
    "INFRARED": "IR",

    "LIFETIME_DECAY": "LIFETIME_DECAY",
    "LIFETIME": "LIFETIME_DECAY",
    "PL_LIFETIME_DECAY": "LIFETIME_DECAY",
    "FLUORESCENCE_LIFETIME_DECAY": "LIFETIME_DECAY",
    "TIME_RESOLVED_DECAY": "LIFETIME_DECAY",

    "EPR": "EPR",
    "ESR": "EPR",
    "ELECTRON_PARAMAGNETIC_RESONANCE": "EPR",

    "AES": "AES",
    "AUGER_ELECTRON_SPECTROSCOPY": "AES",

    "RAMAN": "RAMAN",
    "RAMAN_SPECTRUM": "RAMAN",

    "NON_SPECTRUM": "NON_SPECTRUM",
    "NONSPECTRUM": "NON_SPECTRUM",
    "NOT_A_SPECTRUM": "NON_SPECTRUM",
}


def parse_gpt_type(raw_answer: str) -> str | None:
    normalized = normalize_label_text(raw_answer)

    if normalized in ALLOWED_TYPES:
        return normalized

    if normalized in LABEL_ALIASES:
        return LABEL_ALIASES[normalized]

    # Tolerate wrappers such as "TYPE_PXRD" or "RESULT_TRANSIENT_ABSORPTION".
    candidates: list[str] = []
    for alias, canonical in LABEL_ALIASES.items():
        pattern = rf"(?:^|_){re.escape(alias)}(?:_|$)"
        if re.search(pattern, normalized):
            candidates.append(canonical)

    unique = list(dict.fromkeys(candidates))
    if len(unique) == 1:
        return unique[0]

    # Invalid model output is a retryable error, not a non-spectrum.
    return None


# ==============================================================================
# 5. OPENAI-COMPATIBLE MULTIMODAL CALL
# ============================================================================== 

def create_gpt_client(
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> OpenAI:
    resolved_api_key = str(
        api_key
        or DEFAULT_API_KEY
        or os.getenv("DASHSCOPE_API_KEY", "")
    ).strip()

    if not resolved_api_key or resolved_api_key in {"填写你的百炼API_KEY", "填写重新生成的API_KEY", "sk-xxx"}:
        raise RuntimeError(
            "没有找到有效的百炼 API Key。请在主程序传入 api_key，"
            "或设置 DASHSCOPE_API_KEY。"
        )

    resolved_base_url = str(base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if not resolved_base_url.lower().startswith(("http://", "https://")):
        raise RuntimeError(
            f"LLM_BASE_URL 必须是 http(s) URL：{resolved_base_url}"
        )

    return OpenAI(
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        # Our outer loop handles retries and prints every failure.
        max_retries=0,
    )


def classify_image_with_gpt(
    client: OpenAI,
    image_path: Path,
    caption: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    max_retries: int = MAX_RETRIES,
) -> str:
    data_url = image_to_data_url(image_path)
    user_prompt = build_user_prompt(caption, image_path.name)

    last_error: Exception | None = None

    for attempt in range(1, int(max_retries) + 1):
        try:
            print(
                f"      [{model_name}] classifying: {image_path.name} "
                f"(attempt {attempt}/{max_retries})",
                flush=True,
            )

            # Qwen3.8 defaults to thinking mode; classification only needs one label.
            # OpenAI SDK forwards Bailian-specific parameters through extra_body.
            model_options = {}
            if model_name.strip().lower().startswith("qwen3.8"):
                model_options["extra_body"] = {"enable_thinking": False}

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_prompt,
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url,
                                },
                            },
                        ],
                    },
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                **model_options,
            )

            raw_answer = str(
                response.choices[0].message.content or ""
            ).strip()

            result = parse_gpt_type(raw_answer)
            if result is None:
                raise ValueError("Invalid spectrum classification: " + raw_answer[:100])
            return result

        except Exception as exc:
            last_error = exc
            status_code = getattr(exc, "status_code", None)
            print(
                f"      [WARNING] {model_name} request failed "
                f"(attempt {attempt}/{max_retries}): "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

            # An authentication/workspace permission failure will not be fixed
            # by sending exactly the same request again.
            if status_code in (401, 403):
                raise RuntimeError(
                    f"Step 3 API access denied (HTTP {status_code}); "
                    f"model={model_name}, endpoint={client.base_url}. "
                    "Check the API key, workspace endpoint and model permissions. "
                    "Retries have been stopped for this image."
                ) from exc

        if attempt < int(max_retries):
            time.sleep(RETRY_SECONDS)

    raise RuntimeError(
        f"{model_name} 类型判定失败：{image_path}\n最后错误：{last_error}"
    )


# ==============================================================================
# 6. PROCESS ONE FIGURE FOLDER
# ============================================================================== 

def _checkpoint_type(
    results_path: Path,
    data: dict[str, Any],
    type_result: dict[str, str],
) -> None:
    """Persist each completed Stage-3 unit immediately for crash-safe resume."""
    data["type"] = dict(type_result)
    write_json(results_path, data)


def process_figure_folder(
    folder: Path,
    client: OpenAI,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    overwrite: bool = True,
) -> dict[str, str]:
    results_path = folder / RESULTS_JSON_NAME
    caption_path = folder / CAPTION_TEXT_NAME
    figure_path = folder / FIGURE_IMAGE_NAME

    data = read_json(results_path)

    classification_block = data.get("single_composite_classification", {})
    if not isinstance(classification_block, dict):
        raise ValueError(
            f"single_composite_classification 格式错误：{results_path}"
        )

    figure_class = str(
        classification_block.get("result", "")
    ).strip().lower()

    caption = (
        caption_path.read_text(encoding="utf-8", errors="replace").strip()
        if caption_path.is_file()
        else ""
    )

    existing_type = data.get("type")
    type_result: dict[str, str] = {}

    # In resume mode, retain only already stored non-empty entries and continue
    # with whatever image/subimage is still missing.
    if not overwrite and isinstance(existing_type, dict):
        for k, v in existing_type.items():
            key = str(k)
            value = parse_gpt_type(str(v))
            if key and value:
                type_result[key] = value

    if figure_class in ("single", "uncertain"):
        if (
            not overwrite
            and FIGURE_IMAGE_NAME in type_result
        ):
            print(
                f"      SKIP existing: {FIGURE_IMAGE_NAME} -> "
                f"{type_result[FIGURE_IMAGE_NAME]}",
                flush=True,
            )
        else:
            spectrum_type = classify_image_with_gpt(
                client=client,
                image_path=figure_path,
                caption=caption,
                model_name=model_name,
            )
            type_result[FIGURE_IMAGE_NAME] = spectrum_type
            _checkpoint_type(results_path, data, type_result)

    elif figure_class == "composite":
        segmentation_block = data.get("subfigure_segmentation", {})
        if not isinstance(segmentation_block, dict):
            raise ValueError(
                f"subfigure_segmentation 格式错误：{results_path}"
            )

        file_names = segmentation_block.get("files", [])
        if not isinstance(file_names, list):
            raise ValueError(
                f"subfigure_segmentation.files 必须是列表：{results_path}"
            )

        expected_names = sorted(
            [str(item) for item in file_names],
            key=natural_key,
        )

        # Drop stale entries when a forced overwrite is requested.
        if overwrite:
            type_result = {}

        for filename in expected_names:
            if not overwrite and filename in type_result:
                print(
                    f"      SKIP existing: {filename} -> {type_result[filename]}",
                    flush=True,
                )
                continue

            subfigure_path = folder / filename
            if not subfigure_path.is_file():
                print(
                    f"      [WARNING] 缺少 Stage-2 子图："
                    f"{subfigure_path}",
                    flush=True,
                )
                raise FileNotFoundError(subfigure_path)

            spectrum_type = classify_image_with_gpt(
                client=client,
                image_path=subfigure_path,
                caption=caption,
                model_name=model_name,
            )
            type_result[filename] = spectrum_type
            # Critical: persist after EVERY subfigure so a timeout/interrupt does
            # not make the next run repeat completed API calls.
            _checkpoint_type(results_path, data, type_result)

        if not expected_names:
            type_result[FIGURE_IMAGE_NAME] = classify_image_with_gpt(client, figure_path, caption, model_name=model_name)

    else:
        raise ValueError(
            f"未知 Stage-2 分类结果 {figure_class!r}：{results_path}"
        )

    if not type_result:
        type_result[FIGURE_IMAGE_NAME] = "NON_SPECTRUM"

    _checkpoint_type(results_path, data, type_result)
    return type_result


# ==============================================================================
# 7. STAGE-3 PUBLIC ENTRY POINT
# ============================================================================== 

def run_stage3(
    input_root: str | Path,
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    model_name: str = DEFAULT_MODEL_NAME,
    overwrite: bool = True,
) -> dict[str, dict[str, str]]:
    """
    Run model-configurable spectrum classification for every Stage-2 Figure folder.

    No summary JSON is produced. Each existing results.json is updated in place
    with exactly one additional top-level dictionary: ``type``.
    """
    input_root = validate_folder(input_root, "Stage-2 输出根目录")
    client = create_gpt_client(
        api_key=api_key,
        base_url=base_url,
    )
    print(f"[STEP 3] Model: {model_name}")
    print(f"[STEP 3] Endpoint: {client.base_url}")

    folders = collect_figure_folders(input_root)
    if not folders:
        raise RuntimeError(
            f"在 {input_root} 下没有找到同时包含 figure.png 和 results.json 的一级子文件夹。"
        )

    all_results: dict[str, dict[str, str]] = {}
    total = len(folders)

    for index, folder in enumerate(folders, start=1):
        print(f"[{index}/{total}] {folder.name}")

        type_result = process_figure_folder(
            folder=folder,
            client=client,
            model_name=model_name,
            overwrite=overwrite,
        )

        all_results[folder.name] = type_result

        for image_name, spectrum_type in type_result.items():
            print(f"    {image_name} -> {spectrum_type}")

    print("=" * 80)
    print(f"Stage 3 完成：{total} 个 Figure 文件夹")
    print("只更新各子文件夹中的 results.json；没有生成总 JSON。")
    print("=" * 80)

    return all_results


# ==============================================================================
# 8. CLI
# ============================================================================== 

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SpecExtra Stage 3: OpenAI-compatible multimodal spectrum-type classification"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_ROOT,
        help="Stage-2 输出根目录",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="可选；默认读取 DASHSCOPE_API_KEY",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help="OpenAI-compatible vision model name",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="若 results.json 已有非空 type 字典，则跳过",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()

    run_stage3(
        input_root=args.input,
        api_key=args.api_key,
        base_url=args.base_url,
        model_name=args.model,
        overwrite=not args.no_overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
