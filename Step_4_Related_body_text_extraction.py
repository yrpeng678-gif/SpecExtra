# -*- coding: utf-8 -*-
"""
Step_4_Related_body_text_extraction.py

SpecExtra Step 4
----------------
Figure-related body-text extraction with column-aware PDF reading.

Main changes in this version
----------------------------
1. DEFAULT_CONTEXT_CHARS = 500.
2. Do NOT use page.get_text("text", sort=True) as one flattened page stream.
3. Read native PDF text blocks with coordinates.
4. Classify text blocks into LEFT / RIGHT / FULL_WIDTH regions.
5. Search Figure/Fig. references inside each region independently, so a two-column
   paper is not interleaved line-by-line before the ±500-character extraction.
6. Remove the current figure caption at block level when possible.
7. Remove obvious header/footer/download-watermark noise blocks.
8. Keep the public run_stage4(...) interface compatible with the existing pipeline.

No OCR and no LLM are used.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


# ==============================================================================
# 1. DEFAULT SETTINGS
# ==============================================================================

DEFAULT_CONTEXT_CHARS = 500

CAPTION_FILE_NAME = "caption.txt"
RELATED_TEXT_FILE_NAME = "related_text.txt"

# A block wider than this proportion of the page is treated as full-width.
FULL_WIDTH_RATIO = 0.65

# A block crossing the page center by at least this margin on both sides is also
# treated as full-width.
CENTER_CROSS_MARGIN_RATIO = 0.04

# Very narrow and tall blocks are usually vertical download-watermark text.
VERTICAL_NOISE_MAX_WIDTH_RATIO = 0.035
VERTICAL_NOISE_MIN_HEIGHT_RATIO = 0.20


# Caption beginning, e.g. Figure 3. / Fig. S4.
CAPTION_START_PATTERN = re.compile(
    r"(?i)^\s*(?:figure|fig\.?)\s+([A-Za-z]?\d+)(?:[A-Za-z])?\b"
)

# References/Bibliography heading.
REFERENCES_HEADING_PATTERN = re.compile(
    r"(?i)^\s*[■*]?\s*(?:references|bibliography|literature\s+cited)\b"
)


# ==============================================================================
# 2. TEXT NORMALIZATION
# ==============================================================================

def normalize_whitespace(text: str) -> str:
    """Normalize common PDF text artifacts without changing chemistry text."""

    text = str(text or "")

    text = text.replace("\u00ad", "")
    text = text.replace("\u200b", "")

    text = text.replace("ﬁ", "fi")
    text = text.replace("ﬂ", "fl")
    text = text.replace("ﬀ", "ff")
    text = text.replace("ﬃ", "ffi")
    text = text.replace("ﬄ", "ffl")

    # Join hyphenated line-break words:
    # measure-\nment -> measurement
    text = re.sub(
        r"(?<=[A-Za-z])[-‐‑]\s*\n\s*(?=[A-Za-z])",
        "",
        text,
    )

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compact_for_matching(text: str) -> str:
    """Aggressive normalization used only for caption-block matching."""

    text = normalize_whitespace(text).lower()
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


# ==============================================================================
# 3. FIGURE IDENTIFIER / REFERENCE REGEX
# ==============================================================================

def extract_figure_identifier(caption: str) -> str | None:
    """
    Examples
    --------
    Figure 1. ...  -> 1
    Fig. 2. ...    -> 2
    Figure S3 ...  -> S3
    Figure 3a ...  -> 3
    """

    caption = normalize_whitespace(caption)
    match = CAPTION_START_PATTERN.search(caption)
    if match is None:
        return None
    return match.group(1)


def build_figure_reference_pattern(figure_id: str) -> re.Pattern[str]:
    """
    For figure_id='3', match for example:
      Figure 3
      Figures 3
      Fig. 3
      Figs. 3
      Figure 3a
      Figure 3(b)

    Figure 30 is not matched as Figure 3.
    """

    escaped_id = re.escape(figure_id)

    pattern = rf"""
        \b
        (?:
            figures?
            |
            figs?\.?
        )
        \s*
        {escaped_id}
        (?!\d)
        (?:
            \s*
            (?:
                \([a-z]\)
                |
                [a-z]
            )
        )?
        \b
    """

    return re.compile(pattern, re.IGNORECASE | re.VERBOSE)


# ==============================================================================
# 4. BLOCK CLASSIFICATION / NOISE FILTERING
# ==============================================================================

def classify_block_region(
    *,
    x0: float,
    x1: float,
    page_width: float,
) -> str:
    """Classify one text block as left, right, or full-width."""

    width = max(0.0, x1 - x0)
    page_width = max(1.0, page_width)
    mid_x = page_width / 2.0
    margin = page_width * CENTER_CROSS_MARGIN_RATIO

    crosses_center = (
        x0 < (mid_x - margin)
        and x1 > (mid_x + margin)
    )

    if (
        width >= page_width * FULL_WIDTH_RATIO
        or crosses_center
    ):
        return "full"

    center_x = (x0 + x1) / 2.0
    return "left" if center_x < mid_x else "right"


def is_noise_block(
    *,
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    page_width: float,
    page_height: float,
) -> bool:
    """Remove obvious non-body blocks without deleting normal scientific text."""

    normalized = normalize_whitespace(text)
    if not normalized:
        return True

    width = max(0.0, x1 - x0)
    height = max(0.0, y1 - y0)
    page_width = max(1.0, page_width)
    page_height = max(1.0, page_height)

    # Vertical ACS download watermark / similar sidebar text.
    if (
        width <= page_width * VERTICAL_NOISE_MAX_WIDTH_RATIO
        and height >= page_height * VERTICAL_NOISE_MIN_HEIGHT_RATIO
    ):
        lower = normalized.lower()
        if (
            "downloaded from" in lower
            or "downloaded" in lower
            or "pubs.acs.org" in lower
            or "user on" in lower
        ):
            return True

    # Very top journal running header.
    if y0 <= page_height * 0.075:
        lower = normalized.lower()
        if (
            "acs materials letters" in lower
            or "www.acsmaterialsletters.org" in lower
            or "www.acs" in lower
            or lower in {"letter", "article"}
        ):
            return True

    # Very bottom DOI / journal running footer / isolated page number.
    if y1 >= page_height * 0.935:
        lower = normalized.lower()
        if (
            "doi.org" in lower
            or "dx.doi.org" in lower
            or "acs materials lett." in lower
            or re.fullmatch(r"\d{1,4}", normalized)
        ):
            return True

    return False


# ==============================================================================
# 5. PDF NATIVE BLOCK EXTRACTION
# ==============================================================================

def extract_pdf_pages(
    pdf_path: str | Path,
) -> list[dict[str, Any]]:
    """
    Read the PDF once and retain block coordinates.

    Important:
    we intentionally use page.get_text("blocks", sort=False) instead of
    page.get_text("text", sort=True), because the latter may interleave two
    columns into one corrupted text stream.
    """

    pdf_path = Path(pdf_path).expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF 不存在：{pdf_path}")

    pages: list[dict[str, Any]] = []

    with fitz.open(str(pdf_path)) as doc:
        for page_index in range(doc.page_count):
            page = doc[page_index]
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)

            raw_blocks = page.get_text(
                "blocks",
                sort=False,
            )

            blocks: list[dict[str, Any]] = []

            for raw in raw_blocks:
                if len(raw) < 5:
                    continue

                x0, y0, x1, y1, raw_text = raw[:5]

                # PyMuPDF block tuple often contains block_type at index 6.
                # Keep only text blocks when this field is available.
                if len(raw) >= 7:
                    try:
                        block_type = int(raw[6])
                    except Exception:
                        block_type = 0
                    if block_type != 0:
                        continue

                text = normalize_whitespace(raw_text)

                if is_noise_block(
                    text=text,
                    x0=float(x0),
                    y0=float(y0),
                    x1=float(x1),
                    y1=float(y1),
                    page_width=page_width,
                    page_height=page_height,
                ):
                    continue

                region = classify_block_region(
                    x0=float(x0),
                    x1=float(x1),
                    page_width=page_width,
                )

                blocks.append(
                    {
                        "x0": float(x0),
                        "y0": float(y0),
                        "x1": float(x1),
                        "y1": float(y1),
                        "region": region,
                        "text": text,
                    }
                )

            pages.append(
                {
                    "page": page_index + 1,
                    "width": page_width,
                    "height": page_height,
                    "blocks": blocks,
                }
            )

    return pages


# ==============================================================================
# 6. REFERENCES REMOVAL
# ==============================================================================

def remove_reference_section(
    pages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Stop searching after an explicit References/Bibliography heading block.

    This operates on blocks before column text is flattened.
    """

    cleaned: list[dict[str, Any]] = []
    stop_after_page = False

    for page in pages:
        if stop_after_page:
            break

        blocks = page.get("blocks", [])
        if not isinstance(blocks, list):
            blocks = []

        kept_blocks: list[dict[str, Any]] = []
        reference_found = False

        # Approximate reading order only for deciding where References begins.
        ordered = sorted(
            (
                b for b in blocks
                if isinstance(b, dict)
            ),
            key=lambda b: (
                0 if b.get("region") == "left" else
                1 if b.get("region") == "right" else 2,
                float(b.get("y0", 0.0)),
                float(b.get("x0", 0.0)),
            ),
        )

        for block in ordered:
            text = normalize_whitespace(block.get("text", ""))
            if REFERENCES_HEADING_PATTERN.search(text):
                reference_found = True
                break
            kept_blocks.append(block)

        # If no explicit heading was found, retain original block order.
        if not reference_found:
            kept_blocks = [
                b for b in blocks
                if isinstance(b, dict)
            ]

        cleaned.append(
            {
                **page,
                "blocks": kept_blocks,
            }
        )

        if reference_found:
            stop_after_page = True

    return cleaned


# ==============================================================================
# 7. REMOVE THE CURRENT FIGURE CAPTION
# ==============================================================================

def _block_looks_like_current_caption(
    block_text: str,
    caption: str,
    figure_id: str | None,
) -> bool:
    """Conservative block-level caption detector."""

    block_norm = normalize_whitespace(block_text)
    caption_norm = normalize_whitespace(caption)

    if not block_norm or not caption_norm:
        return False

    block_compact = compact_for_matching(block_norm)
    caption_compact = compact_for_matching(caption_norm)

    # Strong exact/near-exact compact containment.
    if len(caption_compact) >= 60:
        prefix = caption_compact[:120]
        if prefix in block_compact:
            return True

    # Caption block normally begins with "Figure N." / "Fig. N.".
    block_match = CAPTION_START_PATTERN.search(block_norm)
    if block_match is None:
        return False

    if figure_id is not None:
        if block_match.group(1).lower() != figure_id.lower():
            return False

    # Compare a compact prefix after confirming the same figure number.
    overlap_len = min(80, len(block_compact), len(caption_compact))
    if overlap_len >= 30:
        return block_compact[:overlap_len] == caption_compact[:overlap_len]

    return False


def remove_caption_from_pages(
    pages: list[dict[str, Any]],
    caption: str,
) -> list[dict[str, Any]]:
    """Remove the current caption block so it is not returned as body context."""

    figure_id = extract_figure_identifier(caption)
    cleaned: list[dict[str, Any]] = []

    for page in pages:
        blocks = page.get("blocks", [])
        if not isinstance(blocks, list):
            blocks = []

        kept: list[dict[str, Any]] = []

        for block in blocks:
            if not isinstance(block, dict):
                continue

            text = str(block.get("text", ""))

            if _block_looks_like_current_caption(
                block_text=text,
                caption=caption,
                figure_id=figure_id,
            ):
                continue

            kept.append(block)

        cleaned.append(
            {
                **page,
                "blocks": kept,
            }
        )

    return cleaned


# ==============================================================================
# 8. BUILD COLUMN-AWARE REGION TEXT
# ==============================================================================

def build_region_texts(
    page: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Build independent text streams for left, right and full-width blocks.

    Crucially, left and right columns are NOT interleaved by y-position.
    """

    blocks = page.get("blocks", [])
    if not isinstance(blocks, list):
        blocks = []

    output: list[dict[str, Any]] = []

    for region in ("left", "right", "full"):
        region_blocks = [
            b for b in blocks
            if (
                isinstance(b, dict)
                and b.get("region") == region
                and normalize_whitespace(b.get("text", ""))
            )
        ]

        region_blocks.sort(
            key=lambda b: (
                float(b.get("y0", 0.0)),
                float(b.get("x0", 0.0)),
            )
        )

        text = normalize_whitespace(
            " ".join(
                str(b.get("text", ""))
                for b in region_blocks
            )
        )

        if text:
            output.append(
                {
                    "page": int(page.get("page", 0)),
                    "region": region,
                    "text": text,
                }
            )

    return output


# ==============================================================================
# 9. SEARCH FIGURE REFERENCES + EXTRACT ±N CHARACTERS
# ==============================================================================

def extract_contexts_for_figure(
    pages: list[dict[str, Any]],
    figure_id: str,
    context_chars: int = DEFAULT_CONTEXT_CHARS,
) -> list[str]:
    """
    Search all column-aware body streams for Figure/Fig. references.

    Each hit returns:
        previous context_chars characters
        + matched Figure/Fig. reference
        + next context_chars characters
    """

    if context_chars < 0:
        raise ValueError("context_chars 不能小于 0")

    pattern = build_figure_reference_pattern(figure_id)

    contexts: list[str] = []
    seen: set[str] = set()

    for page in pages:
        for stream in build_region_texts(page):
            page_text = str(stream.get("text", ""))
            if not page_text:
                continue

            for match in pattern.finditer(page_text):
                start = max(0, match.start() - context_chars)
                end = min(len(page_text), match.end() + context_chars)

                context = normalize_whitespace(page_text[start:end])
                if not context:
                    continue

                dedup_key = re.sub(r"\s+", " ", context).strip().lower()
                if dedup_key in seen:
                    continue

                seen.add(dedup_key)
                contexts.append(context)

    return contexts


# ==============================================================================
# 10. SAVE related_text.txt
# ==============================================================================

def write_related_text(
    output_path: Path,
    contexts: list[str],
) -> None:
    """Write multiple contexts separated by one blank line."""

    text = "\n\n".join(
        context.strip()
        for context in contexts
        if context.strip()
    )

    output_path.write_text(text, encoding="utf-8")


# ==============================================================================
# 11. PROCESS ONE FIGURE FOLDER
# ==============================================================================

def process_figure_folder(
    figure_folder: str | Path,
    pdf_pages: list[dict[str, Any]],
    context_chars: int = DEFAULT_CONTEXT_CHARS,
) -> list[str]:

    figure_folder = Path(figure_folder).expanduser().resolve()

    caption_path = figure_folder / CAPTION_FILE_NAME
    related_text_path = figure_folder / RELATED_TEXT_FILE_NAME

    if not caption_path.is_file():
        raise FileNotFoundError(f"找不到 caption.txt：{figure_folder}")

    caption = caption_path.read_text(encoding="utf-8").strip()
    figure_id = extract_figure_identifier(caption)

    if not figure_id:
        write_related_text(related_text_path, [])
        return []

    searchable_pages = remove_caption_from_pages(
        pages=pdf_pages,
        caption=caption,
    )

    contexts = extract_contexts_for_figure(
        pages=searchable_pages,
        figure_id=figure_id,
        context_chars=context_chars,
    )

    write_related_text(related_text_path, contexts)
    return contexts


# ==============================================================================
# 12. STAGE 4 ENTRY POINT
# ==============================================================================

def run_stage4(
    pdf_path: str | Path,
    input_root: str | Path,
    context_chars: int = DEFAULT_CONTEXT_CHARS,
) -> None:
    """
    Inputs
    ------
    pdf_path:
        Original / merged paper PDF.

    input_root:
        Step 1-3 output root containing figure folders with caption.txt.

    Output
    ------
    Each figure folder receives related_text.txt containing all body-text
    contexts around Figure/Fig. references using a column-aware ±N-character
    window.
    """

    input_root = Path(input_root).expanduser().resolve()

    if not input_root.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{input_root}")

    pdf_pages = extract_pdf_pages(pdf_path)
    pdf_pages = remove_reference_section(pdf_pages)

    figure_folders = sorted(
        [
            folder
            for folder in input_root.iterdir()
            if (
                folder.is_dir()
                and (folder / CAPTION_FILE_NAME).is_file()
            )
        ],
        key=lambda path: path.name.lower(),
    )

    if not figure_folders:
        print("没有找到包含 caption.txt 的 Figure 子文件夹。")
        return

    print("=" * 80)
    print("STEP 4")
    print("Column-aware related body-text extraction")
    print(f"Context window: ±{context_chars} characters")
    print(f"Figure folders: {len(figure_folders)}")
    print("=" * 80)

    for index, figure_folder in enumerate(figure_folders, start=1):
        print(f"\n[{index}/{len(figure_folders)}] {figure_folder.name}")

        contexts = process_figure_folder(
            figure_folder=figure_folder,
            pdf_pages=pdf_pages,
            context_chars=context_chars,
        )

        print(f"    related contexts = {len(contexts)}")

    print("\n" + "=" * 80)
    print("Step 4 completed.")
    print("related_text.txt 已保存到各 Figure 文件夹中。")
    print("=" * 80)


# ==============================================================================
# 13. STANDALONE EXAMPLE
# ==============================================================================

if __name__ == "__main__":
    import argparse
    from specextra_config import project_path

    parser = argparse.ArgumentParser(description="Extract related body text (Step 4).")
    parser.add_argument("--pdf", default=project_path("SPECEXTRA_PDF_PATH"))
    parser.add_argument("--input", default=project_path("SPECEXTRA_STAGE_INPUT", "outputs/stage1_output"))
    parser.add_argument("--context-chars", type=int, default=500)
    args = parser.parse_args()
    if not args.pdf:
        parser.error("Specify --pdf or set SPECEXTRA_PDF_PATH.")
    run_stage4(pdf_path=args.pdf, input_root=args.input, context_chars=args.context_chars)
