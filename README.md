# SpecExtra

**Streamlining Multimodal Chemical Data Extraction from Scientific Literature**

SpecExtra is a Python framework for extracting spectral images and their associated textual context from scientific literature and resolving chemical information into structured, traceable records. This repository is a cleaned source snapshot prepared from the supplied December 10 development archive. It is not yet the complete implementation of every stage described in the manuscript.

## Workflow

```mermaid
flowchart LR
    A[PDF literature] --> B[Figure and caption extraction]
    B --> C[Subfigure segmentation]
    C --> D[Spectrum classification]
    D --> E[Text retrieval and spectrum entries]
    E --> F[Visual and local chemical parsing]
    F --> G[Evidence retrieval and chemical restoration]
    G --> H[JSON records and HTML cards]
```

The shared preprocessing workflow recognizes 13 spectral categories. The supplied deep-analysis adapters support **MS and PXRD**. Spectral digitization (IVE) and theoretical isotope-pattern calculation (CMS), including quantitative validation, are **not included** in this source snapshot. See the manuscript for the intended full workflow and `docs/` for historical implementation notes.

## Installation

Python 3.11 is recommended (the original archive contains CPython 3.11 caches). A CUDA-capable GPU is recommended for vision-model inference. CPU execution may be slower. Install the PyTorch build appropriate for your system following [PyTorch's installation instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency list is derived from the source imports; exact versions from the authors' original research environment were not supplied. Full model inference with these dependencies has not been tested in the release-preparation environment. Record the validated dependency versions before publishing a reproducible research release.

## Configuration

1. Copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell, or `cp .env.example .env` on macOS/Linux).
2. Fill in your own `DASHSCOPE_API_KEY` and `METACHAT_API_KEY`. Existing process environment variables take precedence over `.env`. Do not share credentials or commit `.env`.
3. Add `class.pt` and `spectra_segmentation_best.pt` to `models/`, or set their paths. These two custom checkpoints were not in the supplied archive. The upstream layout model can be downloaded automatically; see [model instructions](models/README.md).
4. Use the original model identifiers (`qwen3.8-flash` for classification and `gpt-4o` for chemical parsing) or set a compatible authorized model. Endpoint and model availability depend on your provider and account. Step 3 uses the Alibaba Cloud OpenAI-compatible API; chemical parsing defaults to the MetaChat endpoint from the supplied implementation. Documents/images and text are sent to configured external providers; review privacy and usage permissions before processing sensitive or copyrighted material.

## Quick start

Run commands from the repository root. Use `--pdf` for a single file, or `--pdf-dir` for a folder. If providing paths in `.env`, configure exactly one input setting and do not also set the other input type on the command line.

**Single MS article**

```bash
python SpecExtra_framework.py --pdf "papers/example.pdf" --output "outputs/example-ms" --target-types MS
```

**Batch PXRD extraction**

```bash
python SpecExtra_framework.py --pdf-dir "papers" --output "outputs/pxrd" --target-types PXRD
```

**Both supported adapters**

```bash
python SpecExtra_framework.py --pdf-dir "papers" --output "outputs/mixed" --target-types MS PXRD
```

**Only figure extraction, segmentation, and classification (10-paper benchmark utility)**

```bash
python SpecExtra_test10.py --pdf-dir "papers" --output "outputs/classification" --limit 10
```

Use `python SpecExtra_framework.py --help` for additional options and `--device cpu` for Step 2 CPU inference. Stage I recognizes all 13 categories; `--target-types` selects the deep-analysis adapters, not the shared classification categories. Do not select `ALL` for deep analysis: adapters for the other 11 categories are not implemented. The original default deep-analysis target remains PXRD.

The framework retains its original cache and resume logic (`--start-step 0`). Use `--overwrite` to rerun selected chemical-analysis workspaces; it does not reset shared preprocessing. Use a new output directory when changing model weights or comparing different runs to avoid reusing incompatible historical outputs.

## Source layout

| File | Purpose |
| --- | --- |
| `SpecExtra_framework.py` | Main single-paper and batch entry point; orchestration and statistics |
| `Step_1_*.py` to `Step_5_*.py` | Figure/caption extraction, splitting, classification, context retrieval, spectrum materialization |
| `Step_6_*.py` to `Step_8_*.py` | Visual transcription, evidence retrieval, chemical identity/ligand restoration |
| `Step_9_*.py` | JSON-linked HTML spectrum cards |
| `MS.py`, `PXRD.py` | Spectrum-specific rules, schemas and prompts |
| `specextra_common.py`, `spectrum_adapters.py` | Shared contracts, API wrapper, adapter registry |
| `SpecExtra_test10.py` | Front-end classification benchmark utility |
| `Refresh_PXRD_cards.py` | Regenerate existing PXRD HTML cards without API calls |
| `test_*_offline.py`, `test_offline.py` | Offline regression tests with synthetic fixtures and mocked model calls |

Keep the Python files together at the repository root so the original module imports continue to work. The legacy `SpecExtra_single_paper.py` and `SpecExtra_batch_statistics.py` launch the same main framework.

## Outputs

The pipeline writes extracted spectra and their captions, related body text, visual and chemical JSON records, HTML cards and per-paper/batch statistics. The shared spectrum library is `Spectra/`; selected deep-analysis workspaces are stored under `_TYPE_ANALYSIS/` in each paper's output directory. See `docs/original-release-notes.md` for detailed schemas and compatibility filenames.

The original timing metric records post-classification Steps 4–9, and token/cost estimates cover MetaChat Steps 6–8, excluding Step 3 Alibaba Cloud charges. These are not necessarily full end-to-end wall time or total API cost. Set the actual account prices with the optional pricing arguments; missing prices are not estimated.

## Offline tests

```bash
python -m pip install -r requirements-test.txt
python -m unittest -v test_offline test_pxrd_offline test_qwen38_offline
```

The 14 existing regression tests pass in the preparation environment after a test-only update to the PXRD renderer fixture. They use synthetic data and mocked model responses and do not establish real-world scientific accuracy, model compatibility, or live API availability. The GitHub Actions workflow runs the same offline suite after push; it does not use API secrets or GPU weights.

## Citation and availability

Manuscript title: *SpecExtra: Streamlining Multimodal Chemical Data Extraction from Scientific Literature*.

A formal software citation, paper DOI, and links to the released benchmark data and model weights should be added after author approval. No public DOI, repository release, or open-source license has been assigned in this preparation step. Do not assume permission to redistribute third-party source material or checkpoints. The authors should select a license compatible with the underlying dependencies and institutional requirements before making the repository public.

## Limitations

- Only MS and PXRD deep-analysis adapters are included.
- The IVE and CMS implementations and experimental digitization/validation datasets are absent.
- Original literature PDFs, figures, actual research data and unpublished manuscripts are not included here.
- Model output requires scientific review; an evidence-linked record is not automatically a verified chemical assignment.

See `RELEASE_CHECKLIST.md` before public release.
