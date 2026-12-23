# SpecExtra

**SpecExtra: Streamlining Multimodal Chemical Data Extraction from Scientific Literature**

SpecExtra is a Python-based workflow for multimodal chemical data extraction from scientific literature. It integrates PDF layout analysis, figure classification, spectrum segmentation, large language model (LLM)-assisted spectrum classification, and chemical information extraction to generate structured data records and interactive spectrum cards.

The software supports both single-paper and batch processing, with command-line and graphical user interfaces.

## Supported spectrum types

SpecExtra provides adapters for 13 spectrum types:

| Identifier | Spectrum type |
|---|---|
| `MS` | Mass spectrometry |
| `UV_VIS` | Ultraviolet–visible spectroscopy |
| `TRANSIENT_ABSORPTION` | Transient absorption spectroscopy |
| `NMR` | Nuclear magnetic resonance spectroscopy |
| `PL` | Photoluminescence spectroscopy |
| `XPS` | X-ray photoelectron spectroscopy |
| `CD` | Circular dichroism spectroscopy |
| `PXRD` | Powder X-ray diffraction |
| `IR` | Infrared spectroscopy |
| `LIFETIME_DECAY` | Lifetime and decay measurements |
| `EPR` | Electron paramagnetic resonance spectroscopy |
| `AES` | Auger electron spectroscopy |
| `RAMAN` | Raman spectroscopy |

MS and PXRD use dedicated adapters; the remaining spectrum types use the shared spectroscopy adapter with type-specific configurations.

## Repository structure

```text
SpecExtra/
├── SpecExtra_framework.py              # Main workflow
├── SpecExtra_GUI.py                    # Graphical user interface
├── Step_1_*.py ... Step_9_*.py          # Data extraction pipeline
├── spectrum_adapters.py                # Spectrum adapter registry
├── spectroscopy_adapter_core.py        # Shared adapter implementation
├── MS.py, PXRD.py, ...                  # Spectrum-specific adapters
├── specextra_common.py                  # Shared functions and data schemas
├── specextra_config.py                  # Local configuration
├── spectrum_viewer.py                   # Spectrum and stage viewer
├── result_visualizer.py                 # Result visualization
├── SpecExtra_test10.py                  # Classification export utility
├── check_project.py, test_*.py          # Software validation
├── requirements.txt
├── requirements-gui.txt
├── .env.example
├── .gitignore
├── models/                              # Model checkpoints
├── prompts/                             # Prompt implementation index
├── logs/                                # LLM interaction documentation
└── docs/                                # Additional documentation
```

## Installation

A separate Python environment is recommended. The source code has been syntax-checked with Python 3.12; the dependency list is based on the implementation's imports rather than a fully pinned research environment.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install the core dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

To use the desktop interface, install the GUI dependencies:

```bash
python -m pip install -r requirements-gui.txt
```

For GPU inference, install a PyTorch distribution compatible with the operating system, GPU and CUDA driver. Use compatible versions of PyTorch, Ultralytics and DocLayout-YOLO.

## Model checkpoints

SpecExtra uses three model checkpoints for PDF layout analysis, figure classification and spectrum segmentation.

| Model | Expected checkpoint path |
|---|---|
| PDF layout detection | `models/doclayout_yolo_docstructbench_imgsz1024.pt` |
| Figure classification | `models/class.pt` |
| Spectrum segmentation | `models/spectra_segmentation_best.pt` |

The layout detector is based on the [DocLayout-YOLO DocStructBench checkpoint](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench). Ensure that the three checkpoints are available at the indicated paths before running SpecExtra, or configure alternative paths as needed.

If the layout-model path is left empty, Step 1 can attempt to download the layout checkpoint from Hugging Face when network access is available.

See [models/README.md](models/README.md) for further details.

## Configuration

Copy `.env.example` to `.env` in the repository root, and configure the model paths and your own LLM API credentials.

```dotenv
DASHSCOPE_API_KEY=
METACHAT_API_KEY=

SPECEXTRA_CLASSIFICATION_MODEL=qwen3.8-flash
SPECEXTRA_ANALYSIS_MODEL=gpt-4o

SPECEXTRA_LAYOUT_MODEL=models/doclayout_yolo_docstructbench_imgsz1024.pt
SPECEXTRA_CLASSIFIER_MODEL=models/class.pt
SPECEXTRA_SEGMENTATION_MODEL=models/spectra_segmentation_best.pt

SPECEXTRA_DEVICE=0
SPECEXTRA_OUTPUT_ROOT=outputs
```

The existing configuration uses DashScope for spectrum-type classification and an OpenAI-compatible MetaChat endpoint for visual and chemical information extraction. The configured model identifiers and API endpoints can be changed in `.env` or through the command-line options. Verify model availability and endpoint authorization before running the workflow.

Set `SPECEXTRA_DEVICE=0` for the first GPU or `SPECEXTRA_DEVICE=cpu` for CPU inference.

Never commit personal API credentials or the local `.env` file. Review the selected API provider's data-handling policies when processing research literature. API usage may incur charges.

## Usage

Run the following commands from the repository root.

### Single-paper processing

```bash
python SpecExtra_framework.py --pdf "path/to/paper.pdf" --output "outputs/single" --target-types MS PXRD
```

### Batch processing

```bash
python SpecExtra_framework.py --pdf-dir "path/to/papers" --output "outputs/batch" --target-types MS PXRD --recursive
```

Specify either an individual PDF or a folder of PDFs. The `--target-types` option selects the spectrum types to process. The default CLI target type is `PXRD`.

To display the available options:

```bash
python SpecExtra_framework.py --help
```

### Graphical user interface

```bash
python SpecExtra_GUI.py
```

Select an input PDF or folder, configure the required model paths and API credentials, and launch the workflow. The GUI includes tools for inspecting processing stages and extracted spectrum information.

The GUI uses an application-data directory for its working files. To override this location, set the `SPECEXTRA_WORK_DIR` environment variable.

## Workflow

The SpecExtra pipeline consists of nine steps.

| Step | Module | Description |
|---|---|---|
| 1 | `Step_1_Figure_caption_extraction_and_matching.py` | Extract figures and captions from PDF documents |
| 2 | `Step_2_Classification_Split.py` | Classify figures and segment individual spectra |
| 3 | `Step_3_Qwen_spectrum_type_classification.py` | Identify spectrum types using an LLM |
| 4 | `Step_4_Related_body_text_extraction.py` | Retrieve relevant text from the article |
| 5 | `Step_5_Spectrum_materialization.py` | Prepare and organize individual spectra |
| 6 | `Step_6_Spectrum_merged_extraction.py` | Extract spectral information |
| 7 | `Step_7_Chemical_entity_evidence_retrieval.py` | Retrieve evidence for chemical entities |
| 8 | `Step_8_Chemical_entity_and_ligand_restoration.py` | Restore chemical entities and ligand information |
| 9 | `Step_9_Spectrum_card_generation.py` | Generate structured spectrum cards |

The workflow generates intermediate processing records, spectrum images, structured JSON data and HTML spectrum cards. Individual processing runs can be performed on user-supplied scientific PDFs.

## Software validation

Check the project interfaces and run the offline tests:

```bash
python check_project.py
python -m unittest discover -p "test_*.py"
```

The offline tests use synthetic examples and mocked model interactions to validate software behavior. They do not constitute an experimental benchmark of extraction accuracy.

## Prompts and data availability

The LLM prompts and request-construction logic are embedded in the corresponding Python modules. See [prompts/README.md](prompts/README.md) for the prompt source index.

See [logs/README.md](logs/README.md) for information on LLM interaction records and provenance.

This software repository focuses on the SpecExtra implementation and model checkpoints. The complete research literature collection, manuscript-specific evaluation datasets and study result files are not included in this repository. Refer to the manuscript's Data Availability Statement for information on access to the supporting research data.

## Citation

If you use SpecExtra in your research, please cite:

**SpecExtra: Streamlining Multimodal Chemical Data Extraction from Scientific Literature.**

For citation information, see [CITATION.md](CITATION.md).

## License

See [LICENSE_NOTICE.md](LICENSE_NOTICE.md) for the current licensing status. Third-party checkpoints and dependencies may be subject to their own licenses.
