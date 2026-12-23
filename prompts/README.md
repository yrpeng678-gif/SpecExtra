# Prompts

The prompts are preserved in their original executable Python files, including
their original language and schema instructions. This avoids maintaining a
second potentially inconsistent copy.

| Purpose | Source location |
|---|---|
| Spectrum-type classification | `Step_3_Qwen_spectrum_type_classification.py` (`SYSTEM_PROMPT`) |
| Visual spectral extraction | `Step_6_Spectrum_merged_extraction.py` (`VISION_SYSTEM_PROMPT`) |
| Mass spectra visual and chemical analysis | `MS.py` (including `VISION_PROMPT`, `LOCAL_FORMULA_RESOLUTION_PROMPT`, `LOCAL_REVIEW_PROMPT`, `SPECIAL_PROMPT`, `ALIAS_PROMPT`, `DISCOVERY_PROMPT`, `LIGAND_PROMPT`, `LIGAND_RETRY_PROMPT`) |
| PXRD analysis | `PXRD.py` (`VISION_PROMPT`, `LOCAL_PROMPT`, `FULL_PROMPT`) |
| Shared adapter prompts | `spectroscopy_adapter_core.py` and the corresponding spectrum adapter modules |
| Chemical evidence/restoration | `Step_7_Chemical_entity_evidence_retrieval.py`, `Step_8_Chemical_entity_and_ligand_restoration.py`, `thiol_ligand_resolver.py`, and relevant adapters |

The code contains the static templates and request construction logic; it does
not substitute for the exact composed inputs, model outputs, or provenance of
the manuscript runs. See `../logs/README.md`.
