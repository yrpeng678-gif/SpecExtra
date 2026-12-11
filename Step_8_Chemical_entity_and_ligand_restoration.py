"""Common Step 8: dispatch full-text restoration and enforce immutable observations.
The name is retained for compatibility; ligand restoration is NOT a universal step.
"""
from pathlib import Path
from specextra_common import iter_spectra, read_json, require, validate_preserved, LOCAL, FINAL
from spectrum_adapters import workspace_adapter


def run_stage8(spectra_root, evidence, streams, llm, overwrite=False, allow_inferred=False, *, adapter=None):
    root = Path(spectra_root)
    entries = list(iter_spectra(root))
    adapter = workspace_adapter(entries, adapter)
    if not entries:
        return 0
    require(adapter.EVIDENCE_GROUP in evidence, 'Step 7 evidence schema mismatch')
    options = {'allow_inferred': allow_inferred} if adapter.SPECTRUM_TYPE == 'MS' else {}
    processed = adapter.restore_fulltext(root, evidence, streams, llm, overwrite=overwrite, **options)
    require(processed == len(entries), 'Step 8 result count mismatch')
    for row, folder in entries:
        old = read_json(folder / LOCAL)
        final = read_json(folder / FINAL)
        require(final['spectrum_type'] == row['spectrum_type'], 'Final spectrum type mismatch')
        validate_preserved(old, final)
    require((root / 'chemical_resolution.json').is_file(), 'Missing paper-level chemical_resolution.json')
    return processed
