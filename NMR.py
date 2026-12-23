"""Nuclear magnetic resonance: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'NMR', 'name': 'Nuclear magnetic resonance', 'peaks': 'chemical shift, multiplicity, coupling constant, integration, nucleus, peak assignment', 'conditions': 'nucleus, frequency, solvent, temperature, reference standard', 'caution': 'Do not infer molecular structure, integration or coupling; distinguish ppm from Hz and solvent/reference peaks.', 'fields': ['nucleus', 'frequency', 'reference_standard', 'chemical_shift', 'multiplicity', 'coupling_constant', 'integration', 'resonance_assignment']}
globals().update(build_adapter(SPEC))
