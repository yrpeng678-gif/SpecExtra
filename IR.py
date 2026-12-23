"""Infrared spectroscopy: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'IR', 'name': 'Infrared spectroscopy', 'peaks': 'wavenumber, vibration mode, functional group, band assignment', 'conditions': 'ATR or transmission, sample preparation, resolution, solvent', 'caution': 'Distinguish transmittance and absorbance; no functional-group assignment from frequency alone.', 'fields': ['wavenumber', 'vibration_mode', 'functional_group', 'band_assignment', 'measurement_mode', 'sample_preparation', 'resolution']}
globals().update(build_adapter(SPEC))
