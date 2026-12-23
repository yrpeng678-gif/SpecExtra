"""Circular dichroism: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'CD', 'name': 'Circular dichroism', 'peaks': 'Cotton effect, ellipticity, differential absorption, handedness assignment', 'conditions': 'wavelength, solvent, concentration, path length, temperature', 'caution': 'Do not infer absolute configuration or chirality from sign alone; preserve ellipticity and delta epsilon units.', 'fields': ['cotton_effect', 'ellipticity', 'differential_absorption', 'handedness_assignment', 'optical_path_length']}
globals().update(build_adapter(SPEC))
