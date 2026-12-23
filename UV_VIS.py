"""UV–vis absorption: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'UV_VIS', 'name': 'UV–vis absorption', 'peaks': 'absorption maximum, absorption edge, shoulder, electronic transition, extinction coefficient', 'conditions': 'wavelength, absorbance, solvent, concentration, optical path length, temperature', 'caution': 'Distinguish absorption from emission; do not compute band gap or molar absorptivity.', 'fields': ['absorption_maximum', 'absorption_edge', 'extinction_coefficient', 'electronic_transition', 'optical_path_length', 'band_gap']}
globals().update(build_adapter(SPEC))
