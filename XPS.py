"""X-ray photoelectron spectroscopy: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'XPS', 'name': 'X-ray photoelectron spectroscopy', 'peaks': 'binding energy, core level, oxidation state, spin orbit component, fitted component', 'conditions': 'X-ray source, calibration reference, pass energy, charge correction', 'caution': 'Do not infer oxidation state from peak position; distinguish survey, high-resolution, fit and background.', 'fields': ['binding_energy', 'core_level', 'oxidation_state', 'spin_orbit_component', 'fit_component', 'xray_source', 'calibration_reference', 'pass_energy', 'charge_correction']}
globals().update(build_adapter(SPEC))
