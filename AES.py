"""Auger electron spectroscopy: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'AES', 'name': 'Auger electron spectroscopy', 'peaks': 'kinetic energy, Auger transition, elemental assignment, chemical state', 'conditions': 'electron beam energy, calibration, sputter conditions, acquisition mode', 'caution': 'Do not infer elemental concentrations or chemical states from signal shape; distinguish Auger from atomic emission spectroscopy.', 'fields': ['kinetic_energy', 'auger_transition', 'elemental_assignment', 'chemical_state', 'beam_energy', 'calibration_reference', 'sputter_conditions', 'acquisition_mode']}
globals().update(build_adapter(SPEC))
