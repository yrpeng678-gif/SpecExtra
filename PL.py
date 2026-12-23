"""Photoluminescence: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'PL', 'name': 'Photoluminescence', 'peaks': 'emission maximum, excitation maximum, quantum yield, Stokes shift, emission assignment', 'conditions': 'excitation wavelength, solvent, temperature, concentration, atmosphere', 'caution': 'Distinguish excitation and emission; do not derive quantum yield or Stokes shift.', 'fields': ['excitation_wavelength', 'emission_maximum', 'excitation_maximum', 'quantum_yield', 'stokes_shift', 'emission_assignment', 'atmosphere']}
globals().update(build_adapter(SPEC))
