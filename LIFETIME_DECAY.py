"""Lifetime decay: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'LIFETIME_DECAY', 'name': 'Lifetime decay', 'peaks': 'lifetime, decay component, amplitude, fitting model, average lifetime', 'conditions': 'excitation wavelength, detection wavelength, time unit, instrument response', 'caution': 'Do not fit decay or calculate mean lifetime; distinguish fitted, measured and instrument-response curves.', 'fields': ['lifetime', 'decay_component', 'amplitude', 'fitting_model', 'average_lifetime', 'excitation_wavelength', 'detection_wavelength', 'instrument_response']}
globals().update(build_adapter(SPEC))
