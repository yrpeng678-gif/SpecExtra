"""Transient absorption: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'TRANSIENT_ABSORPTION', 'name': 'Transient absorption', 'peaks': 'ground-state bleach, excited-state absorption, stimulated emission, kinetic component', 'conditions': 'pump wavelength, probe wavelength, delay time, fluence, solvent, time resolution', 'caution': 'Positive or negative signals alone do not establish assignment; distinguish delay from wavelength and do not fit kinetics.', 'fields': ['pump_wavelength', 'probe_wavelength', 'delay_time', 'fluence', 'time_resolution', 'transient_assignment', 'kinetic_component', 'lifetime']}
globals().update(build_adapter(SPEC))
