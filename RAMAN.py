"""Raman spectroscopy: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'RAMAN', 'name': 'Raman spectroscopy', 'peaks': 'Raman shift, vibration mode, band assignment, D band, G band, intensity ratio', 'conditions': 'laser wavelength, laser power, integration time, polarization, resolution', 'caution': 'Do not derive intensity ratios or infer defects or phase identity from bands alone.', 'fields': ['raman_shift', 'vibration_mode', 'band_assignment', 'd_band', 'g_band', 'intensity_ratio', 'laser_wavelength', 'laser_power', 'integration_time', 'polarization', 'resolution']}
globals().update(build_adapter(SPEC))
