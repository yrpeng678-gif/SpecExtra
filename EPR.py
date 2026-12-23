"""Electron paramagnetic resonance: evidence-backed spectrum-specific metadata adapter."""
from spectroscopy_adapter_core import build_adapter

SPEC = {'spectrum_type': 'EPR', 'name': 'Electron paramagnetic resonance', 'peaks': 'g value, hyperfine coupling, radical assignment, spin state', 'conditions': 'microwave frequency, magnetic field, temperature, modulation amplitude, microwave power', 'caution': 'Do not calculate g or infer radicals/spin state from line shape alone.', 'fields': ['g_value', 'hyperfine_coupling', 'radical_assignment', 'spin_state', 'microwave_frequency', 'magnetic_field', 'modulation_amplitude', 'microwave_power']}
globals().update(build_adapter(SPEC))
