"""Check local SpecExtra modules before any billable API call."""
from pathlib import Path
import importlib
import inspect
import sys

ROOT = Path(__file__).resolve().parent


def check_project():
    names = ['specextra_common', 'SpecExtra_framework', 'spectrum_adapters',
             'spectroscopy_adapter_core', 'Step_9_Spectrum_card_generation']
    for name in names:
        if not (ROOT / (name + '.py')).is_file():
            raise ImportError(f'Missing project file: {ROOT / (name + ".py")}. Extract the complete updated project.')
    common = importlib.import_module('specextra_common')
    if Path(common.__file__).resolve() != ROOT / 'specextra_common.py':
        raise ImportError(f'The common module was imported from the wrong directory: {common.__file__}')
    if not callable(getattr(common, 'resolve_batches', None)):
        raise ImportError(f'Incompatible common module version: {common.__file__} is missing resolve_batches. Do not mix files from different versions.')
    if 'normalize' not in inspect.signature(common.resolve_batches).parameters:
        raise ImportError('Incompatible resolve_batches interface (missing normalize parameter).')
    framework = importlib.import_module('SpecExtra_framework')
    registry = importlib.import_module('spectrum_adapters')
    renderer = importlib.import_module('Step_9_Spectrum_card_generation')
    for module in (framework, registry, renderer):
        if Path(module.__file__).resolve().parent != ROOT:
            raise ImportError(f'Module imported from the wrong directory: {module.__file__}')
    for name in ('run_single_paper', 'run_batch'):
        if not callable(getattr(framework, name, None)):
            raise ImportError(f'The main framework is missing {name}')
    for typ in common.TYPES:
        adapter = registry.get_adapter(typ)
        if Path(adapter.__file__).resolve().parent != ROOT:
            raise ImportError(f'Adapter imported from the wrong directory: {adapter.__file__}')
        renderer.card_renderer_version(adapter)
    print(f'[CHECK] Project interfaces OK: {len(common.TYPES)} spectrum adapters; {common.__file__}', flush=True)


if __name__ == '__main__':
    check_project()
    print('Python:', sys.executable)
    print('Note: this check does not call any API or validate the GPU, model weights, or actual document extraction performance.')
