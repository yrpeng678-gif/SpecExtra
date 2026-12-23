"""Registry of spectrum-specific analysis policies. Register new adapters here."""
from importlib import import_module
from specextra_common import TYPES, require

ADAPTERS = {name: name for name in TYPES}


def get_adapter(spectrum_type):
    require(spectrum_type in TYPES, f'未知谱图类型：{spectrum_type}')
    require(spectrum_type in ADAPTERS,
            f'{spectrum_type} 尚未实现专用适配器；目前可分析：{list(ADAPTERS)}。'
            '不可使用 MS 规则代替其他谱图。')
    adapter = import_module(ADAPTERS[spectrum_type])
    require(adapter.SPECTRUM_TYPE == spectrum_type, 'Adapter type mismatch')
    for name in ('resolve_local', 'evidence_requests', 'retrieve_evidence',
                 'restore_fulltext', 'chemical_html'):
        require(callable(getattr(adapter, name, None)), f'{spectrum_type} 缺少接口 {name}')
    for name in ('ADAPTER_VERSION', 'EVIDENCE_GROUP', 'EVIDENCE_ID_PREFIX'):
        require(isinstance(getattr(adapter, name, None), str) and getattr(adapter, name),
                f'{spectrum_type} 缺少配置 {name}')
    return adapter


def workspace_adapter(entries, adapter=None):
    """A deep-analysis workspace must contain one spectrum type only."""
    types = {r['spectrum_type'] for r, _ in entries}
    require(len(types) <= 1, '深度分析工作区必须只包含一种谱图；请使用主程序按类型分组')
    if not types:
        return adapter
    typ = next(iter(types))
    adapter = adapter if adapter is not None else get_adapter(typ)
    require(adapter.SPECTRUM_TYPE == typ, 'Adapter/workspace spectrum type mismatch')
    return adapter
