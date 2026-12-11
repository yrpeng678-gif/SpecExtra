"""SpecExtra shared single-paper/batch framework with spectrum-specific adapters."""
from pathlib import Path
import os
from release_config import PROJECT_ROOT
import argparse
import csv
import json
import math
from datetime import datetime
from uuid import uuid4
import re
import shutil
import time
from urllib.parse import urlsplit
from spectrum_adapters import get_adapter
from specextra_common import (require, ROOT_NAME, digest, VERSION, read_json,
                              write_json, LLM, TYPES, MANIFEST, FINAL, iter_spectra)

# ======================= USER CONFIG =======================
PDF_PATH = os.getenv("SPECEXTRA_PDF_PATH", "")
PDF_DIR = os.getenv("SPECEXTRA_PDF_DIR", "")
OUTPUT_ROOT = os.getenv("SPECEXTRA_OUTPUT_ROOT", str(PROJECT_ROOT / "outputs"))
RECURSIVE = False
TARGET_SPECTRUM_TYPES = ['PXRD'] # 可选多个已注册类型；ALL 要求13种均已实现适配器
START_STEP = 0                 # 0=自动恢复；1..5=预处理；6..9=指定分析步骤
OVERWRITE = False              # True=重跑所选类型的深度分析，不重跑公共预处理
LAYOUT_MODEL_PATH = os.getenv("SPECEXTRA_LAYOUT_MODEL", "")
FIGURE_CLASSIFIER_MODEL_PATH = os.getenv("SPECEXTRA_CLASSIFIER_MODEL", str(PROJECT_ROOT / "models" / "class.pt"))
SPECTRA_SEGMENTATION_MODEL_PATH = os.getenv("SPECEXTRA_SEGMENTATION_MODEL", str(PROJECT_ROOT / "models" / "spectra_segmentation_best.pt"))
# Step 3：阿里云百炼（云端多模态谱图分类）
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
CLASSIFICATION_MODEL = os.getenv("SPECEXTRA_CLASSIFICATION_MODEL", "qwen3.8-flash")
# Step 6–8：仍使用 MetaChat，不与百炼混用密钥。
METACHAT_API_KEY = os.getenv("METACHAT_API_KEY", "")
METACHAT_BASE_URL = os.getenv("METACHAT_BASE_URL", "https://llm-api.mmchat.xyz/v1")
VISUAL_CHEMICAL_MODEL = os.getenv("SPECEXTRA_CHEMICAL_MODEL", "gpt-4o")
ANALYSIS_MAX_TOKENS = 16000
ANALYSIS_TIMEOUT = 180
DEVICE = os.getenv("SPECEXTRA_DEVICE", "0")
CONTEXT_CHARS = 500
ALLOW_INFERRED_LIGANDS = False  # MS 专用旧参数；仅用于 MS 适配器
# MetaChat 实际账户单价（元 / 100万 tokens），未知时保留 None，不虚构费用。
INPUT_PRICE_CNY_PER_MTOK = None
OUTPUT_PRICE_CNY_PER_MTOK = None
# ===========================================================

ANALYSIS_DIR = '_TYPE_ANALYSIS'
STATE_NAME = '_PIPELINE_STATE.json'
RESULT_NAME = 'SpecExtra_result.json'
INDEX_NAME = 'SpecExtra_analysis_index.json'


def norm(value):
    return ''.join(c for c in str(value).casefold() if c.isalnum())


def select_types(values):
    if isinstance(values, str):
        values = [values]
    values = list(values)
    mapping = {norm(t): t for t in TYPES}
    require(len(mapping) == len(TYPES), 'TYPES 规范化后有重名，无法可靠分类')
    require(bool(values), '至少指定一种谱图类型')
    if any(norm(v) == 'all' for v in values):
        require(len(values) == 1, 'ALL 不应与其他类型混用')
        return list(TYPES)
    selected = []
    for value in values:
        require(norm(value) in mapping, f'未知谱图类型 {value!r}；可选：{list(TYPES)}')
        t = mapping[norm(value)]
        if t not in selected:
            selected.append(t)
    return selected


def type_dir_name(t):
    # 防止特殊字符破坏 Windows 路径；规范化后的类型保持唯一。
    return norm(t).upper()


def validate_api(key, url, model_name, provider):
    require(bool(key and key.strip()), f'请填写 {provider}_API_KEY')
    require(key.strip() not in ('填写重新生成的API_KEY', '填写你的百炼API_KEY', 'sk-xxx'),
            f'请填写有效的 {provider} API Key')
    parsed = urlsplit((url or '').strip())
    require(parsed.scheme in ('http', 'https') and bool(parsed.netloc),
            f'请填写有效的 {provider}_BASE_URL')
    require(not parsed.path.rstrip('/').endswith('/chat/completions'),
            f'{provider}_BASE_URL 不应包含 /chat/completions')
    require(bool(model_name and model_name.strip()), f'请填写 {provider} 模型名称')


def validate_dashscope(key, url, model_name):
    """Validate the provider and endpoint before sending a Bailian API key."""
    validate_api(key, url, model_name, 'DASHSCOPE')
    parsed = urlsplit(url.strip().rstrip('/'))
    host = (parsed.hostname or '').lower()
    official = host in {'dashscope.aliyuncs.com', 'dashscope-intl.aliyuncs.com',
                        'dashscope-us.aliyuncs.com', 'cn-hongkong.dashscope.aliyuncs.com'} or host.endswith('.maas.aliyuncs.com')
    require(parsed.scheme == 'https' and official and not parsed.username and not parsed.password
            and not parsed.query and not parsed.fragment and parsed.path == '/compatible-mode/v1',
            'DASHSCOPE_BASE_URL 必须是百炼官方 HTTPS OpenAI 兼容地址，以 /compatible-mode/v1 结尾')


def empty_manifest(spectra):
    spectra.mkdir(parents=True, exist_ok=True)
    write_json(spectra / MANIFEST, {'schema_version': VERSION,
               'counts': dict.fromkeys(TYPES, 0), 'total': 0,
               'spectra': [], 'warnings': []})


def preprocess(pdf, root, pdf_hash, *, start_step, layout_model,
               classifier_model, segmentation_model, dashscope_api_key,
               dashscope_base_url, classification_model, device, metrics=None):
    """仅负责公共 Step 1-5；不根据 TARGET_SPECTRUM_TYPES 删除谱图。"""
    marker, spectra = root / STATE_NAME, root / ROOT_NAME
    metrics = metrics if metrics is not None else {}
    step_times = metrics.setdefault("post_classification_step_seconds", {})
    state = read_json(marker) if marker.is_file() else None
    if state is not None:
        require(state['pdf_hash'] == pdf_hash, '恢复运行时 PDF 已改变')
        require(state['schema_version'] == VERSION, '运行状态版本不兼容')
    if state is not None:
        old_signature = state.get('classification_signature')
        new_signature = [dashscope_base_url.strip().rstrip('/'), classification_model.strip()]
        if (old_signature and old_signature != new_signature and
                (state.get('completed_step', 0) >= 5 or
                 (start_step == 0 and state.get('completed_step', 0) >= 3) or
                 start_step >= 4)):
            print('[WARNING] 已有分类结果将被复用；本篇不会重新调用新分类模型。'
                  '如需使用 qwen3.8-flash 重新分类，请使用新的输出目录。')
    if state is not None and start_step == 0:
        if state.get('status') in ('NO_FIGURES', 'NO_TARGET_SPECTRA'):
            # 兼容旧主程序的提前结束状态。
            if state.get('completed_step', 0) < 5:
                if not (spectra / MANIFEST).is_file():
                    empty_manifest(spectra)
                require(read_json(spectra / MANIFEST)['total'] == 0,
                        '提前结束状态与谱图清单不一致')
                return state, False
    if state is not None and state.get('completed_step', 0) >= 5:
        require(start_step == 0 or start_step >= 6,
                '公共预处理已经完成；若要重做 Step 1-5，请使用新的输出目录')
        require((spectra / MANIFEST).is_file(), '公共谱图清单缺失，不能自动恢复')
        print('[REUSE] Step 1-5 已完成，直接复用全部谱图')
        return state, False
    if start_step >= 6:
        require(False, 'Step 1-5 尚未完成，不能直接运行 Step 6-9')
    if start_step == 0:
        start_step = state.get('completed_step', 0) + 1 if state else 1
    if start_step == 1 and state is None:
        require(not root.exists() or (root.is_dir() and not any(root.iterdir())),
                '输出目录非空但没有运行状态，请使用新目录')
        root.mkdir(parents=True, exist_ok=True)
        state = {'schema_version': VERSION, 'pdf': str(pdf), 'pdf_hash': pdf_hash,
                 'completed_step': 0, 'steps': {}}
    else:
        require(state is not None, '没有前置步骤的运行状态')
        require(state['completed_step'] >= start_step - 1, '前置步骤尚未完成')
        state['completed_step'] = start_step - 1
        state['steps'] = {k: v for k, v in state['steps'].items() if int(k) < start_step}
    for field in ('failed_step', 'error_type', 'error'):
        state.pop(field, None)
    state['status'] = 'RUNNING'
    write_json(marker, state)
    current = start_step

    def finish(step, details=None):
        state['completed_step'] = step
        state['steps'][str(step)] = details or {}
        write_json(marker, state)

    def done(status):
        state.pop('wall_seconds', None)  # old preclassification-inclusive timing
        state.update(status=status, total_spectra=read_json(spectra / MANIFEST)['total'],
                     post_classification_step_seconds_this_run=dict(step_times))
        write_json(marker, state)
        return state, True

    try:
        if start_step <= 1:
            current = 1
            from Step_1_Figure_caption_extraction_and_matching import extract_figure_caption_pairs
            pairs = extract_figure_caption_pairs(pdf, root, model_path=layout_model or None,
                                                 clear_output=False)
            finish(1, {'figure_count': len(pairs)})
            if not pairs:
                empty_manifest(spectra)
                return done('NO_FIGURES')
        if start_step <= 2:
            current = 2
            from Step_2_Classification_Split import run_stage2
            results = run_stage2(root, classifier_model, segmentation_model,
                                 device=int(device) if str(device).isdigit() else device)
            finish(2, {'figure_count': len(results)})
        if start_step <= 3:
            current = 3
            from Step_3_Qwen_spectrum_type_classification import run_stage3
            validate_dashscope(dashscope_api_key, dashscope_base_url, classification_model)
            signature = [dashscope_base_url.strip().rstrip('/'), classification_model.strip()]
            refresh = state.get('classification_signature') != signature
            results = run_stage3(root, api_key=dashscope_api_key.strip(), base_url=signature[0],
                                 model_name=signature[1], overwrite=refresh)
            state['classification_signature'] = signature
            finish(3, {'image_count': sum(len(x) for x in results.values())})
            if not any(t in TYPES for x in results.values() for t in x.values()):
                empty_manifest(spectra)
                return done('NO_TARGET_SPECTRA')
        if start_step <= 4:
            current = 4
            phase_t0 = time.monotonic()
            try:
                from Step_4_Related_body_text_extraction import run_stage4
                run_stage4(pdf, root, context_chars=CONTEXT_CHARS)
                finish(4)
            finally:
                step_times['4'] = time.monotonic() - phase_t0
        if start_step <= 5:
            current = 5
            phase_t0 = time.monotonic()
            try:
                from Step_5_Spectrum_materialization import run_stage5
                result = run_stage5(root)
                finish(5, {'total': result['total'], 'counts': result['counts']})
            finally:
                step_times['5'] = time.monotonic() - phase_t0
        return done('PREPROCESSED' if read_json(spectra / MANIFEST)['total'] else 'NO_TARGET_SPECTRA')
    except (Exception, KeyboardInterrupt) as exc:
        state.pop('wall_seconds', None)
        state.update(status='FAILED', failed_step=current, error_type=type(exc).__name__,
                     error=str(exc), post_classification_step_seconds_this_run=dict(step_times))
        write_json(marker, state)
        raise


def spectrum_groups(spectra, manifest):
    """从现有清单读取类型；使用真实 iter_spectra 定位目录，无法确认则报错。"""
    mapping = {norm(t): t for t in TYPES}
    groups = {t: [] for t in TYPES}
    entries = list(iter_spectra(spectra))
    require(len(entries) == manifest['total'] == len(manifest['spectra']), '谱图清单数量不一致')
    unmatched = list(manifest['spectra'])
    seen = set()
    for row, folder in entries:
        require(isinstance(row, dict) and row in unmatched, 'iter_spectra 返回了未知清单条目')
        unmatched.remove(row)
        folder = Path(folder).resolve()
        require(folder.is_dir() and spectra.resolve() in folder.parents,
                f'谱图目录缺失或不在公共谱图库内：{folder}')
        rel = folder.relative_to(spectra.resolve())
        require(rel not in seen, f'重复谱图目录：{rel}')
        seen.add(rel)
        candidates = set()
        for key in ('type', 'spectrum_type', 'spectra_type', 'category', 'label', 'class',
                    'spectrum_category', 'spectrum_class', 'spectral_type'):
            value = row.get(key)
            if isinstance(value, str) and norm(value) in mapping:
                candidates.add(mapping[norm(value)])
        if not candidates:
            # 兼容 MS/MS_001、UV_vis/UV_vis_001 等目录结构。
            for part in rel.parts:
                part = re.sub(r'[_\- ]\d+$', '', part)
                if norm(part) in mapping:
                    candidates.add(mapping[norm(part)])
        require(len(candidates) == 1, f'无法唯一确认谱图类型：{rel}；请检查 MANIFEST 字段')
        groups[candidates.pop()].append((row, rel))
    for t, rows in groups.items():
        expected = manifest['counts'].get(t, 0)
        require(len(rows) == expected, f'{t} 清单数量不一致：实际 {len(rows)}，记录 {expected}')
    return groups


def remap_paths(value, source, destination):
    """保持相对路径；将清单中指向公共谱图库的绝对路径改到独立工作区。"""
    if isinstance(value, dict):
        return {k: remap_paths(v, source, destination) for k, v in value.items()}
    if isinstance(value, list):
        return [remap_paths(v, source, destination) for v in value]
    if isinstance(value, str):
        try:
            p = Path(value)
            if p.is_absolute():
                rel = p.relative_to(source)
                return str(destination / rel)
        except (ValueError, OSError):
            pass
    return value


def prepare_type_workspace(root, spectra, manifest, t, entries, pdf_hash, manifest_hash):
    """公共清单永远不改写；每类谱图拥有独立清单及化学分析结果。"""
    work = root / ANALYSIS_DIR / type_dir_name(t)
    local = work / ROOT_NAME
    marker = work / STATE_NAME
    source_signature = [pdf_hash, manifest_hash, t]
    if marker.is_file():
        state = read_json(marker)
        require(state['schema_version'] == VERSION, f'{t} 分析状态版本不兼容')
        require(state['source_signature'] == source_signature,
                f'{t} 的公共清单已改变，请备份该类型工作区后重新分析')
    else:
        require(not work.exists() or (work.is_dir() and not any(work.iterdir())),
                f'存在不完整的类型工作区：{work}；请备份或移走后重试')
        local.mkdir(parents=True, exist_ok=True)
        for _, rel in entries:
            dst = local / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(spectra / rel, dst)
        filtered = dict(manifest)
        filtered['spectra'] = [remap_paths(row, spectra.resolve(), local.resolve()) for row, _ in entries]
        filtered['counts'] = {name: len(entries) if name == t else 0 for name in TYPES}
        filtered['total'] = len(entries)
        write_json(local / MANIFEST, filtered)
        state = {'schema_version': VERSION, 'source_signature': source_signature,
                 'spectrum_type': t, 'completed_step': 5, 'steps': {},
                 'status': 'READY', 'force_refresh': True}
        write_json(marker, state)
    # 防止未知清单格式、绝对路径等导致子模块越过类型工作区。
    filtered = read_json(local / MANIFEST)
    expected_paths = {(local / rel).resolve() for _, rel in entries}
    actual = list(iter_spectra(local))
    require(filtered['total'] == len(entries) == len(actual), '类型工作区谱图数量异常')
    expected_rows = [remap_paths(row, spectra.resolve(), local.resolve()) for row, _ in entries]
    require(filtered['spectra'] == expected_rows, '类型工作区清单内容异常')
    require({Path(folder).resolve() for _, folder in actual} == expected_paths,
            '类型工作区路径不匹配，已停止，未调用云端模型')
    require(filtered['counts'] == {name: len(entries) if name == t else 0 for name in TYPES},
            '类型工作区类别计数异常')
    return work, local, state


def analyze_type(pdf, root, spectra, manifest, t, entries, pdf_hash, manifest_hash,
                 *, start_step, overwrite, metachat_api_key, metachat_base_url,
                 model, allow_inferred, metrics=None, max_tokens=ANALYSIS_MAX_TOKENS,
                 timeout=ANALYSIS_TIMEOUT):
    adapter = get_adapter(t)
    if t == 'PXRD':
        from Step_9_Spectrum_card_generation import card_renderer_version, cards_current
        card_renderer_version(adapter)  # fail before spending any Step 6–8 tokens
    work, local, state = prepare_type_workspace(root, spectra, manifest, t, entries,
                                                pdf_hash, manifest_hash)
    marker = work / STATE_NAME
    llm_signature = LLM.make_signature(metachat_base_url, model, max_tokens)
    signature = [llm_signature, bool(allow_inferred) if t == 'MS' else False]
    legacy_signature = [llm_signature[1], llm_signature[2], bool(allow_inferred)]
    # Original single-paper and batch scripts stored different signatures.
    same_model = (state.get('analysis_signature') == signature or
                  (max_tokens == 16000 and state.get('metachat_signature') == legacy_signature))
    adapter_changed = state.get('adapter_version', adapter.ADAPTER_VERSION if t == 'MS' else None) != adapter.ADAPTER_VERSION
    changed = not same_model or adapter_changed
    if start_step <= 5:
        if overwrite or changed:
            first = 6
        elif state['completed_step'] >= 9 and state.get('status') == 'COMPLETED':
            require((work / RESULT_NAME).is_file(), f'{t} 已完成但结果文件缺失')
            if t == 'PXRD' and not cards_current(work, adapter):
                from Step_9_Spectrum_card_generation import run_stage9
                print('[STEP 9][REFRESH] PXRD 旧版或缺失卡片，仅重新渲染 HTML，不调用大模型')
                result9 = run_stage9(work, source_pdf=pdf.name, adapter=adapter)
                require(cards_current(work, adapter), 'PXRD 专用卡片生成后校验失败')
                state['steps']['9'] = result9
                write_json(marker, state)
            print(f'[SKIP] {t} 已完成深度分析')
            return {'status': 'SKIPPED_COMPLETED', 'total': len(entries), 'tokens': 0,
                    'result': str(work / RESULT_NAME)}
        else:
            first = min(9, max(6, state['completed_step'] + 1))
    else:
        first = start_step
    if changed:
        require(first == 6, '模型或适配器配置已改变，请从 Step 6 重新分析该类型')
    require(state['completed_step'] >= first - 1, f'{t} 前置分析步骤未完成')
    if metrics is not None:
        metrics['first_analysis_step'] = first
    state['completed_step'] = first - 1
    state['steps'] = {k: v for k, v in state['steps'].items() if int(k) < first}
    for field in ('failed_step', 'error_type', 'error'):
        state.pop(field, None)
    # 新工作区/模型变化/明确重跑时，不复用复制来的旧化学分析缓存。
    refresh = bool(overwrite or adapter_changed or
                   (state.get('force_refresh', False) and state.get('adapter_version') is not None))
    # Model/input changes are already in cache keys; interrupted MS calls may reuse validated caches.
    state.pop('metachat_signature', None)
    state.update(status='RUNNING', analysis_signature=signature, adapter_version=adapter.ADAPTER_VERSION, force_refresh=refresh,
                 step6_8_api_calls_this_run=[], step6_8_reported_tokens_this_run=0)
    write_json(marker, state)
    llm = None
    t0 = time.monotonic()
    current = first

    def get_llm():
        nonlocal llm
        if llm is None:
            validate_api(metachat_api_key, metachat_base_url, model, 'METACHAT')
            llm = LLM(metachat_api_key.strip(), llm_signature[1], llm_signature[2], timeout=timeout, max_tokens=max_tokens)
        return llm

    def save_usage():
        calls = llm.calls if llm is not None else []
        if metrics is not None:
            metrics.update(token_usage(calls))
        usage = token_usage(calls)
        state['step6_8_api_calls_this_run'] = calls
        state['step6_8_llm_seconds_this_run'] = usage['llm_seconds']
        state['step6_8_calls_missing_timing_this_run'] = usage['calls_missing_timing']
        state['step6_8_reported_tokens_this_run'] = usage['input_tokens'] + usage['output_tokens']
        state['wall_seconds'] = round(time.monotonic() - t0, 2)

    def finish(step, details=None):
        state['completed_step'] = step
        state['steps'][str(step)] = details or {}
        save_usage()
        write_json(marker, state)

    try:
        print(f'[ANALYSIS] {t} | {len(entries)} 张 | Step {first}-9')
        if first <= 6:
            current = 6
            from Step_6_Spectrum_merged_extraction import run_stage6
            finish(6, {'spectra': run_stage6(local, get_llm(), refresh, adapter=adapter)})
        if first <= 8:
            from Step_7_Chemical_entity_evidence_retrieval import run_stage7, document_streams
            if first <= 7:
                current = 7
                evidence, streams = run_stage7(local, pdf, adapter=adapter)
                finish(7, {'unique_evidence_groups': len(evidence[adapter.EVIDENCE_GROUP])})
            else:
                current = 8
                evidence = read_json(local / 'chemical_evidence.json')
                streams = document_streams(pdf)
            current = 8
            from Step_8_Chemical_entity_and_ligand_restoration import run_stage8
            processed = run_stage8(local, evidence, streams, get_llm(), refresh, allow_inferred, adapter=adapter)
            records = [{'source': row, **read_json(folder / FINAL)} for row, folder in iter_spectra(local)]
            require(len(records) == len(entries), '最终谱图结果数量不一致')
            write_json(work / RESULT_NAME, {'schema_version': VERSION, 'source_pdf': pdf.name,
                       'counts': read_json(local / MANIFEST)['counts'],
                       'chemical_entities': read_json(local / 'chemical_resolution.json'),
                       'spectra': records})
            state['force_refresh'] = False
            finish(8, {'spectra': processed})
        current = 9
        from Step_9_Spectrum_card_generation import run_stage9
        finish(9, run_stage9(work, source_pdf=pdf.name, adapter=adapter))
        state.update(status='COMPLETED', total_spectra=len(entries))
        save_usage()
        write_json(marker, state)
        return {'status': 'COMPLETED', 'total': len(entries),
                'tokens': state['step6_8_reported_tokens_this_run'],
                'result': str(work / RESULT_NAME)}
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status='FAILED', failed_step=current, error_type=type(exc).__name__, error=str(exc))
        save_usage()
        write_json(marker, state)
        raise


def run_single_paper(pdf_path, output_root=None, *, layout_model=None,
                     classifier_model=FIGURE_CLASSIFIER_MODEL_PATH,
                     segmentation_model=SPECTRA_SEGMENTATION_MODEL_PATH,
                     dashscope_api_key=DASHSCOPE_API_KEY, dashscope_base_url=DASHSCOPE_BASE_URL,
                     metachat_api_key=METACHAT_API_KEY, metachat_base_url=METACHAT_BASE_URL,
                     classification_model=CLASSIFICATION_MODEL, model=VISUAL_CHEMICAL_MODEL,
                     device=DEVICE, start_step=START_STEP, overwrite=OVERWRITE,
                     allow_inferred=ALLOW_INFERRED_LIGANDS, target_types=TARGET_SPECTRUM_TYPES,
                     _metrics=None, max_tokens=ANALYSIS_MAX_TOKENS, timeout=ANALYSIS_TIMEOUT):
    metrics = _metrics if _metrics is not None else {}
    metrics.setdefault("type_metrics", {})
    require(type(start_step) is int and 0 <= start_step <= 9, 'start_step 必须为 0..9')
    selected = select_types(target_types)
    for typ in selected:
        get_adapter(typ)  # Fail before expensive processing if task adaptation is missing.
    pdf = Path(pdf_path).expanduser().resolve()
    require(pdf.is_file() and pdf.suffix.lower() == '.pdf', f'PDF 不存在：{pdf}')
    root = Path(output_root).expanduser().resolve() if output_root else pdf.parent / (pdf.stem + '_SpecExtra13')
    require(root != pdf and root not in pdf.parents, '输出目录不得为 PDF 或其上级目录')
    require(root not in (Path.cwd().resolve(), Path(__file__).resolve().parent), '不能使用代码目录作为输出目录')
    spectra = root / ROOT_NAME
    pdf_hash = digest(pdf.read_bytes())
    pre_state, ran = preprocess(pdf, root, pdf_hash, start_step=start_step,
                               layout_model=layout_model, classifier_model=classifier_model,
                               segmentation_model=segmentation_model, dashscope_api_key=dashscope_api_key,
                               dashscope_base_url=dashscope_base_url, classification_model=classification_model,
                               device=device, metrics=metrics)
    metrics["preprocessing_ran"] = ran
    manifest_path = spectra / MANIFEST
    manifest = read_json(manifest_path)
    manifest_hash = digest(manifest_path.read_bytes())
    groups = spectrum_groups(spectra, manifest) if manifest['total'] else {t: [] for t in TYPES}
    metrics.update(total_spectra=manifest["total"], counts=manifest["counts"],
                   selected_spectra=sum(len(groups[t]) for t in selected))
    results = {}
    failures = []
    for t in selected:
        detail = {**token_usage([]), "status": "NOT_STARTED", "total": len(groups[t]), "analysis_seconds": 0.0}
        metrics["type_metrics"][t] = detail
        if not groups[t]:
            print(f'[NO_SELECTED_SPECTRA] {t}：0 张；其他谱图继续保留')
            results[t] = {'status': 'NO_SELECTED_SPECTRA', 'total': 0, 'tokens': 0}
            detail['status'] = 'NO_SELECTED_SPECTRA'
            continue
        phase_t0 = time.monotonic()
        detail['status'] = 'RUNNING'
        try:
            results[t] = analyze_type(pdf, root, spectra, manifest, t, groups[t], pdf_hash, manifest_hash,
                                      start_step=start_step, overwrite=overwrite,
                                      metachat_api_key=metachat_api_key, metachat_base_url=metachat_base_url,
                                      model=model, allow_inferred=allow_inferred, metrics=detail, max_tokens=max_tokens, timeout=timeout)
            detail["status"] = results[t]["status"]
        except KeyboardInterrupt:
            detail["status"] = "INTERRUPTED"
            raise
        except Exception as exc:
            failures.append(t)
            detail['status'] = 'FAILED'
            results[t] = {'status': 'FAILED', 'total': len(groups[t]),
                          'tokens': detail['input_tokens'] + detail['output_tokens'], 'error': str(exc)}
            print(f'[FAILED] {t}: {type(exc).__name__}: {exc}')
        finally:
            detail['analysis_seconds'] = (0.0 if detail['status'] == 'SKIPPED_COMPLETED'
                                          else time.monotonic() - phase_t0)
    # 独立索引：记录此前完成的类型，但不混合不同类型的 chemical_entities。
    index = {}
    for t in TYPES:
        work = root / ANALYSIS_DIR / type_dir_name(t)
        marker = work / STATE_NAME
        if not marker.is_file():
            continue
        s = read_json(marker)
        valid = (s.get('source_signature') == [pdf_hash, manifest_hash, t]
                 and s.get('schema_version') == VERSION)
        complete = valid and s.get('status') == 'COMPLETED' and (work / RESULT_NAME).is_file()
        index[t] = {'status': s.get('status') if valid else 'STALE', 'total': len(groups[t]),
                    'result': (work / RESULT_NAME).relative_to(root).as_posix() if complete else None}
    write_json(root / INDEX_NAME, {'schema_version': VERSION, 'source_pdf': pdf.name,
               'counts': manifest['counts'], 'total_spectra': manifest['total'], 'analysis': index})
    status = ('FAILED' if failures else 'NO_SELECTED_SPECTRA' if not any(groups[t] for t in selected)
              else 'SKIPPED_COMPLETED' if not ran and all(v['status'] in ('SKIPPED_COMPLETED', 'NO_SELECTED_SPECTRA') for v in results.values())
              else 'COMPLETED')
    summary = {'pdf': str(pdf), 'output': str(root), 'status': status,
               'preprocessing_status': pre_state['status'], 'preprocessing_ran': ran,
               'total_spectra': manifest['total'], 'selected_spectra': sum(len(groups[t]) for t in selected),
               'counts': manifest['counts'], 'selected_results': results,
               'metrics': metrics}
    print(f'[FINISHED] {status} | {pdf.name} | 全部 {summary["total_spectra"]} 张，所选 {summary["selected_spectra"]} 张')
    return summary


def token_usage(calls):
    """Count current-run LLM attempt times (including retries/backoff), not server-only latency."""
    result = dict(api_calls=0, input_tokens=0, output_tokens=0,
                  calls_missing_usage=0, llm_seconds=0.0, calls_missing_timing=0)
    for call in calls:
        result['api_calls'] += 1
        seconds = call.get('seconds')
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds) and seconds >= 0:
            result['llm_seconds'] += seconds
        else:
            result['calls_missing_timing'] += 1
        missing = False
        for source, dest in [('prompt_tokens', 'input_tokens'),
                             ('completion_tokens', 'output_tokens')]:
            value = call.get(source)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                result[dest] += value
            else:
                missing = True
        result['calls_missing_usage'] += int(missing)
    return result


def validate_prices(input_price, output_price):
    for price in (input_price, output_price):
        require(price is None or (math.isfinite(price) and price >= 0),
                'Token 单价必须为非负有限数字或 None')


def estimate_cost(row, input_price, output_price):
    """CNY. A flat-rate estimate, never a verified provider charge."""
    if row['api_calls'] == 0:
        return 0.0
    if row['calls_missing_usage'] or input_price is None or output_price is None:
        return None
    return (row['input_tokens'] * input_price +
            row['output_tokens'] * output_price) / 1_000_000


def paper_statistics(result, metrics, input_price, output_price):
    """Paper/type aggregates; do not attribute shared ligand costs to individual peaks."""
    by_type = metrics.get('type_metrics', {})
    details = list(by_type.values())
    step_times = metrics.get('post_classification_step_seconds', {})
    step4 = step_times.get('4', 0.0)
    step5 = step_times.get('5', 0.0)
    analysis = sum(d['analysis_seconds'] for d in details)
    row = dict(pdf=result['pdf'], status=result['status'], error=result.get('error', ''),
               step4_seconds=step4, step5_seconds=step5,
               analysis_seconds=analysis,
               post_classification_seconds=step4 + step5 + analysis,
               preprocessing_ran=metrics.get('preprocessing_ran'),
               total_spectra=metrics.get('total_spectra'),
               selected_spectra=metrics.get('selected_spectra'),
               completed_spectra=sum(d['total'] for d in details if d['status']=='COMPLETED'),
               reused_spectra=sum(d['total'] for d in details if d['status']=='SKIPPED_COMPLETED'),
               failed_selected_spectra=sum(d['total'] for d in details if d['status'] in ('FAILED','INTERRUPTED')))
    for key in ('api_calls', 'input_tokens', 'output_tokens', 'calls_missing_usage',
                'llm_seconds', 'calls_missing_timing'):
        row[key] = sum(d.get(key, 0) for d in details)
    row['total_tokens'] = row['input_tokens'] + row['output_tokens']
    row['estimated_cost_cny'] = estimate_cost(row, input_price, output_price)
    for t in TYPES:
        row['count_' + type_dir_name(t)] = metrics.get('counts', {}).get(t)

    for typ in TYPES:
        key = type_dir_name(typ).lower()
        d = by_type.get(typ, {})
        completed = d.get('total', 0) if d.get('status') == 'COMPLETED' else 0
        row[f'{key}_status'] = d.get('status', 'NOT_STARTED')
        row[f'{key}_completed_spectra'] = completed
        row[f'{key}_reused_spectra'] = d.get('total', 0) if d.get('status') == 'SKIPPED_COMPLETED' else 0
        row[f'{key}_failed_spectra'] = d.get('total', 0) if d.get('status') in ('FAILED', 'INTERRUPTED') else 0
        row[f'{key}_first_analysis_step'] = d.get('first_analysis_step')
        row[f'{key}_analysis_seconds'] = d.get('analysis_seconds', 0.0)
        row[f'{key}_llm_seconds'] = d.get('llm_seconds', 0.0)
        row[f'{key}_calls_missing_timing'] = d.get('calls_missing_timing', 0)
        # Shared Step 4-5 cannot be attributed solely to one type when multiple types run.
        only_type = not any(t != typ and other['total'] and other['status'] not in
                          ('NOT_STARTED','NO_SELECTED_SPECTRA','SKIPPED_COMPLETED')
                          for t, other in by_type.items())
        eligible = bool(completed and result['status'] == 'COMPLETED' and only_type)
        row[f'{key}_timing_spectra'] = completed if eligible else 0
        row[f'{key}_post_classification_seconds'] = row['post_classification_seconds'] if eligible else None
        row[f'avg_post_classification_seconds_per_{key}'] = safe_div(row[f'{key}_post_classification_seconds'], row[f'{key}_timing_spectra'])
        row[f'avg_analysis_seconds_per_{key}'] = safe_div(row[f'{key}_analysis_seconds'], completed)
        row[f'avg_llm_seconds_per_{key}'] = safe_div(row[f'{key}_llm_seconds'] if not row[f'{key}_calls_missing_timing'] else None, completed)
        # Full Step 4-9 executed in this run; module-level caches may still be used.
        row[f'{key}_full_steps_this_run'] = bool(eligible and '4' in step_times and '5' in step_times
                                            and row[f'{key}_first_analysis_step'] == 6)
        # Per-type analysis and API usage remain available for multi-type runs.
        for field in ('api_calls','input_tokens','output_tokens','calls_missing_usage'):
            row[f'{key}_{field}'] = d.get(field, 0)
        row[f'{key}_estimated_cost_cny'] = estimate_cost(d, input_price, output_price) if d else 0.0
    return row


def safe_div(n, d):
    return n / d if n is not None and d else None


def atomic_json(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def batch_totals(stats, input_price, output_price):
    total = dict(attempted_papers=len(stats),
                 completed_papers=sum(r['status']=='COMPLETED' for r in stats),
                 reused_papers=sum(r['status']=='SKIPPED_COMPLETED' for r in stats),
                 no_selected_papers=sum(r['status']=='NO_SELECTED_SPECTRA' for r in stats),
                 failed_papers=sum(r['status']=='FAILED' for r in stats),
                 interrupted_papers=sum(r['status']=='INTERRUPTED' for r in stats),
                 papers_with_known_counts=sum(r['total_spectra'] is not None for r in stats))
    for key in ('step4_seconds','step5_seconds','analysis_seconds','post_classification_seconds',
                'total_spectra','selected_spectra','completed_spectra','reused_spectra',
                'failed_selected_spectra','api_calls','input_tokens','output_tokens','total_tokens',
                'calls_missing_usage','llm_seconds','calls_missing_timing'):
        total[key] = sum(r[key] for r in stats if r[key] is not None)
    total['counts_by_type'] = {t: sum(r['count_'+type_dir_name(t)] or 0 for r in stats) for t in TYPES}
    total['estimated_cost_cny'] = estimate_cost(total, input_price, output_price)
    total['known_papers_estimated_cost_cny'] = sum(r['estimated_cost_cny'] for r in stats if r['estimated_cost_cny'] is not None)
    total['papers_with_unknown_cost'] = sum(r['estimated_cost_cny'] is None for r in stats)
    total['avg_estimated_cost_cny_per_attempted_paper'] = safe_div(total['estimated_cost_cny'], len(stats))
    total['avg_estimated_cost_cny_per_newly_completed_spectrum'] = safe_div(total['estimated_cost_cny'], total['completed_spectra'])
    for typ in TYPES:
        key = type_dir_name(typ).lower()
        total[f'papers_without_{key}'] = sum(r['count_'+type_dir_name(typ)] == 0 for r in stats)
        for suffix in ('completed_spectra','reused_spectra','failed_spectra','analysis_seconds',
                       'llm_seconds','calls_missing_timing','timing_spectra','api_calls',
                       'input_tokens','output_tokens','calls_missing_usage'):
            field = f'{key}_{suffix}'
            total[field] = sum(r[field] for r in stats)
        usage = {f: total[f'{key}_{f}'] for f in ('api_calls','input_tokens','output_tokens','calls_missing_usage')}
        total[f'{key}_estimated_cost_cny'] = estimate_cost(usage, input_price, output_price)
        total[f'avg_estimated_cost_cny_per_{key}'] = safe_div(total[f'{key}_estimated_cost_cny'], total[f'{key}_completed_spectra'])
        eligible = [r for r in stats if r[f'{key}_timing_spectra']]
        full = [r for r in eligible if r[f'{key}_full_steps_this_run']]
        total[f'{key}_timing_papers'] = len(eligible)
        total[f'{key}_post_classification_seconds'] = sum(r[f'{key}_post_classification_seconds'] for r in eligible)
        total[f'{key}_timing_llm_seconds'] = sum(r[f'{key}_llm_seconds'] for r in eligible)
        total[f'avg_post_classification_seconds_per_{key}'] = safe_div(total[f'{key}_post_classification_seconds'], total[f'{key}_timing_spectra'])
        total[f'avg_llm_seconds_per_{key}'] = safe_div(total[f'{key}_timing_llm_seconds'] if not any(r[f'{key}_calls_missing_timing'] for r in eligible) else None, total[f'{key}_timing_spectra'])
        total[f'avg_analysis_seconds_per_{key}'] = safe_div(
            sum(r[f'{key}_analysis_seconds'] for r in stats if r[f'{key}_completed_spectra']),
            total[f'{key}_completed_spectra'])
        completed_rows = [r for r in stats if r[f'{key}_completed_spectra']]
        total[f'avg_type_llm_seconds_per_{key}'] = safe_div(
            sum(r[f'{key}_llm_seconds'] for r in completed_rows) if not any(r[f'{key}_calls_missing_timing'] for r in completed_rows) else None,
            total[f'{key}_completed_spectra'])
        total[f'{key}_full_steps_papers'] = len(full)
        total[f'{key}_full_steps_spectra'] = sum(r[f'{key}_timing_spectra'] for r in full)
        total[f'avg_full_steps_post_classification_seconds_per_{key}'] = safe_div(sum(r[f'{key}_post_classification_seconds'] for r in full), total[f'{key}_full_steps_spectra'])
        total[f'avg_full_steps_llm_seconds_per_{key}'] = safe_div(sum(r[f'{key}_llm_seconds'] for r in full) if not any(r[f'{key}_calls_missing_timing'] for r in full) else None, total[f'{key}_full_steps_spectra'])
        total[f'post_classification_seconds_outside_{key}_average'] = sum(r['post_classification_seconds'] for r in stats if not r[f'{key}_timing_spectra'])
        total[f'post_classification_seconds_no_{key}'] = sum(r['post_classification_seconds'] for r in stats if r['count_'+type_dir_name(typ)] == 0)
    total['post_classification_seconds_failed_or_interrupted'] = sum(r['post_classification_seconds'] for r in stats if r['status'] in ('FAILED','INTERRUPTED'))
    return total


def time_text(value):
    return 'N/A' if value is None else f'{value:.3f}s'


def print_timing(summary, selected=TARGET_SPECTRUM_TYPES):
    for typ in select_types(selected):
        key = type_dir_name(typ).lower()
        print(f'  {typ} 计入平均值: {summary[f"{key}_timing_spectra"]} 张 | '
              f'分类后平均: {time_text(summary[f"avg_post_classification_seconds_per_{key}"])}/{typ} | '
              f'LLM平均: {time_text(summary[f"avg_type_llm_seconds_per_{key}"])}/{typ} | '
              f'Step 6-9平均: {time_text(summary[f"avg_analysis_seconds_per_{key}"])}/{typ}')


def run_batch(pdf_dir, output_root=None, *, recursive=False,
              input_price=INPUT_PRICE_CNY_PER_MTOK, output_price=OUTPUT_PRICE_CNY_PER_MTOK,
              **kwargs):
    validate_prices(input_price, output_price)
    selected = select_types(kwargs.get('target_types', TARGET_SPECTRUM_TYPES))
    for typ in selected:
        get_adapter(typ)
    base = Path(pdf_dir).expanduser().resolve()
    require(base.is_dir(), f'文献目录不存在：{base}')
    target = Path(output_root).expanduser().resolve() if output_root else None
    files = base.rglob('*') if recursive else base.iterdir()
    pdfs = sorted(p for p in files if p.is_file() and p.suffix.lower() == '.pdf')
    require(bool(pdfs), '没有找到 PDF 文件')
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
    report_dir = (target or base) / '_BATCH_RUNS' / run_id
    report_dir.mkdir(parents=True, exist_ok=False)
    report = report_dir / '_BATCH_SELECTIVE_SUMMARY.json'
    csv_path = report_dir / '_BATCH_PAPER_STATISTICS.csv'
    rows, stats = [], []
    started = datetime.now().astimezone().isoformat()
    status = 'RUNNING'

    def checkpoint():
        summary = batch_totals(stats, input_price, output_price)
        payload = dict(run_id=run_id, status=status, started_at=started,
                       updated_at=datetime.now().astimezone().isoformat(),
                       total_papers=len(pdfs), pending_papers=len(pdfs)-len(stats),
                       target_types=selected, model=kwargs.get('model', VISUAL_CHEMICAL_MODEL),
                       classification_provider='Alibaba Cloud Model Studio',
                       classification_model=kwargs.get('classification_model', CLASSIFICATION_MODEL),
                       classification_base_url=kwargs.get('dashscope_base_url', DASHSCOPE_BASE_URL),
                       input_price_cny_per_million_tokens=input_price,
                       output_price_cny_per_million_tokens=output_price,
                       timing_basis=('Step 4 + Step 5 + selected type analysis elapsed time; excludes Step 1-3 and batch/report overhead. '
                                      'LLM seconds sum current-run recorded call attempts including retry waits and validation, not pure server inference. '
                                      'Per-type post-classification averages are weighted by newly completed spectra of successful single-active-type processing; exclude failed/no-target/skipped papers. '
                                      'Resumed or cache-assisted runs reflect current work only; full-step subset separately reported. '
                                      'Shared paper-level costs are amortized, not individual-image measurements.'),
                       cost_basis='Step 6-8 MetaChat recorded prompt/completion tokens only; excludes Step 3 Bailian charges; not provider invoice; missing usage or price yields null.',
                       totals=summary, papers=rows)
        atomic_json(report, payload)
        return summary

    checkpoint()
    try:
        for i, pdf in enumerate(pdfs, 1):
            print(f'\n[{i}/{len(pdfs)}] {pdf.name}')
            dest = target / pdf.relative_to(base).parent / (pdf.stem + '_SpecExtra13') if target else None
            metrics = {}
            interrupted = False
            try:
                result = run_single_paper(pdf, dest, _metrics=metrics, **kwargs)
            except KeyboardInterrupt:
                result = {'pdf': str(pdf), 'status': 'INTERRUPTED', 'error': 'KeyboardInterrupt'}
                interrupted = True
            except Exception as exc:
                result = {'pdf': str(pdf), 'status': 'FAILED', 'error': str(exc)}
                print(f'[FAILED] {type(exc).__name__}: {exc}')
            row = paper_statistics(result, metrics, input_price, output_price)
            result['metrics'] = metrics
            result['statistics'] = row
            rows.append(result)
            stats.append(row)
            # 每篇结束即写入 CSV；不依赖整批正常结束。
            with csv_path.open('a', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if len(stats) == 1:
                    writer.writeheader()
                writer.writerow(row)
            summary = checkpoint()
            cost = summary['estimated_cost_cny']
            cost_text = '未确定' if cost is None else f'{cost:.6f} 元（估算）'
            print(f'[BATCH {i}/{len(pdfs)}] {row["status"]} | 分类后 {row["post_classification_seconds"]:.3f}s | '
                  f'LLM {time_text(row["llm_seconds"] if not row["calls_missing_timing"] else None)} | '
                  f'本篇新增目标谱图 {row["completed_spectra"]} 张 | '
                  f'Tokens {summary["total_tokens"]} | 累计 API 费用 {cost_text}')
            print_timing(summary, selected)
            if interrupted:
                status = 'INTERRUPTED'
                break
        if status != 'INTERRUPTED':
            status = 'COMPLETED_WITH_ERRORS' if any(r['status']=='FAILED' for r in rows) else 'COMPLETED'
    except KeyboardInterrupt:
        status = 'INTERRUPTED'
    except Exception:
        status = 'FAILED'
        raise
    finally:
        summary = checkpoint()
        # 最新批次索引；历史报告始终保留在各自的 run_id 目录。
        atomic_json((target or base) / '_BATCH_SELECTIVE_SUMMARY.json', read_json(report))
        print(f'\n[BATCH {status}] {report}')
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print_timing(summary, selected)
        for typ in selected:
            key = type_dir_name(typ).lower()
            print(f'  {typ} 本轮完整 Step 4-9: {summary[f"{key}_full_steps_spectra"]} 张 | '
                  f'分类后平均 {time_text(summary[f"avg_full_steps_post_classification_seconds_per_{key}"])}/{typ} | '
                  f'LLM平均 {time_text(summary[f"avg_full_steps_llm_seconds_per_{key}"])}/{typ}')
        print(f'[CSV] {csv_path}')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf', default=PDF_PATH)
    p.add_argument('--pdf-dir', default=PDF_DIR)
    p.add_argument('--output', default=OUTPUT_ROOT)
    p.add_argument('--recursive', action='store_true', default=RECURSIVE)
    p.add_argument('--target-types', nargs='+', default=TARGET_SPECTRUM_TYPES)
    p.add_argument('--layout-model', default=LAYOUT_MODEL_PATH)
    p.add_argument('--classifier-model', default=FIGURE_CLASSIFIER_MODEL_PATH)
    p.add_argument('--segmentation-model', default=SPECTRA_SEGMENTATION_MODEL_PATH)
    p.add_argument('--dashscope-api-key', default=DASHSCOPE_API_KEY)
    p.add_argument('--dashscope-base-url', default=DASHSCOPE_BASE_URL)
    p.add_argument('--metachat-api-key', default=METACHAT_API_KEY)
    p.add_argument('--metachat-base-url', default=METACHAT_BASE_URL)
    p.add_argument('--classification-model', default=CLASSIFICATION_MODEL)
    p.add_argument('--model', default=VISUAL_CHEMICAL_MODEL)
    p.add_argument('--max-tokens', type=int, default=ANALYSIS_MAX_TOKENS)
    p.add_argument('--timeout', type=float, default=ANALYSIS_TIMEOUT)
    p.add_argument('--device', default=DEVICE)
    p.add_argument('--start-step', type=int, choices=range(10), default=START_STEP)
    p.add_argument('--overwrite', action='store_true', default=OVERWRITE)
    p.add_argument('--allow-inferred-ligands', action='store_true', default=ALLOW_INFERRED_LIGANDS)
    p.add_argument('--input-price', type=float, default=INPUT_PRICE_CNY_PER_MTOK, help='CNY per million input tokens')
    p.add_argument('--output-price', type=float, default=OUTPUT_PRICE_CNY_PER_MTOK, help='CNY per million output tokens')
    a = p.parse_args()
    if bool(a.pdf) == bool(a.pdf_dir):
        p.error("Specify exactly one of --pdf or --pdf-dir (or the corresponding .env setting).")
    kwargs = dict(layout_model=a.layout_model, classifier_model=a.classifier_model,
                  segmentation_model=a.segmentation_model, dashscope_api_key=a.dashscope_api_key,
                  dashscope_base_url=a.dashscope_base_url, metachat_api_key=a.metachat_api_key,
                  metachat_base_url=a.metachat_base_url, classification_model=a.classification_model,
                  model=a.model, device=a.device, start_step=a.start_step, overwrite=a.overwrite,
                  allow_inferred=a.allow_inferred_ligands, target_types=a.target_types, max_tokens=a.max_tokens, timeout=a.timeout)
    if a.pdf_dir:
        rows = run_batch(a.pdf_dir, a.output, recursive=a.recursive,
                         input_price=a.input_price, output_price=a.output_price, **kwargs)
        return 130 if any(row['status'] == 'INTERRUPTED' for row in rows) else (1 if any(row['status'] == 'FAILED' for row in rows) else 0)
    result = run_single_paper(a.pdf, a.output, **kwargs)
    row = paper_statistics(result, result['metrics'], a.input_price, a.output_price)
    print_timing(batch_totals([row], a.input_price, a.output_price), a.target_types)
    return 1 if result['status'] == 'FAILED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
