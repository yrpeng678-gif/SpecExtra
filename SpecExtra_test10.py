# -*- coding: utf-8 -*-
"""SpecExtra: batch test of Step 1-3 only; export crops into 14 classes.
Place beside the existing Step_1, Step_2, Step_3 and specextra_common modules.
No PDF annotation, no Step 4-9. Step 3 uses Alibaba Cloud Model Studio.
"""
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from datetime import datetime
import argparse
import os
from specextra_config import project_path
import csv
import json
import re
import shutil
import time
from uuid import uuid4
from urllib.parse import urlsplit

# ======================= USER CONFIG =======================
PDF_DIR = project_path("SPECEXTRA_EVAL_PDF_DIR", project_path("SPECEXTRA_PDF_DIR"))
OUTPUT_ROOT = project_path("SPECEXTRA_EVAL_OUTPUT", "outputs/classification_eval")
PAPER_LIMIT = 10
RECURSIVE = False
LAYOUT_MODEL_PATH = project_path("SPECEXTRA_LAYOUT_MODEL")
FIGURE_CLASSIFIER_MODEL_PATH = project_path("SPECEXTRA_CLASSIFIER_MODEL", "models/class.pt")
SPECTRA_SEGMENTATION_MODEL_PATH = project_path("SPECEXTRA_SEGMENTATION_MODEL", "models/spectra_segmentation_best.pt")
# 阿里云百炼 API Key；可直接填写。不要使用原来的 Ollama 或 MetaChat 密钥。
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
# 北京旧版兼容地址；如果控制台提供业务空间专属地址，替换成该地址。
DASHSCOPE_BASE_URL = os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
CLASSIFICATION_MODEL = os.getenv('SPECEXTRA_CLASSIFICATION_MODEL', 'qwen3.8-flash')
DEVICE = os.getenv('SPECEXTRA_DEVICE', '0')
KEEP_WORK = False  # True: 保留Step1-3中间结果；失败文献始终保留
# ===========================================================

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
NON_SPECTRUM = 'non_spectrum'
EXPORT_FIELDS = ('paper_id', 'source_pdf', 'figure', 'image', 'label',
                 'category', 'source_crop', 'exported_image', 'status', 'error')


def dump_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows, fields):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def norm(value):
    return ''.join(c for c in str(value).casefold() if c.isalnum())


def path_text(value):
    return str(value).replace('\\', '/').rstrip('/').casefold()


def safe_name(value):
    return re.sub(r'[^A-Za-z0-9_-]+', '_', str(value)).strip('_')[:48] or 'image'


def validate_bailian(api_key, base_url, model_name):
    """检查百炼配置；不依赖本地 Ollama，也不发送网络请求。"""
    key = str(api_key or '').strip()
    if not key.startswith('sk-') or len(key) <= 3 or key == 'sk-xxx':
        raise ValueError('请先填写有效的阿里云百炼 DASHSCOPE_API_KEY')
    url = str(base_url or '').strip().rstrip('/')
    parsed = urlsplit(url)
    host = (parsed.hostname or '').lower()
    legacy = {'dashscope.aliyuncs.com', 'dashscope-intl.aliyuncs.com',
              'dashscope-us.aliyuncs.com', 'cn-hongkong.dashscope.aliyuncs.com'}
    official = host in legacy or host.endswith('.maas.aliyuncs.com')
    if (parsed.scheme != 'https' or not official or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or parsed.path != '/compatible-mode/v1'):
        raise ValueError('DASHSCOPE_BASE_URL 必须为百炼官方 HTTPS OpenAI 兼容地址，'
                         '以 /compatible-mode/v1 结尾，不包含 /chat/completions')
    if not str(model_name or '').strip():
        raise ValueError('请填写 CLASSIFICATION_MODEL')
    return url


def class_mapping(types):
    mapping = {norm(t): t for t in types}
    if len(types) != 13 or len(mapping) != 13 or norm(NON_SPECTRUM) in mapping:
        raise ValueError('预期 specextra_common.TYPES 为13个不同的谱图类别')
    # 只接受明确表示非谱图的标签，不将未知类别或分类失败当作 non_spectrum。
    for label in ('non_spectrum', 'non_spectra', 'not_spectrum', 'not_a_spectrum', '非谱图'):
        mapping[norm(label)] = NON_SPECTRUM
    return mapping


class CropIndex:
    """只从当前文献的 Step 1-3 输出中定位分类结果指向的图像。"""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.by_name = defaultdict(set)
        for p in self.root.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                p = p.resolve()
                if self.root not in p.parents:
                    continue
                self.by_name[p.name.casefold()].add(p)
                self.by_name[p.stem.casefold()].add(p)

    def resolve(self, figure, image):
        f, im = path_text(figure), path_text(image)
        leaf, fig_leaf = im.split('/')[-1], f.split('/')[-1]
        candidates = sorted(self.by_name.get(leaf, ()))
        # 精确路径优先，但必须在当前工作目录中且不与所属 figure 冲突。
        scoped = [p for p in candidates if fig_leaf in
                  [s.casefold() for s in p.relative_to(self.root).parts[:-1]]]
        if scoped:
            candidates = scoped
        elif re.fullmatch(r'figure[_-]?\d+', fig_leaf):
            candidates = [p for p in candidates if not any(
                re.fullmatch(r'figure[_-]?\d+', s.casefold())
                for s in p.relative_to(self.root).parts[:-1])]
        if '/' in im:
            exact = [p for p in candidates if path_text(p) == im or
                     path_text(p).endswith('/' + im.lstrip('/'))]
            if exact:
                candidates = exact
            else:
                # 路径明确但无法匹配时不能仅凭相同文件名借用其他图像。
                return None, '分类记录中的图像路径未匹配'
        if len(candidates) != 1:
            return None, f'匹配图像数量为 {len(candidates)}，无法唯一确认'
        return candidates[0], ''


def flatten_results(results):
    # 与原主程序一致：results[figure][image] = label。
    if not isinstance(results, dict):
        raise TypeError('Step 3 must return {figure: {image: class}}')
    rows = []
    for figure, items in results.items():
        if not isinstance(items, dict):
            raise TypeError(f'Unexpected Step 3 figure record: {figure}')
        for image, label in items.items():
            rows.append(dict(figure=str(figure), image=str(image), label=label))
    return rows


def export_classified(root, final_dir, rows, mapping, paper_id, pdf, records):
    """复制原始裁切图，不做二次切割、缩放或压缩。"""
    index = CropIndex(root)
    seen = set()
    for i, row in enumerate(rows, 1):
        item = dict(row, paper_id=paper_id, source_pdf=str(pdf),
                    category='', source_crop='', exported_image='', status='FAILED', error='')
        records.append(item)
        label = row['label']
        category = mapping.get(norm(label)) if isinstance(label, str) else None
        if category is None:
            item['error'] = f'未知或无效分类标签: {label!r}'
        else:
            item['category'] = category
            src, why = index.resolve(row['figure'], row['image'])
            if src is None:
                item['error'] = why
            elif src in seen:
                item['error'] = '同一个源图像被重复引用，请检查分类记录'
            else:
                item['source_crop'] = src.relative_to(root).as_posix()
                figure = safe_name(PurePosixPath(row['figure'].replace('\\', '/')).name)
                dst = final_dir / category / f'{paper_id}_{figure}_{safe_name(src.stem)}_{i:04d}{src.suffix.lower()}'
                try:
                    if dst.exists():
                        raise FileExistsError(dst)
                    # 先写临时文件，完成后再提交，避免留下不完整图像。
                    temp = dst.with_name(dst.name + '.tmp')
                    try:
                        shutil.copy2(src, temp)
                        temp.replace(dst)
                    finally:
                        if temp.exists():
                            temp.unlink()
                    seen.add(src)
                    item.update(status='EXPORTED', exported_image=dst.relative_to(final_dir).as_posix())
                except Exception as exc:
                    item['error'] = f'{type(exc).__name__}: {exc}'
        if item['status'] != 'EXPORTED':
            print(f"  [EXPORT FAILED] {row['figure']}/{row['image']}: {item['error']}", flush=True)


def run_single_paper(pdf, root, final_dir, paper_id, mapping, records, *,
                     layout_model, classifier_model, segmentation_model,
                     dashscope_api_key, dashscope_base_url, classification_model, device):
    from Step_1_Figure_caption_extraction_and_matching import extract_figure_caption_pairs
    from Step_2_Classification_Split import run_stage2
    from Step_3_Qwen_spectrum_type_classification import run_stage3

    root.mkdir(parents=True, exist_ok=False)
    state = dict(pdf=str(pdf), paper_id=paper_id, completed_step=0, status='RUNNING', steps={},
                 classification_provider='Alibaba Cloud Model Studio',
                 classification_model=classification_model.strip(),
                 classification_base_url=dashscope_base_url)
    marker = root / '_STEP3_TEST_STATE.json'
    dump_json(marker, state)
    current = 1
    try:
        t = time.perf_counter()
        pairs = extract_figure_caption_pairs(pdf, root, model_path=layout_model or None, clear_output=False)
        state['steps']['1'] = dict(figure_count=len(pairs), seconds=round(time.perf_counter()-t, 3))
        state['completed_step'] = 1
        dump_json(marker, state)
        rows = []
        results = {}
        if pairs:
            current = 2
            t = time.perf_counter()
            split = run_stage2(root, classifier_model, segmentation_model,
                               device=int(device) if str(device).isdigit() else device)
            state['steps']['2'] = dict(figure_count=len(split), seconds=round(time.perf_counter()-t, 3))
            state['completed_step'] = 2
            dump_json(marker, state)
            current = 3
            t = time.perf_counter()
            # 保留原 Step 3 的图像读取、完整图注、Prompt 与结果格式。
            # 仅将 API 参数改为百炼的 OpenAI 兼容接口。
            base = validate_bailian(dashscope_api_key, dashscope_base_url, classification_model)
            print(f'[STEP3] Alibaba Cloud | model={classification_model} | {base}', flush=True)
            results = run_stage3(root, api_key=dashscope_api_key.strip(), base_url=base,
                                 model_name=classification_model.strip(), overwrite=True)
            rows = flatten_results(results)
            state['steps']['3'] = dict(image_count=len(rows), seconds=round(time.perf_counter()-t, 3))
            state['completed_step'] = 3
        dump_json(marker, state)
        dump_json(root / '_STEP3_CLASSIFICATION_RESULTS.json', results)
        # 分类结束后仅复制图像；没有 Step 4-9，也没有 PDF 标记。
        current = 'EXPORT'
        t = time.perf_counter()
        state['classified_images'] = len(rows)
        dump_json(marker, state)
        export_classified(root, final_dir, rows, mapping, paper_id, pdf, records)
        failed = sum(r['status'] != 'EXPORTED' for r in records)
        state.update(status='NO_FIGURES' if not pairs else
                     'STEP3_NO_CLASSIFICATION_RECORDS' if not rows else
                     'EXPORT_INCOMPLETE' if failed else 'STEP3_COMPLETED',
                     export_seconds=round(time.perf_counter()-t, 3))
        dump_json(marker, state)
        return state
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                     failed_step=current, error=f'{type(exc).__name__}: {exc}')
        dump_json(marker, state)
        raise


def run_batch(pdf_dir, output_root, *, limit=10, recursive=False, keep_work=False, **kwargs):
    from specextra_common import TYPES
    types = tuple(TYPES)
    categories = (*types, NON_SPECTRUM)
    mapping = class_mapping(types)
    base = Path(pdf_dir).expanduser().resolve()
    target = Path(output_root).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(base)
    if limit < 1:
        raise ValueError('limit must be positive')
    if target == base or target in base.parents:
        raise ValueError('Use a separate test output folder')
    candidates = base.rglob('*') if recursive else base.iterdir()
    pdfs = sorted((p for p in candidates if p.is_file() and p.suffix.lower() == '.pdf'
                   and target not in p.resolve().parents),
                  key=lambda p: str(p.relative_to(base)).casefold())[:limit]
    if not pdfs:
        raise FileNotFoundError('No PDF files in input folder')
    run = target / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
    run.mkdir(parents=True, exist_ok=False)
    final_dir = run / 'Classified_Images'
    for category in categories:
        (final_dir / category).mkdir(parents=True, exist_ok=False)
    work_dir = run / '_WORK'
    work_dir.mkdir()
    dump_json(run / '_SELECTED_PAPERS.json', [dict(paper_id=f'P{i:03d}', pdf=str(pdf))
                                               for i, pdf in enumerate(pdfs, 1)])
    records, exports = [], []
    for i, pdf in enumerate(pdfs, 1):
        paper_id = f'P{i:03d}'
        print(f'\n[{i}/{len(pdfs)}] {pdf.name}', flush=True)
        root = work_dir / paper_id
        t = time.perf_counter()
        paper_exports = []
        interrupted = False
        try:
            row = run_single_paper(pdf, root, final_dir, paper_id, mapping, paper_exports, **kwargs)
        except (Exception, KeyboardInterrupt) as exc:
            marker = root / '_STEP3_TEST_STATE.json'
            row = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else dict(
                pdf=str(pdf), paper_id=paper_id, status='FAILED', error=str(exc))
            interrupted = isinstance(exc, KeyboardInterrupt)
            row['status'] = 'INTERRUPTED' if interrupted else 'FAILED'
            print(f'[FAILED] {type(exc).__name__}: {exc}', flush=True)
        counts = Counter(r['category'] for r in paper_exports if r['status'] == 'EXPORTED')
        row.update(wall_seconds=round(time.perf_counter()-t, 3), counts={c: counts[c] for c in categories},
                   exported_images=sum(counts.values()), export_failed=sum(r['status'] != 'EXPORTED' for r in paper_exports))
        # 只有全部导出成功或确实无图的工作区才能清理；失败/空分类保留现场。
        row['work_directory'] = str(root) if root.exists() else ''
        row['work_retained'] = root.exists()
        records.append(row)
        exports.extend(paper_exports)
        totals = Counter(r['category'] for r in exports if r['status'] == 'EXPORTED')
        def checkpoint():
            write_csv(run / '_CLASSIFIED_IMAGES.csv', exports, EXPORT_FIELDS)
            write_csv(run / '_BATCH_STEP3_SUMMARY.csv',
                      [{**r, **r.get('counts', {})} for r in records],
                      ('paper_id', 'pdf', 'status', 'completed_step', 'classified_images',
                       'exported_images', 'export_failed', 'wall_seconds', 'export_seconds',
                       'work_retained', 'work_directory', 'error', *categories))
            dump_json(run / '_BATCH_STEP3_SUMMARY.json', dict(selected_papers=len(pdfs), processed_papers=len(records),
                 classification_provider='Alibaba Cloud Model Studio',
                 classification_model=kwargs['classification_model'],
                 classification_base_url=kwargs['dashscope_base_url'],
                classified_images=sum(r.get('classified_images', 0) for r in records),
                exported_images=sum(totals.values()), export_failed=sum(r['export_failed'] for r in records),
                counts={c: totals[c] for c in categories}, papers=records))
        checkpoint()  # 先保存分类/来源清单，再清理中间结果。
        if not keep_work and row['status'] in ('STEP3_COMPLETED', 'NO_FIGURES') and root.is_dir():
            try:
                shutil.rmtree(root)
                row['work_retained'] = False
            except OSError as exc:
                row['cleanup_warning'] = str(exc)
                print(f'[WORK RETAINED] {exc}', flush=True)
            checkpoint()
        print(f"[PAPER] {row['status']} | 导出 {row['exported_images']} 张 | 失败 {row['export_failed']} 张", flush=True)
        if interrupted:
            break
    if not any(work_dir.iterdir()):
        work_dir.rmdir()
    print('\n[BATCH FINISHED]', final_dir)
    for category in categories:
        print(f'{category:22s}: {totals[category]}')
    print(f'TOTAL: {sum(totals.values())}')
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf-dir', default=PDF_DIR)
    p.add_argument('--output', default=OUTPUT_ROOT)
    p.add_argument('--limit', type=int, default=PAPER_LIMIT)
    p.add_argument('--recursive', action='store_true', default=RECURSIVE)
    p.add_argument('--keep-work', action='store_true', default=KEEP_WORK)
    p.add_argument('--layout-model', default=LAYOUT_MODEL_PATH)
    p.add_argument('--classifier-model', default=FIGURE_CLASSIFIER_MODEL_PATH)
    p.add_argument('--segmentation-model', default=SPECTRA_SEGMENTATION_MODEL_PATH)
    p.add_argument('--dashscope-api-key', default=DASHSCOPE_API_KEY)
    p.add_argument('--dashscope-base-url', default=DASHSCOPE_BASE_URL)
    p.add_argument('--classification-model', default=CLASSIFICATION_MODEL)
    p.add_argument('--device', default=DEVICE)
    a = p.parse_args()
    if not a.pdf_dir:
        p.error("Specify --pdf-dir or set SPECEXTRA_EVAL_PDF_DIR.")
    # 启动前检查配置，不发送额外付费请求。
    try:
        a.dashscope_base_url = validate_bailian(a.dashscope_api_key, a.dashscope_base_url, a.classification_model)
    except ValueError as exc:
        p.error(str(exc))
    records = run_batch(a.pdf_dir, a.output, limit=a.limit, recursive=a.recursive, keep_work=a.keep_work,
                        layout_model=a.layout_model, classifier_model=a.classifier_model,
                        segmentation_model=a.segmentation_model, dashscope_api_key=a.dashscope_api_key,
                        dashscope_base_url=a.dashscope_base_url, classification_model=a.classification_model, device=a.device)
    return 130 if any(r['status'] == 'INTERRUPTED' for r in records) else int(any(
        r['status'] in ('FAILED', 'EXPORT_INCOMPLETE', 'STEP3_NO_CLASSIFICATION_RECORDS') for r in records))


if __name__ == '__main__':
    raise SystemExit(main())
