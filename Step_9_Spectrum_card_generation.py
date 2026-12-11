"""Step 9: render one offline HTML card per spectrum and a paper-level index.
Reads only final results and source files. No API, no model, no JSON changes.
"""
from pathlib import Path
from html import escape
from urllib.parse import quote
import argparse
import base64
import json
import os
import re
from collections import Counter

from specextra_common import FINAL, MANIFEST, ROOT_NAME, TYPES, iter_spectra, read_json, read_text, require

CARD_NAME = 'spectrum_card.html'
PXRD_CARD_MIN_VERSION = 'PXRD-card-2.2'
INDEX_NAME = 'SpecExtra_cards.html'
TYPE_NAMES = {
    'MS': 'Mass spectrometry', 'UV_VIS': 'UV–vis',
    'TRANSIENT_ABSORPTION': 'Transient absorption', 'NMR': 'NMR',
    'PL': 'Photoluminescence', 'XPS': 'XPS', 'CD': 'Circular dichroism',
    'PXRD': 'PXRD', 'IR': 'Infrared', 'LIFETIME_DECAY': 'Lifetime decay',
    'EPR': 'EPR', 'AES': 'AES', 'RAMAN': 'Raman',
}
CSS = '''
:root{color-scheme:light;--ink:#17283a;--muted:#526477;--border:#dce4ec;--blue:#1e5486;--green:#246c62;--bg:#edf2f6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 Arial,"Microsoft YaHei",sans-serif}main{max-width:1440px;margin:28px auto;padding:0 24px 32px}a{color:var(--blue)}.card{background:white;border:1px solid var(--border);border-radius:12px;overflow:hidden}.header{padding:23px 30px;border-top:5px solid var(--blue);border-bottom:1px solid var(--border)}.eyebrow{font-size:11px;letter-spacing:1.8px;font-weight:bold;color:var(--blue);text-transform:uppercase}h1{font-size:27px;line-height:1.25;margin:6px 0 8px}h2{font-size:17px;margin:0 0 12px;color:var(--blue)}h3{font-size:15px;margin:0 0 8px}h4{font-size:14px;margin:0}.sub{color:var(--muted);overflow-wrap:anywhere}.metrics{display:flex;gap:12px;flex-wrap:wrap;margin-top:15px}.metric{padding:8px 15px;background:#f1f5f9;border-radius:6px;color:var(--muted);font-size:12px}.metric b{display:block;font-size:21px;line-height:1.3;color:var(--ink)}.body{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);gap:24px;padding:24px 30px;align-items:start}.imageframe{border:1px solid var(--border);border-radius:8px;padding:12px;background:white}.spectrum{width:100%;max-height:72vh;object-fit:contain;display:block}.left,.right{min-width:0}.section{margin:0 0 22px}.box{border:1px solid var(--border);border-radius:7px;padding:12px;margin:9px 0;overflow-wrap:anywhere}.trace{border-left:3px solid #6d95bc}.inset{border-left:3px solid var(--green);background:#f8fbfa}.peak{background:#f5f7fa;border:1px solid #e1e7ee;border-radius:5px;margin:8px 0 0;padding:10px}.label{font-weight:bold;white-space:pre-wrap;overflow-wrap:anywhere}.formula{font-family:Arial,sans-serif;font-weight:bold;color:var(--blue);overflow-wrap:anywhere}.fields{display:grid;grid-template-columns:minmax(100px,0.85fr) minmax(0,1.5fr);gap:4px 12px;margin:8px 0;font-size:13px}.fields dt{color:var(--muted)}.fields dd{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}.note{font-size:12px;color:var(--muted);margin:5px 0;overflow-wrap:anywhere}.status{font-size:11px;font-weight:bold;color:var(--muted);letter-spacing:.25px}.status.ok{color:var(--green)}.status.warn{color:#9a5b17}.chemical{margin-top:8px;border-top:1px solid var(--border);padding-top:8px}.ligand{border-left:2px solid #8c9bb0;padding-left:9px;margin:8px 0}.association{border:1px solid #d6e6e2;background:#eef6f3;padding:9px;border-radius:5px;margin:8px 0}.evidence{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;padding:7px 0;color:var(--muted)}details{margin:9px 0}summary{cursor:pointer;color:var(--blue);font-weight:bold;font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.55 Consolas,monospace;background:#f5f7fa;padding:12px;border-radius:6px}.textblock{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;margin-top:8px}.footer{padding:14px 30px;border-top:1px solid var(--border);font-size:12px;color:var(--muted)}.overview{padding:20px 26px}.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:15px}.tile{border:1px solid var(--border);border-radius:8px;display:block;text-decoration:none;padding:12px;color:var(--ink);background:white}.tile:hover{border-color:var(--blue)}.tile img{width:100%;height:180px;object-fit:contain;background:white;display:block;margin-bottom:10px}.group{margin-top:24px}.nav{display:flex;flex-wrap:wrap;gap:8px 18px;margin:10px 0}.empty{color:var(--muted);font-size:13px}.raw{margin:0 30px 20px}
@media(max-width:880px){main{margin:12px auto;padding:0 10px}.body{grid-template-columns:1fr;padding:16px}.header{padding:18px}.footer{padding:12px 16px}.raw{margin:0 16px 16px}}@media print{body{background:white}main{max-width:none;margin:0;padding:0}.card{border:0}.body{padding:15px;grid-template-columns:1fr 1fr}.spectrum{max-height:100%;} .box,.peak{break-inside:avoid}.footer{padding:10px}.header{padding:12px}a{text-decoration:none}*{print-color-adjust:exact}}
'''


def h(value):
    return escape('—' if value is None or value == '' else str(value), quote=True)


def fields(pairs):
    rows = [(k, v) for k, v in pairs if v is not None and v != '' and v != []]
    if not rows:
        return ''
    return '<dl class="fields">' + ''.join(f'<dt>{h(k)}</dt><dd>{h(v)}</dd>' for k, v in rows) + '</dl>'


def labels(values):
    return ' · '.join(str(x) for x in values) if values else None


def status(value):
    if not value:
        return ''
    kind = 'ok' if value in ('CONFIRMED', 'RESTORED', 'RESTORED_FULLTEXT', 'DIRECT_FORMULA', 'RESOLVED_LOCAL', 'IDENTIFIED', 'linked') else ('warn' if value in ('UNRESOLVED', 'NEEDS_FULLTEXT', 'INFERRED', 'unknown') else '')
    return f'<span class="status {kind}">{h(value)}</span>'


def evidence_rows(rows, heading):
    if not rows:
        return ''
    chunks = []
    for row in rows:
        source = row.get('source') or ('Page ' + str(row['page']) if row.get('page') is not None else 'Evidence')
        chunks.append(f'<div class="evidence"><b>{h(source)}</b> · {h(row.get("text"))}</div>')
    return f'<details><summary>{h(heading)}</summary>{"".join(chunks)}</details>'


def peak_html(peak, chemical_html):
    val = peak.get('observed_x_value')
    x = None if val is None else str(val) + (' ' + peak['observed_x_unit'] if peak.get('observed_x_unit') else '')
    return ('<div class="peak"><span class="note">' + h(peak['peak_id']) + '</span><div class="label">' + h(peak['raw_label']) + '</div>'
            + fields([('Observed x', x), ('Observed formula', peak.get('observed_formula'))])
            + chemical_html(peak) + ('<details><summary>Visual evidence</summary><div class="evidence">' + h(peak['evidence']['image']) + '</div></details>' if peak.get('evidence', {}).get('image') else '') + '</div>')


def trace_html(trace, chemical_html):
    return ('<div class="box trace"><h3>' + h(trace['trace_id']) + ' · ' + h(trace.get('trace_label') or 'Unlabelled trace') + '</h3>'
            + fields([('Color', trace.get('color')), ('Line style', trace.get('line_style')), ('Role', trace.get('trace_role')), ('Position', trace.get('relative_position'))])
            + chemical_html(trace) + f'<div class="note">Labelled peaks: {len(trace["peaks"])}</div>' + ''.join(peak_html(p, chemical_html) for p in trace['peaks']) + '</div>')


def unassigned(block):
    a = block.get('unassigned_peak_labels', [])
    return '<div class="note">Unassigned peak labels: ' + h(labels(a)) + '</div>' if a else ''


def inset_html(inset, chemical_html):
    a = inset['label_association']
    assoc = '<div class="association"><b>Main spectrum association</b> · ' + status(a['status'])
    for t in a['targets']:
        assoc += fields([('Type', t['association_type']), ('Main label', t['main_label']), ('Main trace', t['linked_main_trace_id']), ('Main peak', t['linked_main_peak_id'])])
        assoc += '<div class="note">' + h(t['evidence']) + '</div>'
    assoc += '</div>'
    return ('<div class="box inset"><h3>' + h(inset['inset_id']) + ' · ' + h(inset['inset_type']) + '</h3>'
            + fields([('Visible labels', labels(inset['visible_labels']))]) + assoc + chemical_html(inset)
            + ''.join(trace_html(t, chemical_html) for t in inset['traces']) + ('<div class="empty">No independent trace identified.</div>' if not inset['traces'] else '') + unassigned(inset) + '</div>')


def page(title, body, extra_css=""):
    return '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + h(title) + '</title><style>' + CSS + extra_css + '</style></head><body><main>' + body + '</main></body></html>'


def rel_url(target, base):
    return quote(Path(os.path.relpath(target, base)).as_posix(), safe='/')


def metric(name, number):
    return f'<div class="metric"><b>{h(number)}</b>{h(name)}</div>'


def card_renderer_version(adapter):
    """PXRD must use its dedicated renderer; never silently fall back."""
    if adapter.SPECTRUM_TYPE != 'PXRD':
        return None
    version = getattr(adapter, 'CARD_RENDER_VERSION', None)
    require(version == PXRD_CARD_MIN_VERSION and callable(getattr(adapter, 'card_body', None)),
            'PXRD card renderer mismatch: replace PXRD.py and Step 9 together. '
            f'Expected {PXRD_CARD_MIN_VERSION}; got {version!r}; loaded {getattr(adapter, "__file__", "unknown")}')
    return version


def cards_current(input_root, adapter):
    """Inspect actual HTML, not just the old COMPLETED pipeline flag."""
    version = card_renderer_version(adapter)
    if version is None:
        return True  # existing MS reuse behavior is unchanged
    root = Path(input_root)
    marker = f'data-card-renderer="{version}"'
    try:
        entries = list(iter_spectra(root / ROOT_NAME))
        if not entries or not (root / INDEX_NAME).is_file():
            return False
        if marker not in (root / INDEX_NAME).read_text(encoding='utf-8'):
            return False
        return all(marker in (folder / CARD_NAME).read_text(encoding='utf-8')
                   for _, folder in entries)
    except (OSError, UnicodeError):
        return False


def spectrum_card(row, folder, data, paper, index, *, adapter=None):
    from spectrum_adapters import get_adapter
    adapter = adapter or get_adapter(row["spectrum_type"])
    require(adapter.SPECTRUM_TYPE == row["spectrum_type"], "Card adapter type mismatch")
    renderer_version = card_renderer_version(adapter)
    chemical_html = adapter.chemical_html
    main = data['main_spectrum']; ins = data['Inset']['insets']; typ = row['spectrum_type']; sid = row['spectrum_id']
    main_peaks = sum(len(t['peaks']) for t in main['traces'])
    inset_peaks = sum(len(t['peaks']) for z in ins for t in z['traces'])
    image = folder / 'spectrum.png'
    png = image.read_bytes()
    require(png.startswith(b'\x89PNG\r\n\x1a\n'), 'Invalid PNG: ' + str(image))
    img_src = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
    caption = read_text(folder/'caption.txt'); related = read_text(folder/'related_text.txt')
    specialized = callable(getattr(adapter, 'card_body', None))
    if specialized:
        paper = re.sub(r'_合并完成(?:\.pdf)?$', '', str(paper), flags=re.IGNORECASE)
        paper = re.sub(r'\.pdf$', '', paper, flags=re.IGNORECASE)
    metrics_html = (metric('Main patterns', len(main['traces'])) + metric('Main labelled reflections', main_peaks) + (metric('Insets', len(ins)) + metric('Inset labelled reflections', inset_peaks) if ins else '')) if specialized else (metric('Main traces',len(main['traces'])) + metric('Main labelled peaks',main_peaks) + metric('Insets',len(ins)) + metric('Inset labelled peaks',inset_peaks))
    header = ('<header class="header"><div class="eyebrow">SpecExtra · Spectrum card</div><h1>' + h(sid) + ' — ' + h(TYPE_NAMES.get(typ, typ)) + '</h1><div class="sub">' + h(paper) + '</div>'
              + fields([('Source figure', row.get('source_figure_folder')), ('Source image', row.get('source_image')), ('Panel label', data.get('panel_label')), ('Panel type', data.get('panel_type'))])
              + '<div class="metrics">' + metrics_html + '</div></header>')
    if specialized:
        image_html = '<div class="imageframe"><img class="spectrum" src="' + img_src + '" alt="' + h(sid) + '"></div>'
        body = adapter.card_body(data, folder, image_html, caption, related)
        if renderer_version:
            body = '<div class="pxrd-renderer" data-card-renderer="' + h(renderer_version) + '"><span class="note">PXRD dedicated card · ' + h(renderer_version) + '</span></div>' + body
        raw = '<details class="raw"><summary>Complete structured JSON</summary><pre>' + h(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)) + '</pre></details>'
        footer = '<footer class="footer"><a href="' + h(rel_url(index, folder)) + '">All spectrum cards</a> · <a href="' + FINAL + '">Source JSON</a> · Automatically rendered from SpecExtra results; not independently validated.</footer>'
        return page(sid, '<article class="card">' + header + body + raw + footer + '</article>', getattr(adapter, 'CARD_CSS', ''))
    left = ('<div class="left"><section class="section"><h2>Original spectrum</h2><div class="imageframe"><img class="spectrum" src="' + img_src + '" alt="' + h(sid) + '"></div></section>'
            + '<section class="section"><h2>Figure caption</h2><div class="textblock">' + h(caption) + '</div></section>'
            + '<details><summary>Related body text</summary><div class="textblock">' + h(related) + '</div></details></div>')
    right = ('<div class="right"><section class="section"><h2>Sample / panel identity</h2>' + fields([('Visible labels', labels(data.get('visible_identity_labels')))]) + chemical_html(data) + '</section>'
             + '<section class="section"><h2>01 · Main spectrum</h2>' + ''.join(trace_html(t, chemical_html) for t in main['traces']) + ('<div class="empty">No independent trace identified.</div>' if not main['traces'] else '') + unassigned(main) + '</section>'
             + '<section class="section"><h2>02 · Insets</h2>' + (''.join(inset_html(z, chemical_html) for z in ins) if ins else '<div class="empty">No inset identified.</div>') + '</section></div>')
    raw = '<details class="raw"><summary>Complete structured JSON</summary><pre>' + h(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)) + '</pre></details>'
    footer = '<footer class="footer"><a href="' + h(rel_url(index, folder)) + '">All spectrum cards</a> · <a href="' + FINAL + '">Source JSON</a> · Automatically rendered from SpecExtra results; not independently validated.</footer>'
    return page(sid, '<article class="card">' + header + '<div class="body">' + left + right + '</div>' + raw + footer + '</article>')


def atomic_html(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def run_stage9(input_root, source_pdf=None, *, adapter=None):
    """input_root is the paper's output directory (parent of Spectra)."""
    root = Path(input_root).resolve(); spectra = root / ROOT_NAME
    manifest = read_json(spectra/MANIFEST)
    entries = list(iter_spectra(spectra))
    require(manifest['total'] == len(entries), 'Spectrum manifest total mismatch')
    paper = Path(source_pdf).name if source_pdf else root.name.removesuffix('_SpecExtra13')
    index = root / INDEX_NAME; tiles = {t: [] for t in TYPES}; counts = Counter()
    # Validate active manifest entries before generating any card.
    for row, folder in entries:
        require((folder/FINAL).is_file(), 'Step 8 result missing: ' + str(folder/FINAL))
        require((folder/'spectrum.png').is_file(), 'Spectrum image missing: ' + str(folder))
        require(row['spectrum_type'] in TYPES, 'Unsupported spectrum type')
    versions = set()
    for row, folder in entries:
        from spectrum_adapters import get_adapter
        active_adapter = adapter or get_adapter(row['spectrum_type'])
        version = card_renderer_version(active_adapter)
        if version:
            versions.add(version)
        data = read_json(folder/FINAL); typ = row['spectrum_type']; sid = row['spectrum_id']
        require(data['spectrum_type'] == typ, 'Spectrum type mismatch: ' + sid)
        card = folder/CARD_NAME
        atomic_html(card, spectrum_card(row, folder, data, paper, index, adapter=active_adapter))
        main = data['main_spectrum']['traces']; ins = data['Inset']['insets']
        n = sum(len(t['peaks']) for t in main)
        tiles[typ].append('<a class="tile" href="' + h(rel_url(card, root)) + '"><img loading="lazy" src="' + h(rel_url(folder/'spectrum.png', root)) + '" alt="' + h(sid) + '"><b>' + h(sid) + '</b><div class="note">' + h(row.get('source_figure_folder')) + ' · Panel ' + h(data.get('panel_label')) + '</div><div class="note">' + h(f'{len(main)} main traces · {n} labelled peaks · {len(ins)} insets') + '</div></a>')
        counts[typ] += 1
        print('[STEP 9]', sid, '->', card, '|', version or 'common renderer')
    if set(counts) == {'PXRD'}:
        paper = re.sub(r'_合并完成(?:\.pdf)?$', '', str(paper), flags=re.IGNORECASE)
        paper = re.sub(r'\.pdf$', '', paper, flags=re.IGNORECASE)
    nav = '<nav class="nav">' + ''.join(f'<a href="#{typ}">{h(TYPE_NAMES[typ])} ({counts[typ]})</a>' for typ in TYPES if counts[typ]) + '</nav>'
    groups = ''.join(f'<section class="group" id="{typ}"><h2>{h(TYPE_NAMES[typ])} · {counts[typ]}</h2><div class="gallery">{"".join(tiles[typ])}</div></section>' for typ in TYPES if counts[typ])
    body = '<article class="card"><header class="header"><div class="eyebrow">SpecExtra · Paper overview</div><h1>Spectrum cards</h1><div class="sub">' + h(paper) + '</div><div class="metrics">' + metric('Spectra',len(entries)) + metric('Spectrum types',len(counts)) + '</div></header><div class="overview">' + nav + (groups or '<p>No target spectra.</p>') + '</div></article>'
    if versions:
        body = ''.join('<div data-card-renderer="'+h(v)+'" class="note">'+h(v)+'</div>' for v in sorted(versions)) + body
    atomic_html(index, page('SpecExtra spectrum cards', body))
    print('[STEP 9] Generated', len(entries), 'cards;', index)
    return {'card_count': len(entries), 'index': str(index), 'card_filename': CARD_NAME, 'card_render_versions': sorted(versions)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input_root', help='Paper output folder containing Spectra')
    p.add_argument('--source-pdf', default=None)
    a = p.parse_args()
    run_stage9(a.input_root, a.source_pdf)
