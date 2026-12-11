"""Common Step 7: source text extraction, evidence grouping, adapter-specific retrieval.
No LLM calls. Each adapter supplies requests and ranking/matching rules.
"""
from pathlib import Path
import re
from specextra_common import norm, iter_spectra, read_json, write_json, LOCAL, shared_match_table
from spectrum_adapters import workspace_adapter

def document_streams(pdf_path):
    from Step_4_Related_body_text_extraction import extract_pdf_pages, build_region_texts
    # Keep the existing column-aware extraction as the primary source.
    streams = [r for p in extract_pdf_pages(pdf_path) for r in build_region_texts(p)]
    # Supplement missing text (e.g. full-width abstract) with PDF-native text.
    # No OCR, no image interpretation, no invented text. Physical pages are
    # one-based, matching the full-text evidence schema.
    try:
        import fitz
    except ImportError:
        print('[STEP 7][TEXT] PyMuPDF unavailable; using column-aware streams only', flush=True)
        return streams
    extra = []
    # Only supplement pages for which full-page text differs from region text.
    # For ambiguous page numbering, do not mix incompatible page identifiers.
    with fitz.open(str(pdf_path)) as doc:
        pages = {r['page'] for r in streams}
        if any(type(p) is not int or not 1 <= p <= len(doc) for p in pages):
            print('[STEP 7][TEXT] Page numbering mismatch; skipping supplemental text', flush=True)
            return streams
        for i, page in enumerate(doc, 1):
            existing = [norm(r['text']) for r in streams if r['page'] == i]
            compact_existing = re.sub(r'\s+', '', ''.join(existing))
            # PDF blocks are native text, and preserve full-width abstract blocks.
            # Add only missing blocks to avoid flooding top-k with duplicates.
            for block in page.get_text('blocks'):
                if len(block) < 7 or block[6] != 0:
                    continue
                text = str(block[4]).strip()
                c = re.sub(r'\s+', '', norm(text))
                if c and c not in compact_existing:
                    extra.append({'page': i, 'region': 'native_text_block', 'text': text})
                    compact_existing += c
    print(f'[STEP 7][TEXT] column_regions={len(streams)} | supplemental_blocks={len(extra)}', flush=True)
    return streams + extra


def normalized_streams(streams):
    return [(s, norm(s['text'])) for s in streams]


def retrieve_literal_context(streams, term, context=400, limit=12, *, normalized=None,
                             embedded_factory=None, numeric_ok=None, score_fn=None):
    t = norm(term).strip()
    if not t or limit <= 0:
        return []
    body = r'\s*'.join(re.escape(c) for c in t if not c.isspace())
    if not body:
        return []
    left = r'(?<![A-Za-z0-9])' if t[0].isalnum() else ''
    right = r'(?![A-Za-z0-9])' if t[-1].isalnum() else ''
    standalone = re.compile(left + body + right)
    numeric = bool(re.fullmatch(r'\d+', t))
    embedded_pattern = embedded_factory(t, body, numeric) if embedded_factory else None
    results = []
    if normalized is None:
        normalized = normalized_streams(streams)
    for stream_index, (stream, text) in enumerate(normalized):
        spans = {(m.start(), m.end()): False for m in standalone.finditer(text)}
        if embedded_pattern:
            for m in embedded_pattern.finditer(text):
                spans.setdefault(m.span('alias'), True)
        for (start, end), embedded in spans.items():
            if numeric and numeric_ok is not None and not numeric_ok(text, start, end):
                continue
            lo, hi = max(0, start - context), min(len(text), end + context)
            snippet = text[lo:hi]
            score = score_fn(text, start, end, embedded) if score_fn is not None else 0
            results.append((score, stream['page'], stream_index, start, lo, hi,
                            {'page': stream['page'], 'region': stream['region'], 'text': snippet}))
    results.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    out = []
    accepted = []
    for _, _, stream_index, _, lo, hi, record in results:
        if record in out:
            continue
        # Highly overlapping snippets from the same stream carry mostly the
        # same evidence. Preserve the highest-ranked candidate.
        if any(s == stream_index and max(0, min(hi, b) - max(lo, a)) >=
               0.85 * max(1, min(hi - lo, b - a)) for s, a, b in accepted):
            continue
        out.append(record)
        accepted.append((stream_index, lo, hi))
        if len(out) >= limit:
            break
    return out



def run_stage7(spectra_root, pdf_path, *, adapter=None):
    root = Path(spectra_root)
    entries = list(iter_spectra(root))
    adapter = workspace_adapter(entries, adapter)
    streams = document_streams(pdf_path)
    groups = {}
    normalized = normalized_streams(streams)
    for row, folder in entries:
        data = read_json(folder / LOCAL)
        for key, entity, occurrence in adapter.evidence_requests(row, data):
            if key not in groups:
                groups[key] = {
                    'entity_id': f'{adapter.EVIDENCE_ID_PREFIX}_{len(groups)+1}',
                    **entity,
                    'matches': adapter.retrieve_evidence(streams, entity, normalized=normalized),
                    'occurrences': [],
                }
            groups[key]['occurrences'].append(occurrence)
    out = {(adapter.EVIDENCE_GROUP if adapter else 'entities'): list(groups.values())}
    write_json(root / 'chemical_evidence.json', out)
    print('[STEP 7]', len(groups), 'unique evidence groups')
    return out, streams
