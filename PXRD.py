# -*- coding: utf-8 -*-
"""SpecExtra PXRD adapter: MOFs and other crystalline materials.

Fixed framework contract: image-only transcription -> local text restoration ->
article evidence retrieval -> full-text restoration -> common HTML card.
No coordinate digitization, phase identification by matching or lattice refinement.
Restored values have object-scoped literal evidence. Invalid semantic fields
are quarantined individually with an audit trail; structural failures still raise.
Recognized pattern roles are normalized for capitalization only.
"""
from copy import deepcopy
from pathlib import Path
import re

from specextra_common import (
    VERSION, LOCAL, FINAL, S, arr, obj, enum, require, validate_schema,
    validate_preserved, objects, object_nodes, object_image_quotes,
    make_local_evidence, source_quote, norm, compact, digest, cached,
    save_cache, read_json, write_json, iter_spectra, batched, check_ids,
)
from Step_6_Spectrum_merged_extraction import VISION_SYSTEM_PROMPT

SPECTRUM_TYPE = 'PXRD'
ADAPTER_VERSION = 'PXRD-1.1.0'
EVIDENCE_GROUP = 'materials'
EVIDENCE_ID_PREFIX = 'material'

# Step 6A: same visual schema, only discipline-specific instructions appended.
VISION_PROMPT = VISION_SYSTEM_PROMPT + r'''

PXRD-specific visual rules:
- Count each measured, simulated, reference or calculated diffraction pattern
  as ONE trace, including vertically offset patterns and reference stick series.
  Separate multiple independent phase-reference stick series only if visible.
  Do not treat vertical offsets as absolute intensity differences.
- Transcribe sample labels such as UiO-66, ZIF-8, compound 1, activated,
  simulated, after soaking, and legends as actually printed. Preserve parent
  sample, solvent/treatment labels, and distinguish experimental/reference roles
  only when the image supports them. Do not guess a MOF identity from peak shape.
- Miller indices such as (100), (1 1 0), (002), barred indices, phase markers
  (*, #), and reference-card labels are annotations, not molecular formulas.
  Preserve their typography as closely as possible. A printed 2theta angle or
  d-spacing is a coordinate only if it is explicitly attached to the peak.
  Do not assign axes ticks or hkl digits as coordinates, and do not estimate
  unlabelled peak positions, intensities, or lattice parameters.
- A chemical formula must actually be printed; a MOF code or CCDC/PDF number
  is not a formula. Unclear labels and phase assignments remain unresolved.
- Only independent diffraction zooms or auxiliary plots are insets; an inset
  of a crystal structure is not an extra diffraction trace. No isotope fields
  should be populated for ordinary PXRD plots.
'''

# All values remain source strings (including units and uncertainty notation).
# Experimental/author-reported lattice and reference lattice are separate.
MATERIAL_FIELDS = (
    'sample_label', 'material_name', 'material_formula', 'metal_node',
    'organic_linker', 'topology', 'phase', 'sample_state', 'pattern_type',
    'reference_material', 'reference_identifier', 'reference_source',
)
CONDITION_FIELDS = (
    'radiation_source', 'wavelength', 'instrument', 'scan_range', 'scan_step',
    'scan_rate', 'temperature', 'pressure', 'atmosphere', 'measurement_condition',
    'intensity_unit', 'x_axis_label',
)
LATTICE_FIELDS = (
    'crystal_system', 'space_group', 'lattice_basis', 'lattice_a', 'lattice_b',
    'lattice_c', 'lattice_alpha', 'lattice_beta', 'lattice_gamma',
    'cell_volume', 'z', 'reference_crystal_system', 'reference_space_group',
    'reference_lattice_a', 'reference_lattice_b', 'reference_lattice_c',
    'reference_lattice_alpha', 'reference_lattice_beta', 'reference_lattice_gamma',
    'reference_cell_volume', 'reference_z',
)
PEAK_FIELDS = ('miller_index', 'phase', 'peak_assignment', 'two_theta', 'd_spacing')
FIELDS = tuple(dict.fromkeys(MATERIAL_FIELDS + CONDITION_FIELDS + LATTICE_FIELDS + PEAK_FIELDS))
SCOPE_FIELDS = MATERIAL_FIELDS + CONDITION_FIELDS + LATTICE_FIELDS
FIELD_SET = set(FIELDS)
QUERY_FIELDS = ('material_name', 'material_formula', 'sample_label', 'reference_material',
                'reference_identifier', 'phase')
LABELS = {f: f.replace('_', ' ').capitalize() for f in FIELDS}
LABELS.update({'lattice_a':'Cell a', 'lattice_b':'Cell b', 'lattice_c':'Cell c',
    'lattice_alpha':'Cell α', 'lattice_beta':'Cell β', 'lattice_gamma':'Cell γ',
    'reference_lattice_a':'Reference cell a', 'reference_lattice_b':'Reference cell b',
    'reference_lattice_c':'Reference cell c', 'reference_lattice_alpha':'Reference cell α',
    'reference_lattice_beta':'Reference cell β', 'reference_lattice_gamma':'Reference cell γ',
    'two_theta':'2θ (explicitly reported)', 'd_spacing':'d-spacing (explicitly reported)',
    'miller_index':'Miller index (hkl)', 'z':'Z', 'reference_z':'Reference Z'})

REF = obj(ref_id={'type':'integer','minimum':1}, quote=S)
FIELD = obj(field=enum(*FIELDS), value=S, evidence=arr(REF))
LOCAL_SCHEMA = obj(resolutions=arr(obj(id={'type':'integer','minimum':1}, fields=arr(FIELD))))
FULL_SCHEMA = obj(resolutions=arr(obj(entity_id=S, fields=arr(FIELD))))

RULES = r'''
Return only the requested JSON. Include each requested ID exactly once; fields=[]
if no defensible fields exist. No additional objects, invented values or outside
knowledge. Each field occurs at most once per object. Use only allowed fields.
For each populated field copy a literal value from its cited evidence quote(s).
For pattern_type only, the role words experimental, simulated, calculated,
measured, observed, reference, fitted, background, component and residual may
be returned in lowercase when the same word occurs in the quote in any case.
Do not infer a role merely because that word occurs for another trace.
The evidence quote itself must remain verbatim, including capitalization.
Chemical names, formulas, symbols, units and other fields remain literal.
Keep reported units, uncertainty, oxidation-state notation, solvent and guest
content. Do not expand abbreviations from memory. Use the exact material name
and formula the authors explicitly associate with this object. Do not infer a
formula by combining a metal name and linker name. Do not assume different
MOF variants have the same formula, phase, space group or unit cell. Multiple
incompatible candidate values: omit the field unless one is explicitly bound.
Material identity is primarily a TRACE-level property. A panel may have shared
metadata, but must not pick one of several distinct materials as panel identity.
Do not copy panel identity to every trace in a comparative/multiphase plot.
A simulated pattern is not experimental. A reference/database identifier (CCDC,
ICDD/PDF/JCPDS, ICSD, COD etc.) is not a formula or a phase name. Do not equate
matching peak positions with proof of structural identity. Do not invent a
reference code. Only use reference_* for an explicitly identified reference or
standard. lattice_* are the author's reported unit-cell parameters for the
assigned material, with lattice_basis recording the actual stated method (e.g.
single crystal, Rietveld refinement) if available. Do not infer that lattice_*
were measured from this plot. Never copy reference parameters into lattice_* or
vice versa. Do not calculate unreported cell angles or convert units.
Conditions apply only when explicitly tied to the current pattern or clearly
stated as common to the relevant measurements. A synthesis temperature is not
a diffraction measurement temperature. A simulated radiation wavelength is not
necessarily the experimental wavelength. Peak-specific fields are for labelled
peaks only; no material formula, lattice or instrument fields on a peak. A Miller
index is not a 2theta value. Do not estimate coordinates or intensities.
Each evidence item has ref_id and a short verbatim quote from that source.
Quote enough context to establish the material/trace/condition association.
An evidence item containing only the candidate value does not establish an
association in a comparative plot. Preserve ambiguity by omitting fields.
Use short contiguous excerpts (not reconstructed sentences). Copy characters
from the numbered source text exactly, including overbars, signs, and units.
Do not combine nonadjacent snippets, paraphrase, or use a source ID belonging
 to another object. If a field cannot be supported, omit only that field.
In particular, a caption that merely says PXRD patterns does not establish
experimental rather than simulated. A printed hkl label can be cited using
its own image reference, not a different peak or a guessed indexing.
'''
LOCAL_PROMPT = r'''
You restore PXRD information for a specific scientific figure, often of MOFs.
The image-only observations have already been extracted and are immutable.
Use the current object's image_refs and the supplied caption/related_text.
Do not use image_refs of unrelated objects as evidence for this object. Other
objects are context for disambiguation, not authority to transfer identities.
For each requested object use its allowed_fields. For a trace with no printed
label, only assign a material if the caption explicitly maps it by position,
color or other unambiguous description. For a labelled peak only use the peak's
own printed label or a specific textual assignment, not a nearby unrelated peak.
If a caption covers other panels, use only the clauses that actually apply.
The evidence table includes IDs for the actual image labels and source text.
''' + RULES
FULL_PROMPT = r'''
You restore PXRD material identities and reported crystallographic metadata
using article text. Each entity is ONE occurrence in a particular spectrum and
object, not a globally interchangeable alias. Its local observations and
caption are context only. Each entity has its own numbered article matches.
Use ONLY that entity's matches as evidence for new fields. The field
caption_context_only is unnumbered context, NOT a match. Never cite it
using a match ID unless the exact excerpt also occurs in that numbered
match. Match IDs are local to the entity. Copy from matches[id].text, not
from local_fields, visual_fields or the contextual caption. Already verified
local fields will be preserved automatically; do not repeat them just to
fill the output. Require the match
to tie the material, alias, state, phase or pattern to this occurrence; a name
appearing elsewhere in the paper is not sufficient. For short codes (1, A,
M1, etc.) require a material definition with consistent local scope. For
mixed-metal, functionalized, guest-loaded, activated, treated and pristine MOFs,
never transfer parameters from another variant. For a measured trace, do not
substitute the calculated/reference structure for the measured sample.
Fill missing fields, or report explicitly documented conflicting values for
existing fields; leave uncertain values absent. A general PXRD methods passage
can support instrument, radiation or common acquisition conditions only if it
explicitly applies to these measurements. Such a passage alone cannot identify
a sample or its structure. Do not derive cell parameters from hkl or 2theta.
''' + RULES


def _is_peak(kind):
    return kind in ('peak', 'inset_peak')


def _allowed(kind):
    return PEAK_FIELDS if _is_peak(kind) else SCOPE_FIELDS


def _call_cached(path, prompt, payload, schema, check, llm, overwrite, task):
    key = digest(VERSION, ADAPTER_VERSION, prompt, payload, schema, llm.signature)
    result = None if overwrite else cached(path, key, check)
    if result is None:
        calls = getattr(llm, 'calls', [])
        before = len(calls)
        try:
            result = llm.call(prompt, payload, schema, check)
        finally:
            for call in calls[before:]:
                if isinstance(call, dict):
                    call['task'] = task
        check(result)
        save_cache(path, key, result)
    return result


# These are ordinary English role words, not chemical names or symbols.
_PATTERN_ROLE_WORDS = frozenset({
    'experimental', 'simulated', 'calculated', 'measured', 'observed',
    'reference', 'fitted', 'background', 'component', 'residual',
})


def _canonical_value(field, value):
    if field == 'pattern_type':
        role = norm(value).strip().casefold()
        if role in _PATTERN_ROLE_WORDS:
            return role
    return value


def _value_supported(field, value, quote):
    """Relax capitalization only for recognized English pattern roles."""
    role = _canonical_value(field, value)
    if field == 'pattern_type' and role in _PATTERN_ROLE_WORDS:
        # Match a full role word; do not treat nonexperimental or
        # non-experimental as affirmative evidence of an experimental role.
        return re.search(r'(?<![\w-])' + re.escape(role) + r'(?![\w-])',
                         norm(quote), flags=re.IGNORECASE) is not None
    return source_quote(quote, value) is not None


def _decode_fields(items, sources, allowed, *, audit=None, require_anchor=False):
    """Strict literal checks; when audit is supplied quarantine only bad fields.

    Never reinterpret a wrong ref_id as another reference, or manufacture
    source text. A valid field survives a bad extra citation. Structural JSON
    and ID validation remain outside this function and still trigger retries.
    """
    out = {}
    counts = {}
    for item in items:
        field = item['field']
        counts[field] = counts.get(field, 0) + 1

    def reject(item, reason, *, citation=None):
        if audit is None:
            raise ValueError(reason)
        event = {'field': item['field'], 'value': item['value'],
                 'reason': reason, 'proposed_evidence': deepcopy(item['evidence']),
                 'disposition': 'FIELD_REJECTED' if citation is None else 'CITATION_REJECTED'}
        if citation is not None:
            event['citation'] = deepcopy(citation)
            src = sources.get(citation['ref_id'])
            if src is not None:
                event['cited_source'] = deepcopy(src)
        audit.append(event)

    for item in items:
        field, value = item['field'], item['value']
        if field not in allowed:
            reject(item, f'PXRD field {field} not allowed at this object'); continue
        if counts[field] != 1:
            reject(item, f'Duplicate PXRD field: {field}'); continue
        if not isinstance(value, str) or not value.strip():
            reject(item, f'Empty PXRD value: {field}'); continue
        if not item['evidence']:
            reject(item, f'No evidence for {field}'); continue
        evidence, supported = [], False
        for e in item['evidence']:
            ref = e['ref_id']
            if ref not in sources:
                reject(item, f'Foreign PXRD evidence reference: {ref}', citation=e); continue
            src = sources[ref]
            quote = source_quote(src['text'], e['quote'])
            if quote is None:
                reject(item, f'Nonliteral evidence for {field}', citation=e); continue
            # An identity/lattice value in Step 8 must itself be supported by
            # a valid material-anchored match, not an unrelated methods quote.
            if require_anchor and field not in CONDITION_FIELDS and src.get('match_kind') != 'material':
                reject(item, f'PXRD material field has no anchored evidence in ref {ref}', citation=e); continue
            record = {'source': src['source'], 'text': quote}
            if 'page' in src:
                record.update(page=src['page'], region=src.get('region'))
            if record not in evidence:
                evidence.append(record)
            supported |= _value_supported(field, value, quote)
        if not supported:
            reject(item, f'PXRD value not present in its evidence: {field}={value}'); continue
        out[field] = {'value': _canonical_value(field, value), 'evidence': evidence}
    return out


def _audit_summary(events):
    return {'rejected_field_count': sum(e['disposition']=='FIELD_REJECTED' for e in events),
            'rejected_citation_count': sum(e['disposition']=='CITATION_REJECTED' for e in events),
            'review_required': bool(events)}


def _write_validation_audit(path, stage, events):
    summary = _audit_summary(events)
    write_json(path, {'adapter_version': ADAPTER_VERSION, 'stage': stage,
                      **summary, 'events': events})
    if events:
        print(f'[PXRD][{stage}][REVIEW] {summary["rejected_field_count"]} rejected field(s), '
              f'{summary["rejected_citation_count"]} rejected citation(s) | {path}', flush=True)



def resolve_local(folder, visual, caption, related, llm, overwrite=False, **options):
    folder = Path(folder)
    targets = [{'object_id': oid, 'object_type': kind, 'visual_fields': fields,
                'evidence_quotes': object_image_quotes(fields)}
               for oid, kind, fields in objects(visual)]
    wire = make_local_evidence(visual, targets, caption, related)
    lookup = {e['id']: e for e in wire['evidence']}
    rows = wire['objects']
    enriched = deepcopy(visual)
    nodes = dict(object_nodes(enriched))
    all_events = []
    for i, batch in enumerate(batched(rows, 20), 1):
        request_rows = [{**r, 'allowed_fields': list(_allowed(r['kind']))} for r in batch]
        request = {'spectrum_type': SPECTRUM_TYPE, 'objects': request_rows,
                   'context_objects': rows, 'evidence': wire['evidence'],
                   'unassigned_labels': wire['unassigned_labels']}
        def decode(data):
            validate_schema(data, LOCAL_SCHEMA)
            check_ids(data, batch, 'id')
            byid = {r['id']: r for r in batch}
            decoded = {}; events = {}
            for item in data['resolutions']:
                r = byid[item['id']]
                allowed_refs = {k: e for k,e in lookup.items()
                                if e['source'] != 'image' or k in r['image_refs']}
                issues = []
                decoded[r['path']] = _decode_fields(item['fields'], allowed_refs, _allowed(r['kind']), audit=issues)
                events[r['path']] = issues
            return decoded, events
        response = _call_cached(folder / f'_cache_pxrd_local_{i:03d}.json',
                                LOCAL_PROMPT, request, LOCAL_SCHEMA, decode,
                                llm, overwrite, 'step6B_pxrd_local')
        decoded, events = decode(response)
        for path, fields in decoded.items():
            issues = events[path]
            nodes[path]['pxrd_local'] = {'status': 'RESOLVED_LOCAL' if fields else 'UNRESOLVED',
                                         'fields': fields, **_audit_summary(issues)}
            all_events.extend({'object_id': path, **event} for event in issues)
    _write_validation_audit(folder / 'pxrd_local_validation.json', 'Step6B', all_events)
    validate_preserved(visual, enriched)
    return enriched


# Step 7: literal article retrieval. Short and numeric labels require context.
_GENERIC = re.compile(r'^(?:experimental|experiment|exp\.?|calculated|calc\.?|simulated|sim\.?|'
                      r'reference|ref\.?|observed|obs\.?|measured|pristine|activated|as[- ]synthesi[sz]ed|'
                      r'after treatment|before treatment|pxrd|xrd|intensity|pattern|patterns|'
                      r'diffraction|powder|sample|material|a\.u\.|2\s*[θΘ])$', re.I)
_ROLE_SUFFIX = re.compile(r'\s*\((?:experimental|calculated|simulated|reference|measured|activated|pristine)\)\s*$', re.I)
_SHORT_CONTEXT = re.compile(r'\b(?:compound|sample|material|mof|framework|phase|structure|complex|'
                            r'crystal|denot\w*|abbreviat\w*|synthesi[sz]\w*)\b', re.I)
_CRYSTAL_CONTEXT = re.compile(r'\b(?:mof|framework|crystal\w*|diffraction|pxrd|xrd|'
                              r'unit[- ]cell|space group|lattice|ccdc|icdd|jcpds|'
                              r'formula|linker|topolog\w*|simulat\w*|refin\w*)\b', re.I)
_METHODS = re.compile(r'\b(?:powder\s+X[- ]?ray\s+diffraction|PXRD|XRPD|XRD)\b', re.I)
_ACQUISITION = re.compile(r'\b(?:diffractometer|radiation|wavelength|Cu\s*K|Mo\s*K|'
                           r'Co\s*K|scan(?:ning)?\s+(?:rate|step|range)|recorded|collected|measured)\b', re.I)


def _term(value):
    text = norm(value).strip() if isinstance(value, str) else ''
    text = _ROLE_SUFFIX.sub('', text).strip()
    text = re.sub(r'^(?:experimental|calculated|simulated|reference|measured)\s+(?:pattern\s+of\s+)?', '', text, flags=re.I)
    if not text or len(text) > 160 or _GENERIC.fullmatch(text) or not any(c.isalnum() for c in text):
        return None
    # Exclude numeric coordinates, hkl-like tuples and bare units, not sample 1.
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?\s*(?:°|deg|nm|Å|%)', text, re.I) or re.fullmatch(r'\(?\d+\.\d+\)?', text):
        return None
    if re.fullmatch(r'\([\d\s,\-]+\)', text):
        return None
    return text


def _unique(values):
    return list(dict.fromkeys(x for x in values if x))


def evidence_requests(row, data):
    nodes = dict(object_nodes(data))
    for oid, kind, visual_fields in objects(data):
        if _is_peak(kind):
            continue  # hkl and numeric peak labels are never article-wide aliases.
        node = nodes[oid]
        local = node['pxrd_local']['fields']
        terms = [_term(local[f]['value']) for f in QUERY_FIELDS if f in local]
        terms += [_term(x) for x in object_image_quotes(visual_fields)]
        terms = _unique(terms)[:8]
        # A methods-only panel request can recover document-wide acquisition
        # information; it must not produce a material identity without anchors.
        if not terms and kind != 'panel':
            continue
        sid = row['spectrum_id']
        # Deliberately do NOT merge equal aliases across spectra, traces or states.
        occurrence = {'spectrum_id': sid, 'object_id': oid}
        yield (sid, oid), {'terms': terms, 'object_kind': kind,
                          'local_fields': local, 'visual_fields': visual_fields}, occurrence


def _literal_pattern(term):
    # Normalization handles common PDF spacing, but protects token boundaries.
    # Case-sensitive search preserves chemical distinctions (Co vs CO).
    pattern = r'\s*'.join(re.escape(c) for c in term if not c.isspace())
    return re.compile((r'(?<![\w])' if term[0].isalnum() else '') + pattern +
                      (r'(?![\w])' if term[-1].isalnum() else ''))



def _raw_snippet(original, snippet, lo, hi):
    if norm(original) == original:
        return original[lo:hi]
    # Map normalized characters back to their original positions (including
    # Unicode ligatures, superscripts and dashes). Never store fabricated text.
    chars=[]; offsets=[]
    for i,c in enumerate(original):
        for ch in norm(c):
            chars.append(ch); offsets.append(i)
    if ''.join(chars)==norm(original) and hi<=len(offsets) and hi>lo:
        return original[offsets[lo]:offsets[hi-1]+1]
    return source_quote(original,snippet)

def retrieve_evidence(streams, entity, *, normalized=None):
    candidates = []
    normalized = normalized if normalized is not None else [(s, norm(s['text'])) for s in streams]
    terms = entity['terms']
    patterns = [(t, _literal_pattern(t)) for t in terms]
    for idx,(stream,text) in enumerate(normalized):
        for term,pattern in patterns:
            for hit in pattern.finditer(text):
                start,end = hit.span()
                close = text[max(0,start-100):min(len(text),end+100)]
                # Require nearby semantic context for short codes including 1/A.
                short = len(compact(term)) <= 2 or term.isdigit()
                if short and not _SHORT_CONTEXT.search(close):
                    continue
                lo,hi = max(0,start-400), min(len(text),end+400)
                snippet = text[lo:hi]
                score = 20 + (0 if short else min(len(term), 18)) + 4*bool(_CRYSTAL_CONTEXT.search(close))
                score += min(8,len(_CRYSTAL_CONTEXT.findall(snippet)))
                candidates.append((score,idx,lo,hi,'material',term,stream,snippet))
        if entity['object_kind'] == 'panel':
            for hit in _METHODS.finditer(text):
                lo,hi=max(0,hit.start()-300),min(len(text),hit.end()+400)
                snippet=text[lo:hi]
                if _ACQUISITION.search(snippet):
                    candidates.append((9,idx,lo,hi,'methods',None,stream,snippet))
    # Select anchor passages and reserve two slots for relevant methods.
    result=[]; selected=[]
    for category,limit in (('material',10),('methods',2)):
        n=0
        for _,idx,lo,hi,kind,term,stream,snippet in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
            if kind!=category: continue
            if any(old_idx==idx and max(0,min(hi,b)-max(lo,a))>=0.75*max(1,min(hi-lo,b-a))
                   for old_idx,a,b in selected):
                continue
            # Match on normalized text, but only export literal PDF source.
            raw = _raw_snippet(stream['text'], snippet, lo, hi)
            if raw is None: continue
            record={'page':stream['page'],'region':stream['region'],'text':raw,
                    'match_kind':kind,'matched_term':term}
            if any(r['page']==record['page'] and r['text']==raw for r in result): continue
            result.append(record); selected.append((idx,lo,hi)); n+=1
            if n>=limit: break
    return result


# Step 8: article-backed enrichment, keep local values and explicit conflicts.
def _merge(local, restored, entity_id):
    fields=deepcopy(local); conflicts={}
    for field,new in restored.items():
        if field not in fields:
            fields[field]=deepcopy(new)
        elif compact(_canonical_value(field, fields[field]['value'])) == compact(_canonical_value(field, new['value'])):
            for e in new['evidence']:
                if e not in fields[field]['evidence']: fields[field]['evidence'].append(e)
        else:
            conflicts[field]={'local':deepcopy(fields.pop(field)), 'fulltext':deepcopy(new)}
    status=('CONFLICT' if conflicts else 'RESTORED_FULLTEXT' if restored else
            'RESOLVED_LOCAL' if fields else 'UNRESOLVED')
    return {'status':status,'entity_id':entity_id,'fields':fields,'conflicts':conflicts}


def restore_fulltext(root, evidence, streams, llm, overwrite=False, **options):
    root=Path(root)
    entities=evidence[EVIDENCE_GROUP]
    entries=list(iter_spectra(root))
    data={row['spectrum_id']:read_json(folder/LOCAL) for row,folder in entries}
    expected={(sid,oid):node for sid,d in data.items() for oid,node in object_nodes(d)}
    stream_by_page = {}
    for stream in streams:
        stream_by_page.setdefault((stream['page'],stream['region']), []).append(stream['text'])
    ids=set(); occurrence_ids=set(); requests=[]; by_entity={}
    for e in entities:
        eid=e['entity_id']; require(eid not in ids,'Duplicate PXRD entity ID'); ids.add(eid)
        require(len(e['occurrences'])==1,'PXRD evidence must be occurrence-scoped')
        occ=e['occurrences'][0]; key=(occ['spectrum_id'],occ['object_id'])
        require(key in expected and key not in occurrence_ids,'Invalid/duplicate PXRD occurrence')
        occurrence_ids.add(key)
        require(expected[key]['pxrd_local']['fields']==e['local_fields'],'Stale PXRD evidence')
        by_entity[eid]=e
        for m in e['matches']:
            require(any(m['text'] in t for t in stream_by_page.get((m['page'],m['region']),[])),
                    'PXRD evidence not present in current article streams')
        matches=[{'id':i,'source':'fulltext',**m} for i,m in enumerate(e['matches'],1)]
        if matches:
            d=data[key[0]]
            folder=next(f for row,f in entries if row['spectrum_id']==key[0])
            from specextra_common import read_text
            requests.append({'entity_id':eid,'occurrence':occ,'object_kind':e['object_kind'],
                'terms':e['terms'],'visual_fields':e['visual_fields'],'local_fields':e['local_fields'],
                'panel_labels':d['visible_identity_labels'],
                'trace_labels':[t['trace_label'] for t in d['main_spectrum']['traces']],
                'caption_context_only':read_text(folder/'caption.txt'),'matches':matches,
                'allowed_fields':list(SCOPE_FIELDS)})
    resolved={}; full_events={}; all_events=[]
    for i,batch in enumerate(batched(requests,4),1):
        payload={'entities':batch}
        def decode(result):
            validate_schema(result,FULL_SCHEMA); check_ids(result,batch,'entity_id')
            lookup={e['entity_id']:e for e in batch}; decoded={}; events={}
            for item in result['resolutions']:
                eid=item['entity_id']; e=lookup[eid]; sources={m['id']:m for m in e['matches']}
                issues=[]
                decoded[eid]=_decode_fields(item['fields'],sources,SCOPE_FIELDS,
                                            audit=issues,require_anchor=True)
                events[eid]=issues
            return decoded, events
        response=_call_cached(root/f'_cache_pxrd_fulltext_{i:03d}.json',FULL_PROMPT,
                              payload,FULL_SCHEMA,decode,llm,overwrite,'step8_pxrd_fulltext')
        decoded, events=decode(response)
        resolved.update(decoded); full_events.update(events)
        for eid,issues in events.items():
            all_events.extend({'entity_id':eid,'occurrence':by_entity[eid]['occurrences'][0], **event}
                              for event in issues)
    _write_validation_audit(root/'pxrd_fulltext_validation.json','Step8',all_events)
    registry=[]; occurrence_map={}
    for eid,e in by_entity.items():
        occ=e['occurrences'][0]; key=(occ['spectrum_id'],occ['object_id'])
        final=_merge(e['local_fields'],resolved.get(eid,{}),eid)
        local=expected[key]['pxrd_local']
        full=_audit_summary(full_events.get(eid, []))
        final['validation']={'local':{k:local.get(k, False if k=='review_required' else 0) for k in full}, 'fulltext':full}
        final['review_required']=bool(local.get('review_required') or full['review_required'] or final['conflicts'])
        occurrence_map[key]=final
        registry.append({'entity_id':eid,'occurrence':occ,'terms':e['terms'],
                         'evidence_match_count':len(e['matches']),**final})
    for row,folder in entries:
        sid=row['spectrum_id']; original=data[sid]; final=deepcopy(original)
        for oid,node in object_nodes(final):
            node['pxrd_information']=deepcopy(occurrence_map.get((sid,oid),
                _merge(node['pxrd_local']['fields'],{},None)))
            node['pxrd_information'].setdefault('review_required', bool(node['pxrd_local'].get('review_required')))
        validate_preserved(original,final)
        write_json(folder/FINAL,final)
    write_json(root/'chemical_resolution.json',{'spectrum_type':SPECTRUM_TYPE,
        'adapter_version':ADAPTER_VERSION,'materials':registry,
        'fulltext_validation':_audit_summary(all_events),
        'review_required':any(node['pxrd_local'].get('review_required') for node in expected.values()) or any(r['review_required'] for r in registry),
        'note':'Literal evidence-backed metadata; unsupported proposals are quarantined in validation audit files. Completed processing is not a guarantee of complete or correct metadata. Not independently verified lattice parameters or digitized diffraction data.'})
    print('[STEP 8][PXRD]',len(entries),'spectra |',len(registry),'scoped material records')
    return len(entries)


# Step 9: common card layout, PXRD-specific fields only.
def chemical_html(node):
    from Step_9_Spectrum_card_generation import h, status, fields, evidence_rows
    d=node.get('pxrd_information') or node.get('pxrd_local')
    if d is None: return '<div class="note">PXRD information unavailable</div>'
    values=d['fields']; conflicts=d.get('conflicts',{})
    review = '<div class="note">Review required: see PXRD validation audit and any conflicting fields.</div>' if d.get('review_required') else ''
    if not values and not conflicts: return '<div class="note">No evidence-backed PXRD metadata for this object.</div>'+review
    html='<div class="chemical">'+status(d['status'])+review
    for group,keys in (('Material / pattern',MATERIAL_FIELDS),('Acquisition conditions',CONDITION_FIELDS),
                       ('Reported crystal data',LATTICE_FIELDS),('Peak assignment',PEAK_FIELDS)):
        # Phase is already displayed under Material / pattern.
        shown=[k for k in keys if k in values and not (group=='Peak assignment' and k=='phase')]
        if not shown: continue
        html+='<h4>'+h(group)+'</h4>'+fields([(LABELS[k],values[k]['value']) for k in shown])
        for k in shown: html+=evidence_rows(values[k]['evidence'],LABELS[k]+' evidence')
    for k,c in conflicts.items():
        html+='<div class="box"><b>Conflicting '+h(LABELS[k])+'</b>'
        html+=fields([('Local',c['local']['value']),('Full text',c['fulltext']['value'])])
        html+=evidence_rows(c['local']['evidence'],'Local evidence')+evidence_rows(c['fulltext']['evidence'],'Full-text evidence')+'</div>'
    return html+'</div>'

# Dedicated PXRD card renderer. Presentation only: no modification to the
# extracted JSON, evidence validation, model prompts or ADAPTER_VERSION.
CARD_RENDER_VERSION = 'PXRD-card-2.2'
CARD_CSS = '''
.pxrd-renderer{padding:9px 30px 0}.pxrd-body{padding:24px 30px;display:grid;gap:22px}.pxrd-top{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:24px;align-items:start}.pxrd-body .section{margin:0;min-width:0}.pxrd-body h2{margin-bottom:10px}.pxrd-body .box{margin:0 0 10px}.pxrd-body h3{margin:0 0 8px}.pxrd-body .imageframe{padding:10px}.pxrd-body .note{margin:6px 0}.pxrd-table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:8px}.pxrd-table{border-collapse:collapse;width:100%;font-size:13px;text-align:left}.pxrd-table th{background:#edf3f8;color:var(--blue);font-weight:bold}.pxrd-table td,.pxrd-table th{padding:9px 11px;border-bottom:1px solid var(--border);vertical-align:top;overflow-wrap:anywhere}.pxrd-table tr:last-child td{border-bottom:0}.pxrd-table td:first-child{white-space:nowrap}.pxrd-table .note{font-size:11px}.pxrd-swatch{width:20px;height:5px;border-radius:2px;display:inline-block;vertical-align:middle;margin-right:7px}.pxrd-lattice{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:10px 0}.pxrd-cell{background:#f3f6f9;border:1px solid #e3eaf0;border-radius:6px;padding:9px;min-width:0;overflow-wrap:anywhere}.pxrd-cell b{display:block;font-size:15px;margin-top:4px}.pxrd-cell small{color:var(--muted);font-size:12px}.pxrd-scope{font-size:11px;color:var(--muted);font-weight:normal}.pxrd-body .evidence{border-top:1px solid var(--border);padding:9px 0}.pxrd-body .quality{border-left:3px solid #a96927}.pxrd-body .quality.ok{border-left-color:var(--green)}.pxrd-body .warn-text{color:#9a5b17}.pxrd-body .provenance{border-top:1px solid var(--border);padding-top:15px}.pxrd-body .source-list{margin:5px 0;padding-left:18px}.pxrd-body .source-list li{margin:4px 0}.pxrd-body .digitized{margin-top:12px}.pxrd-body .small-heading{font-weight:bold;color:var(--muted);margin:10px 0 4px}.pxrd-body .cell-scope{display:block;font-size:11px;color:var(--muted);font-weight:normal}.pxrd-body .audit-table td:first-child{white-space:normal}.pxrd-hkl{display:inline-block;font-weight:bold;font-size:15px;color:var(--blue);border:1px solid var(--border);border-radius:5px;padding:3px 7px;margin:2px 2px 2px 0}.pxrd-reflection-detail{margin-top:12px}
@media(max-width:880px){.pxrd-body{padding:16px;gap:17px}.pxrd-top{grid-template-columns:1fr;gap:17px}.pxrd-table td,.pxrd-table th{padding:7px 8px}}@media print{.pxrd-body{padding:15px}.pxrd-top{grid-template-columns:1fr 1fr}.pxrd-body .box{break-inside:avoid}}
'''


def _card_info(node):
    return node.get('pxrd_information') or node.get('pxrd_local') or {}


def _card_value(node, key):
    info = _card_info(node)
    if key in info.get('conflicts', {}):
        return None
    item = info.get('fields', {}).get(key) or {}
    return item.get('value')


def _card_text(value):
    """Expose corrupt control characters, never silently repair a signed hkl."""
    if value is None or value == '':
        return 'Not resolved'
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]',
                  lambda m: '[U+%04X]' % ord(m.group()), str(value))


def _card_corrupt(value):
    return bool(re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]', str(value or '')))


def _card_scope(oid):
    if oid == 'panel': return 'Panel'
    if oid.startswith('main/'): return oid[5:]
    return oid


def _card_scopes(data):
    """All panel/trace/inset occurrences; peaks get a separate reflection table."""
    result = [('panel', data)]
    result += [('main/'+t['trace_id'], t) for t in data['main_spectrum']['traces']]
    for inset in data['Inset']['insets']:
        iid = inset['inset_id']
        result.append((iid, inset))
        result += [(iid+'/'+t['trace_id'], t) for t in inset['traces']]
    return result


def _card_role_only_name(value):
    # Only standalone pattern-role labels, not names containing these words.
    if not isinstance(value, str):
        return False
    return bool(re.fullmatch(r'(?:predicted|simulated|calculated|experimental|measured|observed|reference|fitted|background|residual)(?:\s+(?:pxrd\s+)?(?:pattern|spectrum|curve|trace))?', value.strip(), re.I))


def _card_materials(data):
    """Group only exact evidence-backed material names; never merge identities
    based on visual labels, case-insensitive aliases, or a shared panel name.
    Grouping is for presentation, not a new material/entity resolution.
    Differing sample states, phase, formula etc. are kept explicitly scoped.
    """
    groups = {}
    for oid, node in _card_scopes(data):
        name = _card_value(node, 'material_name')
        identity = any(_card_value(node, k) is not None for k in MATERIAL_FIELDS
                       if k not in ('pattern_type','reference_material','reference_identifier','reference_source'))
        # A role-only label such as Predicted is not a material name.
        if _card_role_only_name(name):
            name = None
            identity = any(_card_value(node, k) is not None for k in MATERIAL_FIELDS
                           if k not in ('material_name','pattern_type','reference_material','reference_identifier','reference_source'))
            if not identity:
                continue
        # Unnamed panel/inset without material fields is not a material object.
        if not name and not identity and (oid == 'panel' or 'traces' in node):
            continue
        key = ('named', name) if name else ('unresolved', oid)
        groups.setdefault(key, []).append((oid, node))
    return list(groups.items())


def _card_group_values(scopes, key):
    # Deduplicate display values only; each value keeps its actual source scopes.
    result = {}
    for oid, node in scopes:
        value = _card_value(node,key)
        if value is not None:
            result.setdefault(str(value), []).append(_card_scope(oid))
    return result


def _card_scoped_value(scopes, key):
    from html import escape
    values = _card_group_values(scopes,key)
    if not values: return '<span class="note">Not resolved</span>'
    return '<br>'.join(escape(_card_text(v)) + '<span class="cell-scope">'+escape(', '.join(s))+'</span>' for v,s in values.items())


def _card_field_rows(scopes, keys, *, missing=()):
    from html import escape
    rows = []
    for key in keys:
        if key in missing or _card_group_values(scopes,key):
            rows.append('<dt>'+escape(LABELS.get(key,key))+'</dt><dd>'+_card_scoped_value(scopes,key)+'</dd>')
    return '<dl class="fields">'+''.join(rows)+'</dl>' if rows else ''


def _card_section(title, body):
    from html import escape
    return '<section class="section"><h2>'+escape(title)+'</h2>'+body+'</section>'


def _card_table(headers, rows, extra=''):
    from html import escape
    return ('<div class="pxrd-table-wrap"><table class="pxrd-table '+extra+'"><thead><tr>'
            + ''.join('<th scope="col">'+escape(x)+'</th>' for x in headers)
            + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+x+'</td>' for x in row)+'</tr>' for row in rows)
            + '</tbody></table></div>')


def _card_lattice(scopes, reference=False):
    from html import escape
    prefix='reference_' if reference else ''
    keys=[prefix+'lattice_'+x for x in ('a','b','c','alpha','beta','gamma')]
    meta=[prefix+'crystal_system',prefix+'space_group']
    if not reference: meta += ['lattice_basis']
    meta += [prefix+'cell_volume',prefix+'z']
    if reference and not any(_card_group_values(scopes,k) for k in keys+meta): return ''
    result='<h3>'+('Reference crystallographic data' if reference else 'Reported crystallographic data')+'</h3>'
    result+=_card_field_rows(scopes,meta,missing=meta[:2])
    result+='<div class="pxrd-lattice">'
    for k,label in zip(keys,('a','b','c','α','β','γ')):
        result+='<div class="pxrd-cell"><small>'+escape(('Reference cell ' if reference else '')+label)+'</small><b>'+_card_scoped_value(scopes,k)+'</b></div>'
    result+='</div><p class="note">Values and units as reported. Missing values are not inferred; reported and reference cells are separate.</p>'
    return result


# Card-only derived view: keep the original transcription and extracted fields.
# No assignment from diffraction angle, material name or crystal-structure guess.
_HKL_TOKEN = re.compile(r'([+-]?\d+)([\u0304\u0305]?)\Z')
_ELEMENT_SYMBOLS = frozenset(('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split())


def _reflection_hkl(value):
    """Conservative display parser. Compact 3 single digits or 3 separated
    integers, with explicit signs / combining overbars. No repair of DEL or
    ambiguous multi-digit compact notation, and no reduction of indices."""
    if not isinstance(value, str) or _card_corrupt(value):
        return None
    value = value.strip().replace('−', '-').replace('–', '-')
    if value.startswith('(') and value.endswith(')'):
        value = value[1:-1].strip()
    elif any(c in value for c in '()[]{}<>'):
        return None
    if re.search(r'[\s,]', value):
        tokens = re.split(r'[\s,]+', value)
    else:
        tokens = re.findall(r'[+-]?\d[\u0304\u0305]?', value)
        if ''.join(tokens) != value:
            return None
    if len(tokens) != 3:
        return None
    out = []
    for token in tokens:
        match = _HKL_TOKEN.fullmatch(token)
        if not match or (match[2] and match[1][0] in '+-'):
            return None
        n = int(match[1])
        out.append(-n if match[2] else n)
    return tuple(out) if any(out) else None


def _reflection_visual_label(raw):
    """Read only an explicit, simple chemical prefix immediately before hkl.
    E.g. Au (111), ZnO(002), α-Fe2O3 (104). Not a phase identification test."""
    if not isinstance(raw, str) or _card_corrupt(raw):
        return None, None
    m = re.fullmatch(r'\s*(.*?)\s*(\([^()]+\))\s*', raw)
    if not m:
        return None, _reflection_hkl(raw)
    prefix, hkl = m[1].strip(), _reflection_hkl(m[2])
    if not prefix or hkl is None:
        return None, hkl
    formula = re.sub(r'^[αβγδ]-', '', prefix)
    formula = formula.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789'))
    parts = list(re.finditer(r'([A-Z][a-z]?)(\d*)', formula))
    if (not parts or ''.join(p[0] for p in parts) != formula
            or any(p[1] not in _ELEMENT_SYMBOLS for p in parts)):
        return None, hkl
    return prefix, hkl


def _format_hkl(hkl):
    if hkl is None:
        return 'Not resolved'
    tokens = [str(abs(n)) + ('\u0305' if n < 0 else '') if abs(n) < 10 else str(n).replace('-', '−') for n in hkl]
    return '(' + (''.join(tokens) if all(abs(n) < 10 for n in hkl) else ' '.join(tokens)) + ')'


def _reflection_record(oid, trace, peak):
    info = _card_info(peak)
    raw = peak.get('raw_label')
    visual_phase, visual_hkl = _reflection_visual_label(raw)
    resolved_phase = _card_value(peak, 'phase')
    resolved_hkl = _card_value(peak, 'miller_index')
    conflicts = info.get('conflicts', {})
    hkl = _reflection_hkl(resolved_hkl)
    index_source = 'Evidence-backed hkl' if hkl is not None else 'Not resolved'
    mismatch = hkl is not None and visual_hkl is not None and hkl != visual_hkl
    if 'miller_index' in conflicts or mismatch:
        hkl = None
        index_source = 'Conflicting hkl; review required'
    elif hkl is None and resolved_hkl is None and visual_hkl is not None:
        hkl = visual_hkl
        index_source = 'Image label only'
    # A conflict in a phase field cannot be hidden by falling back to image text.
    if 'phase' in conflicts or mismatch or 'miller_index' in conflicts:
        phase, phase_source = None, 'Conflicting assignment; review required'
    elif resolved_phase and not _card_corrupt(resolved_phase):
        phase, phase_source = str(resolved_phase), 'Evidence-backed phase field'
        if visual_phase and visual_phase != phase:
            phase_source += '; visual prefix: ' + visual_phase
    elif visual_phase and hkl is not None:
        phase, phase_source = visual_phase, 'Image label only'
    else:
        phase, phase_source = None, 'Phase not resolved'
    return {'trace_path': oid, 'trace_label': trace.get('trace_label'),
            'peak_id': peak['peak_id'], 'raw_label': raw,
            'phase': phase, 'phase_source': phase_source, 'visual_phase': visual_phase,
            'hkl': hkl, 'hkl_source': index_source, 'resolved_hkl_raw': resolved_hkl,
            'review_required': bool(info.get('review_required') or conflicts or mismatch
                                    or _card_corrupt(raw) or _card_corrupt(resolved_hkl)),
            'two_theta': _card_value(peak,'two_theta'), 'd_spacing': _card_value(peak,'d_spacing')}


def reflection_summary(data):
    """Derived, occurrence-scoped grouping for the card; no mutation or I/O."""
    records = []
    for block_id, block in [('main',data['main_spectrum'])]+[(z['inset_id'],z) for z in data['Inset']['insets']]:
        for trace in block['traces']:
            oid = block_id+'/'+trace['trace_id']
            records.extend(_reflection_record(oid,trace,p) for p in trace['peaks'])
    groups = {}
    for r in records:
        # Never collapse across traces or across independent phase labels.
        # Keep unresolved / conflicting phase labels separate from verified ones.
        groups.setdefault((r['trace_path'],r['phase']), []).append(r)
    return records, groups


def _card_reflection_summary(groups, material_ids):
    from html import escape
    e = lambda v: escape(_card_text(v), quote=True)
    if not groups:
        return ''
    rows = []
    for (oid,phase),records in groups.items():
        # Unique indices for summary; preserve each occurrence in details.
        idx = list(dict.fromkeys(r['hkl'] for r in records if r['hkl'] is not None))
        backed = {r['hkl'] for r in records if r['hkl'] is not None and r['hkl_source']=='Evidence-backed hkl'}
        chips = ' '.join('<span class="pxrd-hkl">'+e(_format_hkl(hkl))+'</span>' +
                         ('<span class="note"> (image only)</span>' if hkl not in backed else '') for hkl in idx)
        if not chips: chips = '<span class="note">No resolved index</span>'
        mid = material_ids.get(oid)
        name = records[0]['trace_label'] or _card_scope(oid)
        trace_html = '<b>'+e(name)+'</b><div class="note">'+e(_card_scope(oid))+(' · '+e(mid) if mid else '')+'</div>'
        phase_html = '<b>'+e(phase or 'Phase not resolved')+'</b><div class="note">'+e(' / '.join(dict.fromkeys(r['phase_source'] for r in records)))+'</div>'
        if any(r['review_required'] for r in records): phase_html += '<div class="note warn-text">Review flagged occurrences</div>'
        rows.append([trace_html,phase_html,chips,e(len(idx))+' / '+e(len(records))])
    return ('<h3>Reflection assignments by trace and phase</h3>' +
            _card_table(['Parent diffraction pattern','Assigned phase / image label','Miller indices (hkl)','Unique hkl / labels'],rows) +
            '<p class="note">Phase labels explicitly printed beside peaks are distinguished from evidence-backed phase fields. '
            'No phase identification, lattice assignment or diffraction angles are inferred from hkl alone. '
            'Counts refer only to labelled occurrences; repeat indices remain in the detailed table.</p>')


def card_body(data, folder, image_html, caption, related):
    """Render PXRD scientific sections inside the common Step 9 shell."""
    from html import escape
    from collections import defaultdict
    from Step_9_Spectrum_card_generation import rel_url
    folder=Path(folder)
    e=lambda v: escape(_card_text(v),quote=True)
    groups=_card_materials(data)
    scopes=_card_scopes(data)
    nodes=list(object_nodes(data))
    material_ids={oid:f'M{i:02d}' for i,(_, group) in enumerate(groups,1) for oid,_ in group}
    identity=[]
    for i,(key, group) in enumerate(groups,1):
        mid=f'M{i:02d}'; name=key[1] if key[0]=='named' else 'Material not resolved'
        identity.append('<div class="box" id="'+mid+'"><h3>'+mid+' · '+e(name)+'</h3>'
                        +'<p class="note">Source scopes: '+e(', '.join(_card_scope(o) for o,_ in group))+'</p>'
                        +_card_field_rows(group, [k for k in MATERIAL_FIELDS if k not in ('material_name','pattern_type','reference_material','reference_identifier','reference_source')],missing=('material_formula',))+'</div>')
    if not identity: identity=['<p class="empty">No evidence-backed material identity resolved.</p>']
    else: identity.append('<p class="note">Grouped by identical resolved material names for display only; sample states, phases and all source scopes remain separate.</p>')
    visible=data.get('visible_identity_labels') or []
    if visible: identity.append('<p class="note">Visible panel labels (image transcription): '+e(' · '.join(visible))+'</p>')
    # Panel metadata without a material assignment stays separate from all traces.
    lattice=[]
    for i,(key,group) in enumerate(groups,1):
        has_lattice=any(_card_group_values(group,k) for k in LATTICE_FIELDS)
        if has_lattice:
            lattice.append('<div class="box"><h3>M%02d · '%i+e(key[1] if key[0]=='named' else 'Unresolved material')+'</h3>'+_card_lattice(group)+_card_lattice(group,True)+'</div>')
        else:
            lattice.append('<p class="note">M%02d · '%i+e(key[1] if key[0]=='named' else 'Unresolved material')+' — No crystal system, space group or unit-cell parameters resolved.</p>')
    unlinked=[(oid,n) for oid,n in scopes if oid not in material_ids]
    for oid,node in unlinked:
        if any(_card_value(node,k) is not None for k in LATTICE_FIELDS):
            lattice.append('<div class="box"><h3>'+e(_card_scope(oid))+' · unassigned scope</h3>'+_card_lattice([(oid,node)])+_card_lattice([(oid,node)],True)+'</div>')
    if not lattice: lattice=['<p class="note">No crystallographic parameters resolved.</p>']
    # Optional IVE output, only when explicitly present beside the original.
    images=image_html
    digitized=folder/'digitized_spectrum.png'
    if digitized.is_file():
        import base64
        png=digitized.read_bytes()
        if png.startswith(b'\x89PNG\r\n\x1a\n'):
            images+='<div class="digitized"><h3>Digitized pattern</h3><div class="imageframe"><img class="spectrum" alt="Existing digitized PXRD pattern" src="data:image/png;base64,'+base64.b64encode(png).decode('ascii')+'"></div><p class="note">Existing local digitization output; not independently validated.</p></div>'
    else:
        images+='<p class="note">Digitized pattern: not available in this spectrum folder.</p>'
    reflection_records, reflection_groups=reflection_summary(data)
    reflection_by_id={(r['trace_path'],r['peak_id']):r for r in reflection_records}
    traces=[]; peaks=[]; unassigned=[]; insets=[]
    for block_id,block in [('main',data['main_spectrum'])]+[(z['inset_id'],z) for z in data['Inset']['insets']]:
        for t in block['traces']:
            oid=block_id+'/'+t['trace_id']; mid=material_ids.get(oid)
            name=_card_value(t,'material_name')
            color=str(t.get('color') or '')
            palette={'red':'#c84e4e','black':'#202832','blue':'#4278b5','green':'#38826d','orange':'#db8d39','purple':'#8b64a8','gray':'#818995','grey':'#818995','brown':'#805838','pink':'#d978a5','yellow':'#c2a638','cyan':'#2195a1','magenta':'#b34c9a'}
            swatch='<span class="pxrd-swatch" style="background:'+palette[color.lower()]+'"></span>' if color.lower() in palette else ''
            role=_card_value(t,'pattern_type'); observed=t.get('trace_role') or 'unknown'
            role_text=e(role) if role else e(observed)+'<div class="note">Image-only role</div>' if observed!='unknown' else 'Not resolved'
            if role and observed!='unknown' and str(role).lower()!=observed.lower(): role_text+='<div class="note">Visual role: '+e(observed)+'</div>'
            material='<a href="#'+mid+'">'+mid+'</a>' if mid else 'Not resolved'
            if _card_role_only_name(name):
                material += '<div class="note warn-text">Role-only name excluded; material needs review</div>'
            extras=_card_field_rows([(oid,t)],('reference_material','reference_identifier','reference_source','sample_state','phase'))
            traces.append([e(_card_scope(oid)), e(t.get('trace_label'))+extras, material, role_text, swatch+e(color)+'<div class="note">'+e(t.get('line_style'))+'</div>',e(len(t['peaks']))])
            for p in t['peaks']:
                poid=oid+'/'+p['peak_id']; info=_card_info(p); raw=p.get('raw_label'); hkl=_card_value(p,'miller_index')
                raw_html=e(raw)
                if _card_corrupt(raw): raw_html+='<div class="note warn-text">Encoding issue; inspect original image</div>'
                r=reflection_by_id[(oid,p['peak_id'])]
                hkl_html=e(_format_hkl(r['hkl']))+'<div class="note">'+e(r['hkl_source'])+'</div>'
                if hkl and r['hkl'] is None: hkl_html+='<div class="note">Extracted value: '+e(hkl)+'</div>'
                phase_html=e(r['phase'] or 'Not resolved')+'<div class="note">'+e(r['phase_source'])+'</div>'
                if hkl and _card_corrupt(hkl): hkl_html+='<div class="note warn-text">Encoding issue</div>'
                angle=_card_value(p,'two_theta'); x=p.get('observed_x_value'); unit=p.get('observed_x_unit')
                angle_html=e(angle) if angle else 'Not resolved'
                if x is not None:
                    angle_html+='<div class="note">Image x: '+e(str(x)+(' '+str(unit) if unit else ' (unit unknown)'))+'</div>'
                other=_card_field_rows([(poid,p)],('d_spacing','peak_assignment')) or '—'
                state='Review required' if r['review_required'] else r['hkl_source']
                peaks.append([e(_card_scope(oid))+' / '+e(p['peak_id']),raw_html,phase_html,hkl_html,angle_html,other,e(state)])
        if block.get('unassigned_peak_labels'):
            unassigned.append('<p class="note">'+e(block_id)+' · Unassigned labels: '+e(' · '.join(block['unassigned_peak_labels']))+'</p>')
        if block_id!='main':
            a=block.get('label_association',{}); targets=[]
            for t in a.get('targets',[]):
                targets.append('<li>'+e(t.get('association_type'))+' · '+e(t.get('main_label'))+' · '+e(t.get('linked_main_trace_id'))+' / '+e(t.get('linked_main_peak_id'))+'<div class="note">'+e(t.get('evidence'))+'</div></li>')
            insets.append('<div class="box"><h3>'+e(block_id)+' · '+e(block.get('inset_type'))+'</h3><p class="note">Visible labels: '+e(' · '.join(block.get('visible_labels',[])) or None)+'</p><p>Association: '+e(a.get('status'))+'</p>'+('<ul class="source-list">'+''.join(targets)+'</ul>' if targets else '')+'</div>')
    traces_html=_card_table(['Trace','Visible label / reference','Material','Pattern type','Appearance','Labels'],traces) if traces else '<p class="empty">No independent trace identified.</p>'
    for oid,node in scopes:
        if oid=='panel' or 'traces' in node:
            refs=_card_field_rows([(oid,node)],('reference_material','reference_identifier','reference_source'))
            if refs: traces_html+='<div class="box"><h3>'+e(_card_scope(oid))+' · reference information</h3>'+refs+'</div>'
    panel_role=_card_value(data,'pattern_type')
    if panel_role: traces_html+='<p class="note">Panel-level reported pattern type: '+e(panel_role)+' (not automatically assigned to individual traces).</p>'
    peak_html=_card_reflection_summary(reflection_groups, material_ids)
    if peaks:
        peak_html+='<details class="pxrd-reflection-detail"><summary>Individual reflection records ('+str(len(peaks))+')</summary>'+_card_table(['Trace / peak','Raw visual label','Phase / image label','Miller index (hkl)','2θ / observed x','Other assignment','Validation'],peaks)+'</details>'
    else:
        peak_html='<p class="empty">No labelled reflection identified. This does not imply absence of diffraction peaks.</p>'
    peak_html+=''.join(unassigned)
    # Conditions are occurrence-scoped; equal values are collapsed with explicit scopes.
    conditions=_card_field_rows(scopes,CONDITION_FIELDS,missing=('radiation_source','wavelength','instrument','scan_range','scan_step'))
    conditions='<div class="box">'+conditions+'<p class="note">Panel and trace scopes are retained; conditions are not automatically transferred to other patterns.</p></div>'
    # Single consolidated evidence section: deduplicate identical excerpts while
    # retaining all field/occurrence associations and original text.
    evidence=defaultdict(list); conflicts=[]; review=[]; corrupt=[]; role_names=[]
    statuses={'RESTORED_FULLTEXT':'Full-text resolved','RESOLVED_LOCAL':'Locally resolved','NEEDS_FULLTEXT':'Needs full-text evidence','UNRESOLVED':'Not resolved','CONFLICT':'Conflicting values'}
    for oid,node in nodes:
        info=_card_info(node); scope=_card_scope(oid)
        if info.get('review_required') or info.get('conflicts'): review.append((scope,info))
        if _card_role_only_name(_card_value(node, 'material_name')):
            role_names.append((scope, _card_value(node, 'material_name')))
        if _card_corrupt(node.get('raw_label')) or _card_corrupt(_card_value(node,'miller_index')): corrupt.append(scope)
        for k,item in info.get('fields',{}).items():
            if k in info.get('conflicts',{}): continue
            for ref in item.get('evidence',[]):
                sig=(str(ref.get('source') or 'Evidence'),str(ref.get('page') or ''),str(ref.get('region') or ''),str(ref.get('text') or ''))
                desc=scope+' · '+LABELS.get(k,k)+' = '+str(item.get('value',''))
                if desc not in evidence[sig]: evidence[sig].append(desc)
        visual=(node.get('evidence') or {}).get('image')
        if visual:
            sig=('image','','',str(visual));desc=scope+' · Visual observation'
            if desc not in evidence[sig]: evidence[sig].append(desc)
        for k,c in info.get('conflicts',{}).items():
            conflicts.append('<div class="box"><b>'+e(scope)+' · '+e(LABELS.get(k,k))+'</b><dl class="fields"><dt>Local</dt><dd>'+e(c['local'].get('value'))+'</dd><dt>Full text</dt><dd>'+e(c['fulltext'].get('value'))+'</dd></dl></div>')
            for side in ('local','fulltext'):
                for ref in c[side].get('evidence',[]):
                    sig=(str(ref.get('source') or 'Evidence'),str(ref.get('page') or ''),str(ref.get('region') or ''),str(ref.get('text') or ''))
                    desc=scope+' · Conflicting '+LABELS.get(k,k)+' ('+side+')'
                    if desc not in evidence[sig]: evidence[sig].append(desc)
    evidence_html=[]
    for (source,page,region,text),bindings in evidence.items():
        evidence_html.append('<div class="evidence"><b>'+e(source+(' · Page '+page if page else '')+(' · '+region if region else ''))+'</b><div class="textblock">'+e(text)+'</div><div class="note">'+e(' | '.join(bindings))+'</div></div>')
    provenance='<details><summary>Figure caption</summary><div class="textblock">'+e(caption)+'</div></details>'
    if related.strip(): provenance+='<details><summary>Related body text</summary><div class="textblock">'+e(related)+'</div></details>'
    provenance+='<details><summary>Evidence excerpts ('+str(len(evidence_html))+')</summary>'+(''.join(evidence_html) or '<p class="note">No evidence recorded.</p>')+'</details>'
    quality='<div class="box quality'+('' if review or corrupt or role_names else ' ok')+'"><h3>'+('Review required' if review or corrupt or role_names else 'No recorded validation warnings')+'</h3><p class="note">'+e(len(review))+' object(s) flagged by extraction validation; '+e(len(corrupt))+' object(s) with unreadable label characters. Not independently validated.</p>'
    if review or corrupt or role_names:
        quality+='<details><summary>Flagged objects and conflicting fields</summary>'
        for scope,info in review:
            val=info.get('validation',{}); local=val.get('local',{}); full=val.get('fulltext',{})
            quality+='<p>'+e(scope)+' · '+e(statuses.get(info.get('status'), info.get('status')))+'<span class="cell-scope">Rejected fields: '+e(sum(v.get('rejected_field_count',0) for v in (local,full)))+' · Rejected citations: '+e(sum(v.get('rejected_citation_count',0) for v in (local,full)))+'</span></p>'
        for scope, name in role_names:
            quality+='<p class="warn-text">'+e(scope)+' · Material name '+e(name)+' is a pattern-role label; excluded from material grouping. Source JSON unchanged.</p>'
        if corrupt: quality+='<p class="warn-text">Unreadable label encoding: '+e(', '.join(corrupt))+'</p>'
        quality+=''.join(conflicts)+'</details>'
    # Local and article-level audits remain in place; do not expose other
    # spectra's audit events as belonging to this spectrum.
    links=[]
    for path,label in [(folder/'pxrd_local_validation.json','Local validation audit'),(folder.parent.parent/'pxrd_fulltext_validation.json','Article full-text audit')]:
        if path.is_file(): links.append('<a href="'+escape(rel_url(path,folder),quote=True)+'">'+label+'</a>')
    if links: quality+='<p class="note">'+' · '.join(links)+'</p>'
    quality+='</div>'
    top='<div class="pxrd-top">'+_card_section('01 · Original and digitized patterns',images)+_card_section('02 · Material identity',''.join(identity))+'</div>'
    return ('<div class="pxrd-body">'+top+_card_section('03 · Crystallographic information',''.join(lattice))
            +_card_section('04 · Diffraction patterns',traces_html)+_card_section('05 · Labelled reflections',peak_html)
            +(_card_section('Inset relationships',''.join(insets)) if insets else '')
            +_card_section('06 · Measurement conditions',conditions)+_card_section('07 · Literature evidence',provenance)
            +_card_section('08 · Data quality and validation',quality)+'</div>')
